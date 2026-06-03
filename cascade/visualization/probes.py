"""Post-hoc diagnostic probes on frozen Cascade features.

A logical probe is a small classifier trained on the *frozen* hidden states of a
layer to predict the true logical observable flips. It is a diagnostic readout
of what logical information is linearly (or near-linearly) decodable at each
depth -- it is **not** the decoder's native output and never modifies the model.

The honest label for probe outputs is "post-hoc probe logical evidence".
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn

from ..eval import load_model_from_checkpoint
from ..train import resolve_device
from .config import ProbeTrainingConfig
from .hooks import BlockActivationCapture


def masked_mean_pool(h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Average pool ``[B, C, *spatial]`` over valid nodes -> ``[B, C]``."""
    mask = valid_mask.to(dtype=h.dtype, device=h.device)
    spatial_dims = tuple(range(2, h.ndim))
    weighted = (h * mask).sum(dim=spatial_dims)
    denom = mask.sum().clamp_min(1.0)
    return weighted / denom


class ProbeHead(nn.Module):
    def __init__(self, in_features: int, out_features: int, probe_model: str = "linear"):
        super().__init__()
        if probe_model == "two_layer_mlp":
            hidden = max(out_features, in_features // 2)
            self.net = nn.Sequential(
                nn.Linear(in_features, hidden), nn.SiLU(), nn.Linear(hidden, out_features)
            )
        else:
            self.net = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LogicalProbe:
    """Per-layer logical probes, bound to a checkpoint's pooling/valid mask."""

    label = "post-hoc probe logical evidence"

    def __init__(
        self,
        heads: Dict[int, ProbeHead],
        in_features: int,
        out_features: int,
        probe_model: str,
        meta: Optional[dict] = None,
    ):
        self.heads = heads
        self.in_features = in_features
        self.out_features = out_features
        self.probe_model = probe_model
        self.meta = meta or {}
        self.valid_mask: Optional[torch.Tensor] = None
        self.device = torch.device("cpu")

    def bind(self, valid_mask: torch.Tensor, device: torch.device) -> "LogicalProbe":
        self.valid_mask = valid_mask
        self.device = device
        for head in self.heads.values():
            head.to(device)
        return self

    @torch.no_grad()
    def logits_for_layer(self, layer: int, h: torch.Tensor) -> np.ndarray:
        head = self.heads.get(layer)
        if head is None:
            b = h.shape[0]
            return np.zeros((b, self.out_features), dtype=np.float32)
        pooled = masked_mean_pool(h, self.valid_mask)
        return head(pooled).detach().float().cpu().numpy()

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "in_features": self.in_features,
                "out_features": self.out_features,
                "probe_model": self.probe_model,
                "layers": sorted(self.heads.keys()),
                "heads": {layer: head.state_dict() for layer, head in self.heads.items()},
                "meta": self.meta,
                "probe_type": "logical",
                "pooling": "masked_mean",
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, extractor=None) -> "LogicalProbe":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        heads = {}
        for layer, sd in blob["heads"].items():
            head = ProbeHead(blob["in_features"], blob["out_features"], blob.get("probe_model", "linear"))
            head.load_state_dict(sd)
            head.eval()
            heads[int(layer)] = head
        probe = cls(heads, blob["in_features"], blob["out_features"], blob.get("probe_model", "linear"), blob.get("meta"))
        if extractor is not None:
            mask = torch.from_numpy(extractor.valid_mask.astype(np.float32)).reshape(
                1, 1, *extractor.valid_mask.shape
            )
            probe.bind(mask.to(extractor.device), extractor.device)
        return probe


def _resolve_layers(num_layers: int, selected) -> List[int]:
    if isinstance(selected, (list, tuple)):
        return [int(i) for i in selected if 0 <= int(i) < num_layers]
    return list(range(num_layers))  # "blocks" / "all"


def _gather_pooled_features(model, source, valid_mask_t, layers, n, p, device, batch_size):
    """Return ({layer: [N, C]} pooled features, [N, O] labels)."""
    feats: Dict[int, List[np.ndarray]] = {layer: [] for layer in layers}
    labels: List[np.ndarray] = []
    collected = 0
    while collected < n:
        take = min(batch_size, n - collected)
        out = source.task.sample(take, p)
        if len(out) == 3:
            syndrome, obs, _ = out
        else:
            syndrome, obs = out
        x = torch.from_numpy(source.tensorizer.tensorize(np.asarray(syndrome, dtype=bool)))
        x = x.to(device=device, dtype=torch.float32)
        if x.ndim == 5:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        with BlockActivationCapture(model) as cap:
            with torch.no_grad():
                model(x)
            hidden = cap.layer_hidden_states()
        for layer in layers:
            pooled = masked_mean_pool(hidden[layer], valid_mask_t)
            feats[layer].append(pooled.detach().float().cpu().numpy())
        labels.append(np.asarray(obs, dtype=np.float32).reshape(take, -1))
        collected += take
    return {layer: np.concatenate(v, 0) for layer, v in feats.items()}, np.concatenate(labels, 0)


def fit_logical_probes(cfg: ProbeTrainingConfig) -> LogicalProbe:
    device = resolve_device(cfg.device)
    config, source, model, state = load_model_from_checkpoint(cfg.checkpoint_path, device, use_ema=cfg.use_ema)
    model.eval()
    valid_np = model.valid_mask.detach().cpu().numpy()[0, 0]
    valid_mask_t = torch.from_numpy(valid_np.astype(np.float32)).reshape(1, 1, *valid_np.shape).to(device)
    num_layers = len(list(model.blocks)) + 1
    layers = _resolve_layers(num_layers, cfg.selected_layers)

    train_feats, train_labels = _gather_pooled_features(
        model, source, valid_mask_t, layers, cfg.num_train_samples, cfg.p, device, cfg.batch_size
    )
    val_feats, val_labels = _gather_pooled_features(
        model, source, valid_mask_t, layers, cfg.num_val_samples, cfg.p, device, cfg.batch_size
    )
    in_features = train_feats[layers[0]].shape[1]
    out_features = train_labels.shape[1]

    heads: Dict[int, ProbeHead] = {}
    val_metrics: Dict[int, dict] = {}
    yval_t = torch.from_numpy(val_labels).to(device)
    for layer in layers:
        head = ProbeHead(in_features, out_features, cfg.probe_model).to(device)
        opt = torch.optim.Adam(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        xt = torch.from_numpy(train_feats[layer]).to(device)
        yt = torch.from_numpy(train_labels).to(device)
        xv = torch.from_numpy(val_feats[layer]).to(device)
        best_val = float("inf")
        best_state = None
        patience = 0
        n_train = xt.shape[0]
        for step in range(cfg.max_steps):
            idx = torch.randint(0, n_train, (min(cfg.batch_size, n_train),), device=device)
            opt.zero_grad()
            loss = loss_fn(head(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            if step % 25 == 0 or step == cfg.max_steps - 1:
                with torch.no_grad():
                    vloss = float(loss_fn(head(xv), yval_t))
                if vloss < best_val - 1e-5:
                    best_val = vloss
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
                    if patience >= cfg.early_stop_patience:
                        break
        if best_state is not None:
            head.load_state_dict(best_state)
        head.eval()
        with torch.no_grad():
            preds = (torch.sigmoid(head(xv)) > 0.5).float()
            acc = float((preds == yval_t).all(dim=1).float().mean())
        heads[layer] = head
        val_metrics[layer] = {"val_bce": best_val, "val_block_acc": acc}

    meta = {
        "code_id": cfg.code_id,
        "checkpoint_path": str(cfg.checkpoint_path),
        "p": cfg.p,
        "num_train_samples": cfg.num_train_samples,
        "val_metrics": val_metrics,
        "selected_layers": layers,
    }
    probe = LogicalProbe(heads, in_features, out_features, cfg.probe_model, meta)
    Path(cfg.output_path).parent.mkdir(parents=True, exist_ok=True)
    probe.save(cfg.output_path)
    return probe

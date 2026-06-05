"""Post-hoc diagnostic *edge* probes on frozen Cascade features.

An edge probe is a small per-data-qubit classifier trained on the frozen hidden
states of a layer to predict whether each data qubit carries an error (or is in
a canonical recovery). Like the logical probe it is a **diagnostic readout**,
not the decoder's native belief -- the honest label is
"post-hoc probe edge evidence".

From per-layer edge probabilities and the parity-check structure we also derive
a **soft residual defect** field per detector node: the degree to which the
layer's edge belief fails to explain the observed syndrome. It is labelled
"post-hoc probe residual defect (soft)".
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
from .representative_recovery import build_representative_recovery


def edge_problem_matrices(source, config):
    """Return ``(check_matrix [m, n], num_data)`` for the edge problem."""
    task = getattr(source, "task", None)
    basis = config.model.task_basis
    if config.model.code_family == "surface" and getattr(task, "code", None) is not None:
        h = np.asarray(task.check_matrix, dtype=np.uint8) & 1
        return h, int(h.shape[1])
    if config.model.code_family == "bb":
        geometry = source.geometry
        h = np.asarray(geometry.hx if basis == "z" else geometry.hz, dtype=np.uint8) & 1
        return h, int(h.shape[1])
    raise ValueError(f"edge probe unsupported for code_family={config.model.code_family!r}")


def edge_detector_sites(source, config) -> np.ndarray:
    """Detector-node coordinates (in check-row order) for the edge problem.

    The edge probe pools hidden states at the syndrome-check nodes via the
    ``[num_data, num_checks]`` incidence, so the gathered nodes must be exactly
    the ``num_checks`` checks of the active basis, ordered to match the check
    matrix rows.

    * Surface: the geometry's native ``detector_sites`` (``[D, ndim]``) already
      follows check order.
    * BB code-capacity: ``detector_coords`` enumerates *both* check planes
      (``2 * ell * m`` nodes), but only one plane carries the syndrome. Select
      that plane's ``ell * m`` nodes in ``H`` row order -- check ``r`` lives at
      grid cell ``(r // m, r % m)`` of the final round (plane ``1`` = ``H_X`` for
      a ``z``-basis task, plane ``0`` = ``H_Z`` otherwise) -- so the node count
      and order line up with the incidence columns.
    """
    geom = source.geometry
    if config.model.code_family == "bb":
        spec = geom.spec
        m = int(spec.m)
        rounds = int(getattr(geom, "rounds", 1) or 1)
        t_last = max(0, rounds - 1)
        plane = 1 if config.model.task_basis == "z" else 0
        num_checks = int(spec.num_checks)
        return np.array(
            [(t_last, plane, r // m, r % m) for r in range(num_checks)],
            dtype=np.int64,
        )
    return np.asarray(geom.detector_sites, dtype=np.int64)


def build_incidence(check_matrix: np.ndarray) -> np.ndarray:
    """Row-normalised data->check incidence ``A[q, c]`` (mean-pool weights)."""
    h = (np.asarray(check_matrix, dtype=np.uint8) & 1).astype(np.float32)
    incidence = h.T.copy()  # [num_data, num_checks]
    deg = incidence.sum(axis=1, keepdims=True)
    deg[deg == 0] = 1.0
    return incidence / deg


def gather_nodes(hidden: torch.Tensor, sites: torch.Tensor) -> torch.Tensor:
    """Gather ``[B, C, *spatial]`` at integer node ``sites [num_nodes, ndim]``.

    Returns ``[B, num_nodes, C]``.
    """
    idx = tuple(sites[:, d] for d in range(sites.shape[1]))
    nodes = hidden[(slice(None), slice(None)) + idx]  # [B, C, num_nodes]
    return nodes.transpose(1, 2).contiguous()


def soft_check_defect(edge_probs: np.ndarray, check_matrix: np.ndarray) -> np.ndarray:
    """Probability each check has odd parity under independent Bernoulli edges.

    ``q[c] = (1 - prod_{q in N(c)} (1 - 2 p_q)) / 2`` -> ``[N, m]``.
    """
    p = np.clip(np.asarray(edge_probs, dtype=np.float64), 0.0, 1.0)
    h = (np.asarray(check_matrix, dtype=np.uint8) & 1).astype(np.float64)
    # (1 - 2p) broadcast over checks; only the supported edges contribute.
    one_minus_2p = 1.0 - 2.0 * p  # [N, n]
    # log-free product via masked multiply per check (m is small).
    n_checks = h.shape[0]
    out = np.zeros((p.shape[0], n_checks), dtype=np.float64)
    for c in range(n_checks):
        support = np.nonzero(h[c])[0]
        if support.size == 0:
            out[:, c] = 0.0
            continue
        prod = np.prod(one_minus_2p[:, support], axis=1)
        out[:, c] = (1.0 - prod) / 2.0
    return out


class EdgeProbe:
    label = "post-hoc probe edge evidence"
    residual_label = "post-hoc probe residual defect (soft)"

    def __init__(
        self,
        heads: Dict[int, nn.Module],
        in_features: int,
        check_matrix: np.ndarray,
        meta: Optional[dict] = None,
    ):
        self.heads = heads
        self.in_features = in_features
        self.check_matrix = np.asarray(check_matrix, dtype=np.uint8) & 1
        self.num_data = int(self.check_matrix.shape[1])
        self.incidence = build_incidence(self.check_matrix)
        self.meta = meta or {}
        self._sites: Optional[torch.Tensor] = None
        self._incidence_t: Optional[torch.Tensor] = None
        self.device = torch.device("cpu")

    def bind(self, detector_sites: np.ndarray, device: torch.device) -> "EdgeProbe":
        self.device = device
        self._sites = torch.as_tensor(np.asarray(detector_sites, dtype=np.int64), device=device)
        self._incidence_t = torch.as_tensor(self.incidence, dtype=torch.float32, device=device)
        for head in self.heads.values():
            head.to(device)
        return self

    def _pool_to_data(self, hidden: torch.Tensor) -> torch.Tensor:
        nodes = gather_nodes(hidden, self._sites)  # [B, num_nodes, C]
        return torch.einsum("dn,bnc->bdc", self._incidence_t, nodes)  # [B, num_data, C]

    @torch.no_grad()
    def edge_probs_for_layer(self, layer: int, hidden: torch.Tensor) -> Optional[np.ndarray]:
        head = self.heads.get(layer)
        if head is None:
            return None
        pooled = self._pool_to_data(hidden)
        logits = head(pooled).squeeze(-1)  # [B, num_data]
        return torch.sigmoid(logits).detach().float().cpu().numpy()

    def residual_defect(self, edge_probs: np.ndarray, syndrome: np.ndarray) -> np.ndarray:
        """Soft residual defect per check: ``|s[c] - q[c]|`` -> ``[N, m]``."""
        q = soft_check_defect(edge_probs, self.check_matrix)
        s = (np.asarray(syndrome, dtype=np.uint8) & 1).astype(np.float64)
        return np.abs(s - q).astype(np.float32)

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "in_features": self.in_features,
                "check_matrix": self.check_matrix,
                "layers": sorted(self.heads.keys()),
                "heads": {layer: head.state_dict() for layer, head in self.heads.items()},
                "meta": self.meta,
                "probe_type": "edge",
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, extractor=None) -> "EdgeProbe":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        heads = {}
        for layer, sd in blob["heads"].items():
            head = nn.Linear(blob["in_features"], 1)
            head.load_state_dict(sd)
            head.eval()
            heads[int(layer)] = head
        probe = cls(heads, blob["in_features"], blob["check_matrix"], blob.get("meta"))
        if extractor is not None:
            probe.bind(edge_detector_sites(extractor.source, extractor.config), extractor.device)
        return probe


def _resolve_layers(num_layers: int, selected) -> List[int]:
    if isinstance(selected, (list, tuple)):
        return [int(i) for i in selected if 0 <= int(i) < num_layers]
    return list(range(num_layers))


def _gather_edge_features(model, source, sites_t, incidence_t, layers, n, p, device, batch_size, target_fn):
    feats: Dict[int, List[np.ndarray]] = {layer: [] for layer in layers}
    targets: List[np.ndarray] = []
    collected = 0
    while collected < n:
        take = min(batch_size, n - collected)
        out = source.task.sample(take, p)
        if len(out) == 3:
            syndrome, _obs, errors = out
        else:
            syndrome, _obs = out
            errors = None
        x = torch.from_numpy(source.tensorizer.tensorize(np.asarray(syndrome, dtype=bool)))
        x = x.to(device=device, dtype=torch.float32)
        if x.ndim == 5:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        with BlockActivationCapture(model) as cap:
            with torch.no_grad():
                model(x)
            hidden = cap.layer_hidden_states()
        for layer in layers:
            nodes = gather_nodes(hidden[layer], sites_t)
            pooled = torch.einsum("dn,bnc->bdc", incidence_t, nodes)
            feats[layer].append(pooled.detach().float().cpu().numpy())
        targets.append(target_fn(np.asarray(syndrome, dtype=np.uint8), errors).astype(np.float32))
        collected += take
    return {layer: np.concatenate(v, 0) for layer, v in feats.items()}, np.concatenate(targets, 0)


def fit_edge_probes(cfg: ProbeTrainingConfig) -> EdgeProbe:
    device = resolve_device(cfg.device)
    config, source, model, _ = load_model_from_checkpoint(cfg.checkpoint_path, device, use_ema=cfg.use_ema)
    model.eval()
    check_matrix, num_data = edge_problem_matrices(source, config)

    valid_np = model.valid_mask.detach().cpu().numpy()[0, 0]
    incidence = build_incidence(check_matrix)
    incidence_t = torch.as_tensor(incidence, dtype=torch.float32, device=device)

    # detector_sites in check order (node i <-> check i); BB selects the active
    # syndrome plane so the node count matches the incidence columns.
    detector_sites = edge_detector_sites(source, config)
    sites_t = torch.as_tensor(detector_sites, device=device)

    num_layers = len(list(model.blocks)) + 1
    layers = _resolve_layers(num_layers, cfg.selected_layers)

    # Target function: true error or canonical (base) recovery per data qubit.
    if cfg.edge_target == "true_error":
        def target_fn(syndrome, errors):
            if errors is None:
                raise ValueError("edge_target=true_error requires a task exposing per-shot errors")
            return np.asarray(errors, dtype=np.float32)
    else:
        rec = build_representative_recovery(source, config, cfg.p, cfg.base_recovery_backend)
        if rec is None:
            raise ValueError("edge_target=representative_recovery needs a usable base-recovery backend")

        def target_fn(syndrome, errors):
            return rec.base_recovery_batch(syndrome).astype(np.float32)

    train_feats, train_y = _gather_edge_features(
        model, source, sites_t, incidence_t, layers, cfg.num_train_samples, cfg.p, device, cfg.batch_size, target_fn
    )
    val_feats, val_y = _gather_edge_features(
        model, source, sites_t, incidence_t, layers, cfg.num_val_samples, cfg.p, device, cfg.batch_size, target_fn
    )
    in_features = train_feats[layers[0]].shape[2]

    heads: Dict[int, nn.Module] = {}
    val_metrics: Dict[int, dict] = {}
    loss_fn = nn.BCEWithLogitsLoss()
    yval_t = torch.from_numpy(val_y).to(device)
    for layer in layers:
        head = nn.Linear(in_features, 1).to(device)
        opt = torch.optim.Adam(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        xt = torch.from_numpy(train_feats[layer]).to(device)
        yt = torch.from_numpy(train_y).to(device)
        xv = torch.from_numpy(val_feats[layer]).to(device)
        best_val = float("inf")
        best_state = None
        patience = 0
        n_train = xt.shape[0]
        for step in range(cfg.max_steps):
            idx = torch.randint(0, n_train, (min(cfg.batch_size, n_train),), device=device)
            opt.zero_grad()
            loss = loss_fn(head(xt[idx]).squeeze(-1), yt[idx])
            loss.backward()
            opt.step()
            if step % 25 == 0 or step == cfg.max_steps - 1:
                with torch.no_grad():
                    vloss = float(loss_fn(head(xv).squeeze(-1), yval_t))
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
            preds = (torch.sigmoid(head(xv).squeeze(-1)) > 0.5).float()
            acc = float((preds == yval_t).float().mean())
        heads[layer] = head
        val_metrics[layer] = {"val_bce": best_val, "val_edge_acc": acc}

    meta = {
        "code_id": cfg.code_id,
        "checkpoint_path": str(cfg.checkpoint_path),
        "p": cfg.p,
        "edge_target": cfg.edge_target,
        "val_metrics": val_metrics,
        "selected_layers": layers,
    }
    probe = EdgeProbe(heads, in_features, check_matrix, meta)
    probe.bind(detector_sites, device)
    Path(cfg.output_path).parent.mkdir(parents=True, exist_ok=True)
    probe.save(cfg.output_path)
    return probe

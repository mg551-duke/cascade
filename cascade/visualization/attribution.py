"""Logical-decision attribution (saliency) for Cascade traces.

Attribution answers "which detector nodes drove the final logical decision?".
Two faithful methods are supported:

* ``grad_x_activation`` -- per-layer ``(d logit / d h) * h`` summed over channels,
  gathered at detector nodes. Cheap, single backward pass.
* ``integrated_gradients`` -- path integral of input gradients from a zero
  syndrome baseline, attributed to the input detector nodes (stored at layer 0).

These are saliency maps of the *trained network's* decision; they are labelled
"logical-decision attribution (saliency)" and are never interpreted as physical
error probabilities.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn

from .edge_probe import gather_nodes


class GradHiddenCapture:
    """Capture per-layer hidden states (with retained grads) for attribution."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.blocks: List[nn.Module] = list(getattr(model, "blocks", []))
        self.num_blocks = len(self.blocks)
        self.hidden: Dict[int, torch.Tensor] = {}
        self._handles = []

    def _pre_hook(self, index: int):
        def hook(_module, inputs):
            if inputs and isinstance(inputs[0], torch.Tensor):
                h = inputs[0]
                if h.requires_grad:
                    h.retain_grad()
                self.hidden[index] = h

        return hook

    def __enter__(self) -> "GradHiddenCapture":
        for i, block in enumerate(self.blocks):
            self._handles.append(block.register_forward_pre_hook(self._pre_hook(i)))
        readout = getattr(self.model, "readout", None)
        if readout is not None:
            self._handles.append(readout.register_forward_pre_hook(self._pre_hook(self.num_blocks)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


def _as_logits(out: torch.Tensor) -> torch.Tensor:
    logits = out
    if logits.ndim == 1:
        logits = logits.reshape(-1, 1)
    return logits


def _target_indices(num_obs: int, target: str, observable_index: Optional[int]) -> int:
    if target == "observable_index" and observable_index is not None:
        return int(min(max(observable_index, 0), num_obs - 1))
    return int(min(max(observable_index or 0, 0), num_obs - 1))


def grad_x_activation(
    model: nn.Module,
    x: torch.Tensor,
    selected_layers: List[int],
    detector_sites: np.ndarray,
    observable_index: int,
) -> Dict[int, np.ndarray]:
    """Per-layer node attribution ``(grad * activation)`` -> {layer: [B, num_nodes]}."""
    sites = torch.as_tensor(np.asarray(detector_sites, dtype=np.int64), device=x.device)
    model.zero_grad(set_to_none=True)
    x = x.detach().clone().requires_grad_(True)
    cap = GradHiddenCapture(model)
    with cap:
        logits = _as_logits(model(x))
        obs = min(observable_index, logits.shape[1] - 1)
        target = logits[:, obs].sum()
        target.backward()
    attr: Dict[int, np.ndarray] = {}
    for layer in selected_layers:
        h = cap.hidden.get(layer)
        if h is None or h.grad is None:
            continue
        contrib = (h.grad * h).sum(dim=1)  # [B, *spatial]
        nodes = gather_nodes(contrib.unsqueeze(1), sites).squeeze(-1)  # [B, num_nodes]
        attr[layer] = nodes.detach().float().cpu().numpy()
    model.zero_grad(set_to_none=True)
    return attr


def integrated_gradients_input(
    model: nn.Module,
    x: torch.Tensor,
    detector_sites: np.ndarray,
    observable_index: int,
    steps: int,
) -> np.ndarray:
    """Integrated gradients of the logit w.r.t. the input, at detector nodes -> [B, num_nodes]."""
    sites = torch.as_tensor(np.asarray(detector_sites, dtype=np.int64), device=x.device)
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for step in range(1, steps + 1):
        alpha = step / steps
        xi = (baseline + alpha * (x - baseline)).detach().requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = _as_logits(model(xi))
        obs = min(observable_index, logits.shape[1] - 1)
        logits[:, obs].sum().backward()
        total = total + xi.grad.detach()
    avg_grad = total / steps
    ig = (avg_grad * (x - baseline)).sum(dim=1)  # [B, *spatial]
    nodes = gather_nodes(ig.unsqueeze(1), sites).squeeze(-1)
    model.zero_grad(set_to_none=True)
    return nodes.detach().float().cpu().numpy()


def compute_attribution(
    model: nn.Module,
    x: torch.Tensor,
    selected_layers: List[int],
    detector_sites: np.ndarray,
    num_obs: int,
    method: str,
    target: str,
    observable_index: Optional[int],
    steps: int,
) -> Dict[int, np.ndarray]:
    if method == "none":
        return {}
    obs = _target_indices(num_obs, target, observable_index)
    attr = grad_x_activation(model, x, selected_layers, detector_sites, obs)
    if method == "integrated_gradients":
        attr[selected_layers[0] if selected_layers else 0] = integrated_gradients_input(
            model, x, detector_sites, obs, steps
        )
    return attr

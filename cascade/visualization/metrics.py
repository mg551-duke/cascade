"""Node feature summaries and uncertainty metrics for Cascade traces.

All quantities are *learned-feature* summaries. ``node_energy`` is the L2 norm of
the calibration-normalized hidden vector at a detector node; it is a measure of
*feature activity*, not a physical probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class LayerCalibration:
    """Per-channel mean/std for one layer, plus optional PCA components."""

    mean: np.ndarray  # [C]
    std: np.ndarray  # [C]
    pca_components: Optional[np.ndarray] = None  # [3, C]


def _channels_last_valid(h: np.ndarray, valid_flat: Optional[np.ndarray]) -> np.ndarray:
    """Reshape ``[N, C, *S]`` to ``[M, C]`` over valid spatial nodes only."""
    n, c = h.shape[0], h.shape[1]
    x = np.moveaxis(h, 1, -1).reshape(n, -1, c)  # [N, S, C]
    if valid_flat is not None:
        x = x[:, valid_flat, :]
    return x.reshape(-1, c)


def fit_layer_calibration(
    hidden: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    *,
    fit_pca: bool = True,
    pca_k: int = 3,
) -> LayerCalibration:
    """Fit per-channel mean/std (and optional PCA) from calibration hidden states.

    ``hidden`` has shape ``[N, C, *spatial]``; ``valid_mask`` has shape
    ``*spatial`` and selects real detector nodes.
    """
    valid_flat = None if valid_mask is None else valid_mask.reshape(-1).astype(bool)
    x = _channels_last_valid(np.asarray(hidden, dtype=np.float32), valid_flat)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    mean = mean.astype(np.float32)
    components = None
    if fit_pca and x.shape[0] > pca_k and x.shape[1] >= pca_k:
        xn = (x - mean) / std
        xn = xn - xn.mean(axis=0, keepdims=True)
        try:
            _, _, vt = np.linalg.svd(xn, full_matrices=False)
            components = vt[:pca_k].astype(np.float32)
        except np.linalg.LinAlgError:
            components = None
    return LayerCalibration(mean=mean, std=std, pca_components=components)


def _broadcast_channels(vec: np.ndarray, ndim: int) -> np.ndarray:
    shape = [1, vec.shape[0]] + [1] * (ndim - 2)
    return vec.reshape(shape)


def node_energy(
    h: np.ndarray,
    calibration: Optional[LayerCalibration] = None,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """L2 norm of the (calibration-normalized) hidden vector per node.

    Returns ``[B, *spatial]`` ("feature activity").
    """
    h = np.asarray(h, dtype=np.float32)
    c = h.shape[1]
    if calibration is not None:
        mean = _broadcast_channels(calibration.mean, h.ndim)
        std = _broadcast_channels(calibration.std, h.ndim)
        norm = (h - mean) / std
    else:
        norm = h
    energy = np.sqrt((norm ** 2).sum(axis=1) / max(1, c))
    if valid_mask is not None:
        energy = energy * valid_mask[None].astype(energy.dtype)
    return energy


def node_delta_energy(
    delta: np.ndarray,
    calibration: Optional[LayerCalibration] = None,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Norm of the per-node change contributed by a residual block ("feature change")."""
    delta = np.asarray(delta, dtype=np.float32)
    c = delta.shape[1]
    if calibration is not None:
        std = _broadcast_channels(calibration.std, delta.ndim)
        norm = delta / std
    else:
        norm = delta
    energy = np.sqrt((norm ** 2).sum(axis=1) / max(1, c))
    if valid_mask is not None:
        energy = energy * valid_mask[None].astype(energy.dtype)
    return energy


def project_pca3(
    h: np.ndarray,
    calibration: LayerCalibration,
    valid_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Project hidden states onto 3 PCA components -> ``[B, *spatial, 3]``."""
    if calibration.pca_components is None:
        return None
    h = np.asarray(h, dtype=np.float32)
    mean = _broadcast_channels(calibration.mean, h.ndim)
    std = _broadcast_channels(calibration.std, h.ndim)
    norm = (h - mean) / std
    xm = np.moveaxis(norm, 1, -1)  # [B, *S, C]
    proj = xm @ calibration.pca_components.T  # [B, *S, 3]
    if valid_mask is not None:
        proj = proj * valid_mask[..., None].astype(proj.dtype)[None]
    return proj


def binary_uncertainty(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Uncertainty for independent binary observables.

    Returns (entropy, margin) per sample. ``entropy`` is the mean per-observable
    binary entropy (nats); ``margin`` is ``mean(|p - 0.5|) * 2`` in ``[0, 1]``.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    if ent.ndim == 1:
        return ent, np.abs(p - 0.5) * 2.0
    return ent.mean(axis=-1), (np.abs(p - 0.5) * 2.0).mean(axis=-1)


def multiclass_uncertainty(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Uncertainty for a softmax distribution: (entropy, top1-top2 margin)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    entropy = -(p * np.log(p)).sum(axis=-1)
    ordered = np.sort(p, axis=-1)
    margin = ordered[..., -1] - ordered[..., -2] if p.shape[-1] >= 2 else ordered[..., -1]
    return entropy, margin

"""Directional feature flow from a Cascade geometry convolution.

A residual block mixes neighbouring detector features through a small
convolution. We decompose that convolution into its individual spatial *taps*
and measure, per target node, how much feature signal flows in from each
neighbour direction. The result is a list of top-magnitude directed messages
``[target_node, source_node, dt, dx, dy, magnitude]``.

This is a faithful decomposition of the learned linear mixing -- it is **not** a
belief-propagation message. ``magnitude`` is an L2 feature-contribution norm.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F


def _conv3d_module(conv_module) -> Optional[torch.nn.Conv3d]:
    inner = getattr(conv_module, "conv", conv_module)
    if isinstance(inner, torch.nn.Conv3d):
        return inner
    return None  # depthwise / factorized convs are not single-tap decomposable here


def directional_flow_surface(
    conv_module,
    z_conv_in: torch.Tensor,
    detector_sites: np.ndarray,
    valid_mask: np.ndarray,
    topk: int,
    device: torch.device,
) -> Optional[List[np.ndarray]]:
    """Per-sample top-K directed messages for a surface ``SurfaceConv3d`` block.

    Returns a list (one per sample) of ``[M, 6]`` arrays, or ``None`` if the
    convolution is not single-tap decomposable.
    """
    conv = _conv3d_module(conv_module)
    if conv is None:
        return None
    weight = conv.weight.detach().to(device)  # [mid, mid, kt, ks, ks]
    kt, ks, ks2 = weight.shape[2], weight.shape[3], weight.shape[4]
    pt, ps = kt // 2, ks // 2
    z = z_conv_in.to(device)
    batch = z.shape[0]

    offsets: List[tuple] = []
    mags: List[np.ndarray] = []
    for it in range(kt):
        for ix in range(ks):
            for iy in range(ks2):
                dt, dx, dy = it - pt, ix - ps, iy - ps
                if dt == 0 and dx == 0 and dy == 0:
                    continue  # self-tap is not "flow"
                tap = torch.zeros_like(weight)
                tap[:, :, it, ix, iy] = weight[:, :, it, ix, iy]
                with torch.no_grad():
                    out = F.conv3d(z, tap, padding=(pt, ps, ps))  # [B, mid, T, X, Y]
                    mag = torch.linalg.vector_norm(out, dim=1)  # [B, T, X, Y]
                offsets.append((dt, dx, dy))
                mags.append(mag.detach().float().cpu().numpy())
    if not offsets:
        return None

    sites = np.asarray(detector_sites, dtype=int)
    if sites.size == 0:
        return [np.zeros((0, 6), dtype=np.float32) for _ in range(batch)]
    site_index = (sites[:, 0], sites[:, 1], sites[:, 2])
    site_to_det = {tuple(int(v) for v in s): i for i, s in enumerate(sites)}
    grid = valid_mask.shape

    results: List[np.ndarray] = []
    for b in range(batch):
        rows: List[tuple] = []
        for ti, (dt, dx, dy) in enumerate(offsets):
            md = mags[ti][b][site_index]  # [D] magnitude at each detector target
            for d in range(sites.shape[0]):
                m = float(md[d])
                if m <= 0.0:
                    continue
                t, x, y = int(sites[d, 0]), int(sites[d, 1]), int(sites[d, 2])
                st, sx, sy = t + dt, x + dx, y + dy
                if not (0 <= st < grid[0] and 0 <= sx < grid[1] and 0 <= sy < grid[2]):
                    continue
                sidx = site_to_det.get((st, sx, sy), -1)
                rows.append((d, sidx, dt, dx, dy, m))
        rows.sort(key=lambda r: r[5], reverse=True)
        results.append(np.asarray(rows[: max(0, topk)], dtype=np.float32).reshape(-1, 6))
    return results

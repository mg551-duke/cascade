from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .bb import BBCodeGeometry, bb_check_to_data_edges
from .config import CascadeModelConfig
from .convs import CheckToDataTorusConv, SurfaceConv3d, _shift_time_space
from .convs_triton import make_bb_convolution
from .surface import SurfaceDetectorGeometry


class SurfacePointwise(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class BBPointwise(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 4, 5, 1)
        y = self.proj(y)
        return y.permute(0, 5, 1, 2, 3, 4).contiguous()


def mup_width_lr_scale(config: CascadeModelConfig) -> float:
    if config.parameterization != "mup":
        return 1.0
    if config.hidden_dim <= 0 or config.mup_base_width <= 0:
        raise ValueError("MuP scaling requires positive hidden_dim and mup_base_width")
    return config.mup_base_width / config.hidden_dim


class MupReadoutLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, config: CascadeModelConfig):
        super().__init__(in_features, out_features)
        self.output_scale = mup_width_lr_scale(config)
        if config.parameterization == "mup" and config.mup_readout_zero_init:
            nn.init.zeros_(self.weight)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) * self.output_scale


def make_readout_head(hidden_dim: int, out_features: int, config: CascadeModelConfig) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, 2 * hidden_dim),
        nn.SiLU(),
        MupReadoutLinear(2 * hidden_dim, out_features, config),
    )


class SurfaceInputEmbedding(nn.Module):
    def __init__(self, input_channels: int, hidden_dim: int):
        super().__init__()
        if input_channels < 1:
            raise ValueError("Surface input embedding requires at least one channel")
        self.event_embedding = nn.Embedding(2, hidden_dim)
        self.extra_projection = (
            SurfacePointwise(input_channels - 1, hidden_dim) if input_channels > 1 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bits = (x[:, 0] > 0.5).long()
        h = self.event_embedding(bits).permute(0, 4, 1, 2, 3).contiguous()
        if self.extra_projection is not None:
            h = h + self.extra_projection(x[:, 1:])
        return h


class BBInputEmbedding(nn.Module):
    def __init__(self, input_channels: int, hidden_dim: int):
        super().__init__()
        if input_channels < 1:
            raise ValueError("BB input embedding requires at least one channel")
        self.event_embedding = nn.Embedding(2, hidden_dim)
        self.extra_projection = BBPointwise(input_channels - 1, hidden_dim) if input_channels > 1 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bits = (x[:, 0] > 0.5).long()
        h = self.event_embedding(bits).permute(0, 5, 1, 2, 3, 4).contiguous()
        if self.extra_projection is not None:
            h = h + self.extra_projection(x[:, 1:])
        return h


class BBNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.bn = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, p, ell, m = x.shape
        y = x.reshape(b, c, t * p, ell, m)
        y = self.bn(y)
        return y.reshape(b, c, t, p, ell, m)


class CascadeBlock(nn.Module):
    def __init__(self, config: CascadeModelConfig, bb_geometry: Optional[BBCodeGeometry] = None):
        super().__init__()
        h = config.hidden_dim
        mid = max(1, h // config.bottleneck_factor)
        if config.code_family == "surface":
            norm = nn.BatchNorm3d
            pointwise = SurfacePointwise
            conv = SurfaceConv3d(
                mid,
                config.conv_kernel_time,
                config.conv_kernel_space,
                bias=False,
                use_depthwise_spatial=config.use_depthwise_spatial,
            )
        elif config.code_family == "bb":
            if bb_geometry is None:
                raise ValueError("BB geometry is required for BB Cascade blocks")
            norm = BBNorm
            pointwise = BBPointwise
            conv = make_bb_convolution(
                bb_geometry.spec,
                mid,
                config.conv_kernel_time,
                config.bb_convolution,
                backend=config.bb_conv_backend,
                bias=False,
            )
        else:
            raise ValueError(f"Unsupported code family {config.code_family!r}")
        self.norm1 = norm(h)
        self.reduce = pointwise(h, mid)
        self.norm2 = norm(mid)
        self.conv = conv
        self.norm3 = norm(mid)
        self.expand = pointwise(mid, h)
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.act(self.norm1(h))
        z = self.reduce(z)
        z = self.act(self.norm2(z))
        z = self.conv(z)
        z = self.act(self.norm3(z))
        return self.expand(z)


class SurfaceReadout(nn.Module):
    def __init__(self, hidden_dim: int, num_observables: int, config: CascadeModelConfig):
        super().__init__()
        self.head = make_readout_head(hidden_dim, num_observables, config)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        mask = valid_mask.to(dtype=h.dtype, device=h.device)
        denom = mask.sum().clamp_min(1.0)
        pooled = (h * mask).sum(dim=(2, 3, 4)) / denom
        return self.head(pooled)


class SurfaceLogicalReadout(nn.Module):
    def __init__(self, hidden_dim: int, geometry: SurfaceDetectorGeometry, config: CascadeModelConfig):
        super().__init__()
        self.register_buffer(
            "data_scatter_weights",
            torch.from_numpy(geometry.data_scatter_weights.astype(np.float32)),
            persistent=False,
        )
        self.register_buffer(
            "logical_data_supports",
            torch.from_numpy(geometry.logical_data_supports.astype(np.float32)),
            persistent=False,
        )
        self.head = make_readout_head(hidden_dim, 1, config)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        scatter = self.data_scatter_weights.to(dtype=h.dtype, device=h.device)
        supports = self.logical_data_supports.to(dtype=h.dtype, device=h.device)
        data_features = torch.einsum("bctxy,qtxy->bqc", h, scatter)
        denom = supports.sum(dim=1).clamp_min(1.0)
        pooled = torch.einsum("bqc,oq->boc", data_features, supports) / denom.reshape(1, -1, 1)
        return self.head(pooled).squeeze(-1)


def scatter_bb_checks_to_data(h: torch.Tensor, geometry: BBCodeGeometry) -> torch.Tensor:
    spec = geometry.spec
    b, c, t, _, ell, m = h.shape
    data = h.new_zeros((b, c, t, 2, ell, m))
    counts = h.new_zeros((2,))
    for check_plane, data_half, dx, dy in bb_check_to_data_edges(spec):
        sx = (-dx) % spec.ell
        sy = (-dy) % spec.m
        if sx > spec.ell // 2:
            sx -= spec.ell
        if sy > spec.m // 2:
            sy -= spec.m
        data[:, :, :, data_half] = data[:, :, :, data_half] + _shift_time_space(
            h[:, :, :, check_plane], 0, sx, sy
        )
        counts[data_half] += 1
    data = data / counts.reshape(1, 1, 1, 2, 1, 1).clamp_min(1.0)
    return data


class BBLogicalReadout(nn.Module):
    def __init__(self, hidden_dim: int, geometry: BBCodeGeometry, task_basis: str, config: CascadeModelConfig):
        super().__init__()
        self.geometry = geometry
        self.scatter_mode = config.bb_readout_scatter
        if self.scatter_mode == "learned":
            self.scatter = CheckToDataTorusConv(geometry.spec, hidden_dim, hidden_dim, time_offsets=(0,))
        elif self.scatter_mode == "fixed":
            self.scatter = None
        else:
            raise ValueError(f"Unsupported BB readout scatter {self.scatter_mode!r}")
        supports = geometry.logical_supports(task_basis)  # [O,2,ell,m]
        self.register_buffer("supports", torch.from_numpy(supports.astype(np.float32)), persistent=False)
        self.head = make_readout_head(hidden_dim, 1, config)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if self.scatter is None:
            data = scatter_bb_checks_to_data(h, self.geometry)
        else:
            data = self.scatter(h)
        supports = self.supports.to(dtype=data.dtype, device=data.device)
        denom = (supports.sum(dim=(1, 2, 3)) * data.shape[2]).clamp_min(1.0)
        pooled = torch.einsum("bhtplm,oplm->boh", data, supports) / denom.reshape(1, -1, 1)
        logits = self.head(pooled).squeeze(-1)
        return logits


@dataclass
class CascadeTrace:
    node_energy: list[torch.Tensor]
    node_delta_energy: list[torch.Tensor]
    logical_logits: list[torch.Tensor]
    logical_probs: list[torch.Tensor]

    def as_detached_cpu(self) -> dict[str, list[np.ndarray]]:
        return {
            "node_energy": [x.detach().float().cpu().numpy() for x in self.node_energy],
            "node_delta_energy": [x.detach().float().cpu().numpy() for x in self.node_delta_energy],
            "logical_logits": [x.detach().float().cpu().numpy() for x in self.logical_logits],
            "logical_probs": [x.detach().float().cpu().numpy() for x in self.logical_probs],
        }


class CascadeNet(nn.Module):
    def __init__(self, config: CascadeModelConfig, geometry: SurfaceDetectorGeometry | BBCodeGeometry):
        super().__init__()
        self.config = config
        self.geometry = geometry
        if config.code_family == "surface":
            if not isinstance(geometry, SurfaceDetectorGeometry):
                raise TypeError("Surface CascadeNet requires SurfaceDetectorGeometry")
            if config.input_embedding == "binary_embedding":
                self.input = SurfaceInputEmbedding(config.input_channels, config.hidden_dim)
            elif config.input_embedding == "linear_projection":
                self.input = SurfacePointwise(config.input_channels, config.hidden_dim)
            else:
                raise ValueError(f"Unsupported input embedding {config.input_embedding!r}")
            mask = torch.from_numpy(geometry.valid_mask.astype(np.float32)).reshape(
                1, 1, *geometry.valid_mask.shape
            )
            num_obs = config.num_observables or geometry.num_observables
            if config.readout == "global_pool_debug":
                self.readout = SurfaceReadout(config.hidden_dim, num_obs, config)
            else:
                self.readout = SurfaceLogicalReadout(config.hidden_dim, geometry, config)
            bb_geometry = None
        elif config.code_family == "bb":
            if not isinstance(geometry, BBCodeGeometry):
                raise TypeError("BB CascadeNet requires BBCodeGeometry")
            if config.input_embedding == "binary_embedding":
                self.input = BBInputEmbedding(config.input_channels, config.hidden_dim)
            elif config.input_embedding == "linear_projection":
                self.input = BBPointwise(config.input_channels, config.hidden_dim)
            else:
                raise ValueError(f"Unsupported input embedding {config.input_embedding!r}")
            mask = torch.from_numpy(geometry.valid_mask.astype(np.float32)).reshape(
                1, 1, *geometry.valid_mask.shape
            )
            self.readout = BBLogicalReadout(config.hidden_dim, geometry, config.task_basis, config)
            bb_geometry = geometry
        else:
            raise ValueError(f"Unsupported code family {config.code_family!r}")
        self.register_buffer("valid_mask", mask, persistent=False)
        self.blocks = nn.ModuleList([CascadeBlock(config, bb_geometry) for _ in range(config.depth)])
        self.residual_scale = 1.0 / sqrt(2 * config.depth) if config.residual_scale == "paper" else 1.0

    @property
    def num_observables(self) -> int:
        if self.config.code_family == "bb":
            return self.geometry.num_observables
        return self.config.num_observables or self.geometry.num_observables

    def _masked(self, h: torch.Tensor) -> torch.Tensor:
        return h * self.valid_mask.to(dtype=h.dtype, device=h.device)

    def _energy(self, h: torch.Tensor) -> torch.Tensor:
        return torch.linalg.vector_norm(h.float(), dim=1) / sqrt(max(1, h.shape[1]))

    def forward(self, x: torch.Tensor, return_trace: Optional[bool] = None) -> Any:
        return_trace = self.config.return_trace if return_trace is None else return_trace
        h = self._masked(self.input(x))
        trace = CascadeTrace([], [], [], []) if return_trace else None
        if trace is not None:
            logits = self.readout(h, self.valid_mask)
            trace.node_energy.append(self._energy(h))
            trace.node_delta_energy.append(torch.zeros_like(trace.node_energy[-1]))
            trace.logical_logits.append(logits)
            trace.logical_probs.append(torch.sigmoid(logits))
        use_ckpt = (
            self.config.grad_checkpoint
            and trace is None
            and self.training
            and torch.is_grad_enabled()
        )
        for block in self.blocks:
            if use_ckpt:
                delta = checkpoint(block, h, use_reentrant=False)
            else:
                delta = block(h)
            h = self._masked(h + delta * self.residual_scale)
            if trace is not None:
                logits = self.readout(h, self.valid_mask)
                trace.node_energy.append(self._energy(h))
                trace.node_delta_energy.append(self._energy(delta))
                trace.logical_logits.append(logits)
                trace.logical_probs.append(torch.sigmoid(logits))
        logits = self.readout(h, self.valid_mask)
        if trace is not None:
            return {"logits": logits, "trace": trace}
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

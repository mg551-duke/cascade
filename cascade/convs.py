from __future__ import annotations

from math import sqrt
from typing import Iterable

import torch
from torch import nn

from .bb import BBCodeSpec, bb_check_to_check_offsets, bb_check_to_data_edges, signed_delta


class SurfaceConv3d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_time: int = 3,
        kernel_space: int = 3,
        bias: bool = False,
        use_depthwise_spatial: bool = False,
    ):
        super().__init__()
        padding = (kernel_time // 2, kernel_space // 2, kernel_space // 2)
        self.use_depthwise_spatial = bool(use_depthwise_spatial)
        if self.use_depthwise_spatial:
            self.conv = nn.Sequential(
                nn.Conv3d(
                    channels,
                    channels,
                    kernel_size=(1, kernel_space, kernel_space),
                    padding=(0, kernel_space // 2, kernel_space // 2),
                    groups=channels,
                    bias=False,
                ),
                nn.Conv3d(
                    channels,
                    channels,
                    kernel_size=(kernel_time, 1, 1),
                    padding=(kernel_time // 2, 0, 0),
                    bias=bias,
                ),
            )
        else:
            self.conv = nn.Conv3d(
                channels,
                channels,
                kernel_size=(kernel_time, kernel_space, kernel_space),
                padding=padding,
                bias=bias,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _shift_time_space(x: torch.Tensor, dt: int, dx: int, dy: int) -> torch.Tensor:
    """Return tensor y where y[..., t, x, y] reads x[..., t+dt, x+dx, y+dy]."""
    if dt:
        out = torch.zeros_like(x)
        t = x.shape[2]
        if dt > 0:
            if dt < t:
                out[:, :, : t - dt] = x[:, :, dt:]
        else:
            if -dt < t:
                out[:, :, -dt:] = x[:, :, : t + dt]
        x = out
    if dx or dy:
        x = torch.roll(x, shifts=(-dx, -dy), dims=(-2, -1))
    return x


class BBTorusConv(nn.Module):
    """Reference PyTorch generalized torus convolution on BB check planes.

    Input/output shape is `[B, C, T, 2, ell, m]`.
    """

    def __init__(
        self,
        spec: BBCodeSpec,
        channels: int,
        kernel_time: int = 3,
        bias: bool = False,
        offsets: Iterable[tuple[int, int, int, int]] | None = None,
    ):
        super().__init__()
        self.spec = spec
        self.channels = channels
        spatial_offsets = list(offsets if offsets is not None else bb_check_to_check_offsets(spec))
        time_offsets = list(range(-(kernel_time // 2), kernel_time // 2 + 1))
        self.offsets = [(po, pi, dt, dx, dy) for dt in time_offsets for po, pi, dx, dy in spatial_offsets]
        self.weight = nn.Parameter(torch.empty(len(self.offsets), channels, channels))
        self.bias = nn.Parameter(torch.zeros(2, channels)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / sqrt(max(1, channels * len(self.offsets))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 6 or x.shape[3] != 2:
            raise ValueError(f"BBTorusConv expects [B,C,T,2,ell,m], got {tuple(x.shape)}")
        b, _, t, _, ell, m = x.shape
        y = x.new_zeros((b, self.channels, t, 2, ell, m))
        for i, (po, pi, dt, dx, dy) in enumerate(self.offsets):
            src = _shift_time_space(x[:, :, :, pi], dt, dx, dy)
            contrib = torch.einsum("bctxy,co->botxy", src, self.weight[i])
            y[:, :, :, po] = y[:, :, :, po] + contrib
        if self.bias is not None:
            y = y + self.bias.T.reshape(1, self.channels, 1, 2, 1, 1)
        return y


class CheckToDataTorusConv(nn.Module):
    """Reference BB Tanner convolution from check planes to data halves."""

    def __init__(
        self,
        spec: BBCodeSpec,
        in_channels: int,
        out_channels: int,
        time_offsets: Iterable[int] = (0,),
    ):
        super().__init__()
        self.spec = spec
        edges = bb_check_to_data_edges(spec)
        self.edges = [
            (dt, check_plane, data_half, dx, dy)
            for dt in time_offsets
            for check_plane, data_half, dx, dy in edges
        ]
        self.weight = nn.Parameter(torch.empty(len(self.edges), in_channels, out_channels))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / sqrt(max(1, in_channels * len(self.edges))))

    def forward(self, checks: torch.Tensor) -> torch.Tensor:
        b, _, t, _, ell, m = checks.shape
        data = checks.new_zeros((b, self.weight.shape[2], t, 2, ell, m))
        for i, (dt, check_plane, data_half, dx, dy) in enumerate(self.edges):
            sx, sy = signed_delta((-dx) % self.spec.ell, (-dy) % self.spec.m, self.spec.ell, self.spec.m)
            src = _shift_time_space(checks[:, :, :, check_plane], dt, sx, sy)
            contrib = torch.einsum("bctxy,co->botxy", src, self.weight[i])
            data[:, :, :, data_half] = data[:, :, :, data_half] + contrib
        return data


class DataToCheckTorusConv(nn.Module):
    """Reference BB Tanner convolution from data halves back to check planes."""

    def __init__(
        self,
        spec: BBCodeSpec,
        in_channels: int,
        out_channels: int,
        time_offsets: Iterable[int] = (0,),
    ):
        super().__init__()
        self.spec = spec
        edges = bb_check_to_data_edges(spec)
        self.edges = [
            (dt, check_plane, data_half, dx, dy)
            for dt in time_offsets
            for check_plane, data_half, dx, dy in edges
        ]
        self.weight = nn.Parameter(torch.empty(len(self.edges), in_channels, out_channels))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / sqrt(max(1, in_channels * len(self.edges))))

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        b, _, t, _, ell, m = data.shape
        checks = data.new_zeros((b, self.weight.shape[2], t, 2, ell, m))
        for i, (dt, check_plane, data_half, dx, dy) in enumerate(self.edges):
            sx, sy = signed_delta(dx, dy, self.spec.ell, self.spec.m)
            src = _shift_time_space(data[:, :, :, data_half], dt, sx, sy)
            contrib = torch.einsum("bctxy,co->botxy", src, self.weight[i])
            checks[:, :, :, check_plane] = checks[:, :, :, check_plane] + contrib
        return checks


class BBFactorizedTorusConv(nn.Module):
    """BB convolution factored through Tanner graph data nodes.

    For the paper-default `kernel_time=3`, each bipartite step uses two temporal
    offsets. Composing the steps gives the same three-step temporal receptive
    field as the direct check-to-check convolution while learning fewer
    direction-specific relations per step.
    """

    def __init__(self, spec: BBCodeSpec, channels: int, kernel_time: int = 3):
        super().__init__()
        half = kernel_time // 2
        if half <= 0:
            check_to_data_time = (0,)
            data_to_check_time = (0,)
        else:
            check_to_data_time = tuple(range(0, half + 1))
            data_to_check_time = tuple(range(-half, 1))
        self.check_to_data = CheckToDataTorusConv(spec, channels, channels, check_to_data_time)
        self.data_to_check = DataToCheckTorusConv(spec, channels, channels, data_to_check_time)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.data_to_check(self.check_to_data(x))


def bb_direct_receptive_field(spec: BBCodeSpec) -> set[tuple[int, int, int, int]]:
    return set(bb_check_to_check_offsets(spec))


def bb_factorized_receptive_field(spec: BBCodeSpec) -> set[tuple[int, int, int, int]]:
    edges = bb_check_to_data_edges(spec)
    out: set[tuple[int, int, int, int]] = set()
    for po, half_o, dx_o, dy_o in edges:
        for pi, half_i, dx_i, dy_i in edges:
            if half_o != half_i:
                continue
            dx = (dx_o - dx_i) % spec.ell
            dy = (dy_o - dy_i) % spec.m
            sx, sy = signed_delta(dx, dy, spec.ell, spec.m)
            out.add((po, pi, sx, sy))
    return out

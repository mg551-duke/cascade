"""Optional Triton backend selection for BB torus convolutions.

PyTorch implementations in :mod:`cascade.convs` are the reference semantics.
This module keeps the backend boundary explicit: callers can request the
reference implementation, request an automatic Triton attempt with fallback, or
force Triton and receive a clear error when no compiled kernel is available.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Literal, Optional

from torch import nn

from .bb import BBCodeSpec
from .convs import BBFactorizedTorusConv, BBTorusConv

BBConvolutionMode = Literal["factorized", "direct"]
BBConvolutionBackend = Literal["torch", "triton_auto", "triton"]


@dataclass(frozen=True)
class TritonStatus:
    available: bool
    version: Optional[str]
    reason: Optional[str] = None


@dataclass(frozen=True)
class BBConvBackendInfo:
    requested_backend: str
    selected_backend: str
    convolution_mode: str
    using_triton: bool
    reason: Optional[str]
    triton_version: Optional[str]


class TritonBackendUnavailable(RuntimeError):
    """Raised when the user explicitly requires Triton but it cannot be used."""


def triton_status() -> TritonStatus:
    try:
        triton = importlib.import_module("triton")
    except Exception as exc:  # pragma: no cover - depends on local environment
        return TritonStatus(False, None, f"{type(exc).__name__}: {exc}")
    return TritonStatus(True, getattr(triton, "__version__", None), None)


def _torch_conv(
    spec: BBCodeSpec,
    channels: int,
    kernel_time: int,
    mode: BBConvolutionMode,
    *,
    bias: bool,
) -> nn.Module:
    if mode == "factorized":
        if bias:
            raise ValueError("Factorized BB torus convolution does not support bias")
        return BBFactorizedTorusConv(spec, channels, kernel_time)
    if mode == "direct":
        return BBTorusConv(spec, channels, kernel_time, bias=bias)
    raise ValueError(f"Unsupported BB convolution mode {mode!r}")


def make_bb_convolution(
    spec: BBCodeSpec,
    channels: int,
    kernel_time: int,
    mode: BBConvolutionMode,
    *,
    backend: BBConvolutionBackend = "torch",
    bias: bool = False,
) -> nn.Module:
    """Create a BB convolution module with explicit backend provenance.

    The public reproduction currently uses the PyTorch reference kernels for
    both direct and factorized BB convolutions. `triton_auto` records why it
    falls back. `triton` is intentionally strict so benchmark configs cannot
    silently run different software than requested.
    """

    if backend == "torch":
        module = _torch_conv(spec, channels, kernel_time, mode, bias=bias)
        info = BBConvBackendInfo(
            requested_backend=backend,
            selected_backend="torch",
            convolution_mode=mode,
            using_triton=False,
            reason="reference_backend_requested",
            triton_version=None,
        )
        module.backend_info = info
        return module

    status = triton_status()
    if not status.available:
        if backend == "triton":
            raise TritonBackendUnavailable(f"Triton backend was required but is unavailable: {status.reason}")
        module = _torch_conv(spec, channels, kernel_time, mode, bias=bias)
        module.backend_info = BBConvBackendInfo(
            requested_backend=backend,
            selected_backend="torch",
            convolution_mode=mode,
            using_triton=False,
            reason="triton_unavailable",
            triton_version=status.version,
        )
        return module

    reason = "triton_kernel_not_implemented"
    if backend == "triton":
        raise TritonBackendUnavailable(
            "Triton is importable, but no Cascade BB torus kernel is registered yet."
        )
    module = _torch_conv(spec, channels, kernel_time, mode, bias=bias)
    module.backend_info = BBConvBackendInfo(
        requested_backend=backend,
        selected_backend="torch",
        convolution_mode=mode,
        using_triton=False,
        reason=reason,
        triton_version=status.version,
    )
    return module


__all__ = [
    "BBConvBackendInfo",
    "BBConvolutionBackend",
    "BBConvolutionMode",
    "TritonBackendUnavailable",
    "TritonStatus",
    "make_bb_convolution",
    "triton_status",
]

import torch
import pytest

from qldpc_bench.decoders.cascade.bb import get_bb_spec
from qldpc_bench.decoders.cascade.convs import (
    BBFactorizedTorusConv,
    BBTorusConv,
    SurfaceConv3d,
    bb_direct_receptive_field,
    bb_factorized_receptive_field,
)
from qldpc_bench.decoders.cascade.convs_triton import (
    TritonBackendUnavailable,
    TritonStatus,
    make_bb_convolution,
)


def test_surface_conv_preserves_shape():
    conv = SurfaceConv3d(4)
    x = torch.randn(2, 4, 3, 5, 5)
    assert conv(x).shape == x.shape


def test_surface_depthwise_spatial_conv_preserves_shape_and_uses_groups():
    conv = SurfaceConv3d(4, use_depthwise_spatial=True)
    x = torch.randn(2, 4, 3, 5, 5)

    assert conv(x).shape == x.shape
    assert conv.use_depthwise_spatial is True
    assert conv.conv[0].groups == 4
    assert conv.conv[0].kernel_size == (1, 3, 3)
    assert conv.conv[1].kernel_size == (3, 1, 1)


def test_bb_torus_conv_translation_equivariant():
    spec = get_bb_spec("bb72")
    conv = BBTorusConv(spec, channels=3, kernel_time=1)
    x = torch.randn(2, 3, 1, 2, spec.ell, spec.m)
    shifted = torch.roll(x, shifts=(1, -2), dims=(-2, -1))
    y1 = conv(shifted)
    y2 = torch.roll(conv(x), shifts=(1, -2), dims=(-2, -1))
    assert torch.allclose(y1, y2, atol=1e-5)


def test_bb_factorized_torus_conv_preserves_shape():
    spec = get_bb_spec("bb72")
    conv = BBFactorizedTorusConv(spec, channels=3, kernel_time=3)
    x = torch.randn(2, 3, 3, 2, spec.ell, spec.m)
    assert conv(x).shape == x.shape


def test_bb_direct_and_factorized_receptive_fields_match():
    spec = get_bb_spec("bb72")
    assert bb_direct_receptive_field(spec) == bb_factorized_receptive_field(spec)


def test_bb_triton_auto_backend_falls_back_with_metadata(monkeypatch):
    spec = get_bb_spec("bb72")
    monkeypatch.setattr(
        "qldpc_bench.decoders.cascade.convs_triton.triton_status",
        lambda: TritonStatus(False, None, "not installed"),
    )

    conv = make_bb_convolution(spec, channels=3, kernel_time=3, mode="factorized", backend="triton_auto")
    x = torch.randn(2, 3, 3, 2, spec.ell, spec.m)

    assert isinstance(conv, BBFactorizedTorusConv)
    assert conv(x).shape == x.shape
    assert conv.backend_info.requested_backend == "triton_auto"
    assert conv.backend_info.selected_backend == "torch"
    assert conv.backend_info.reason == "triton_unavailable"
    assert conv.backend_info.using_triton is False


def test_forced_triton_backend_fails_loudly_when_unavailable(monkeypatch):
    spec = get_bb_spec("bb72")
    monkeypatch.setattr(
        "qldpc_bench.decoders.cascade.convs_triton.triton_status",
        lambda: TritonStatus(False, None, "not installed"),
    )

    with pytest.raises(TritonBackendUnavailable, match="required but is unavailable"):
        make_bb_convolution(spec, channels=3, kernel_time=3, mode="direct", backend="triton")

import pytest
import torch

pytest.importorskip("stim")

from qldpc_bench.decoders.cascade.bb import BBCodeGeometry
from qldpc_bench.decoders.cascade.config import CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.convs import BBFactorizedTorusConv, CheckToDataTorusConv, SurfaceConv3d
from qldpc_bench.decoders.cascade.convs_triton import TritonStatus
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.surface import SurfaceStimTask


def test_surface_model_forward_shape():
    task = SurfaceStimTask(distance=3, rounds=3, memory_basis="z", noise=NoiseConfig(p=0.001), seed=2)
    tensorizer = task.make_tensorizer(0.001)
    cfg = CascadeModelConfig(
        code_family="surface",
        distance=3,
        rounds=3,
        hidden_dim=8,
        depth=2,
        input_channels=tensorizer.input_channels,
        num_observables=tensorizer.geometry.num_observables,
        readout="logical_support_pool",
    )
    model = CascadeNet(cfg, tensorizer.geometry)
    x = torch.randn(4, tensorizer.input_channels, *tensorizer.geometry.valid_mask.shape)
    assert model(x).shape == (4, tensorizer.geometry.num_observables)
    assert model.input.event_embedding.weight.shape == (2, cfg.hidden_dim)
    assert model.readout.data_scatter_weights.shape[0] == len(tensorizer.geometry.final_data_qubits)


def test_surface_model_uses_depthwise_spatial_conv_when_configured():
    task = SurfaceStimTask(distance=3, rounds=3, memory_basis="z", noise=NoiseConfig(p=0.001), seed=2)
    tensorizer = task.make_tensorizer(0.001)
    cfg = CascadeModelConfig(
        code_family="surface",
        distance=3,
        rounds=3,
        hidden_dim=8,
        depth=1,
        input_channels=tensorizer.input_channels,
        num_observables=tensorizer.geometry.num_observables,
        use_depthwise_spatial=True,
    )
    model = CascadeNet(cfg, tensorizer.geometry)
    x = torch.randn(2, tensorizer.input_channels, *tensorizer.geometry.valid_mask.shape)

    assert isinstance(model.blocks[0].conv, SurfaceConv3d)
    assert model.blocks[0].conv.use_depthwise_spatial is True
    assert model.blocks[0].conv.conv[0].groups == cfg.hidden_dim // cfg.bottleneck_factor
    assert model(x).shape == (2, tensorizer.geometry.num_observables)


def test_bb_model_forward_shape_and_trace():
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    cfg = CascadeModelConfig(
        code_family="bb",
        distance=6,
        rounds=1,
        hidden_dim=8,
        depth=2,
        input_channels=2,
        bb_spec="bb72",
        data_mode="bb_code_capacity",
        task_basis="x",
        bb_readout_scatter="learned",
    )
    model = CascadeNet(cfg, geom)
    x = torch.randn(3, 2, 1, 2, geom.spec.ell, geom.spec.m)
    assert model(x).shape == (3, geom.num_observables)
    assert model.input.event_embedding.weight.shape == (2, cfg.hidden_dim)
    assert isinstance(model.blocks[0].conv, BBFactorizedTorusConv)
    assert model.blocks[0].conv.backend_info.requested_backend == "torch"
    assert model.blocks[0].conv.backend_info.selected_backend == "torch"
    assert isinstance(model.readout.scatter, CheckToDataTorusConv)
    out = model(x, return_trace=True)
    assert out["logits"].shape == (3, geom.num_observables)
    assert len(out["trace"].node_energy) == cfg.depth + 1


def test_bb_model_records_triton_auto_backend_fallback(monkeypatch):
    monkeypatch.setattr(
        "qldpc_bench.decoders.cascade.convs_triton.triton_status",
        lambda: TritonStatus(False, None, "not installed"),
    )
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    cfg = CascadeModelConfig(
        code_family="bb",
        distance=6,
        rounds=1,
        hidden_dim=8,
        depth=1,
        input_channels=2,
        bb_spec="bb72",
        data_mode="bb_code_capacity",
        task_basis="x",
        bb_conv_backend="triton_auto",
    )
    model = CascadeNet(cfg, geom)
    x = torch.randn(2, 2, 1, 2, geom.spec.ell, geom.spec.m)

    assert model(x).shape == (2, geom.num_observables)
    assert isinstance(model.blocks[0].conv, BBFactorizedTorusConv)
    assert model.blocks[0].conv.backend_info.requested_backend == "triton_auto"
    assert model.blocks[0].conv.backend_info.selected_backend == "torch"
    assert model.blocks[0].conv.backend_info.reason == "triton_unavailable"


def test_mup_readout_zero_init_and_output_scale():
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    cfg = CascadeModelConfig(
        code_family="bb",
        distance=6,
        rounds=1,
        hidden_dim=128,
        depth=1,
        input_channels=2,
        bb_spec="bb72",
        data_mode="bb_code_capacity",
        task_basis="x",
        parameterization="mup",
        mup_base_width=64,
        mup_readout_zero_init=True,
    )
    model = CascadeNet(cfg, geom)
    final = model.readout.head[2]
    x = torch.randn(2, 2, 1, 2, geom.spec.ell, geom.spec.m)

    assert final.output_scale == 0.5
    assert torch.count_nonzero(final.weight) == 0
    assert torch.count_nonzero(final.bias) == 0
    assert torch.count_nonzero(model(x)) == 0

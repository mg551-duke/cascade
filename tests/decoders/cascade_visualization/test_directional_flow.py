import numpy as np
import torch

from qldpc_bench.decoders.cascade.config import CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.surface_code_capacity import (
    RotatedSurfaceCode,
    SurfaceCodeCapacityTask,
    surface_code_capacity_geometry,
)
from qldpc_bench.decoders.cascade_visualization.directional_flow import directional_flow_surface
from qldpc_bench.decoders.cascade_visualization.hooks import BlockActivationCapture


def _model_geom():
    code = RotatedSurfaceCode.build(3)
    geom = surface_code_capacity_geometry(code, "z")
    cfg = CascadeModelConfig(
        code_family="surface",
        distance=3,
        rounds=1,
        hidden_dim=8,
        depth=2,
        task_basis="z",
        data_mode="surface_code_capacity",
        conv_kernel_time=1,
        num_observables=1,
        input_channels=2,
    )
    return CascadeNet(cfg, geom).eval(), geom


def test_directional_flow_shapes_and_offsets():
    model, geom = _model_geom()
    task = SurfaceCodeCapacityTask(distance=3, memory_basis="z", noise=NoiseConfig(model="data_depolarizing", p=0.1), seed=0)
    x = torch.from_numpy(task.sample_tensor_batch(4).inputs).float()
    with BlockActivationCapture(model) as cap:
        with torch.no_grad():
            model(x)
        conv_inputs = cap.conv_inputs()

    detector_sites = np.asarray(geom.detector_sites, dtype=int)
    res = directional_flow_surface(
        model.blocks[0].conv, conv_inputs[1], detector_sites, geom.valid_mask, topk=16, device=torch.device("cpu")
    )
    assert res is not None
    assert len(res) == 4  # one per sample
    for messages in res:
        assert messages.ndim == 2 and messages.shape[1] == 6
        assert messages.shape[0] <= 16
        if messages.shape[0]:
            # magnitudes sorted descending, non-negative
            mags = messages[:, 5]
            assert np.all(mags >= 0)
            assert np.all(np.diff(mags) <= 1e-5)
            # no self-message (offset 0,0,0)
            offsets = messages[:, 2:5]
            assert not np.any(np.all(offsets == 0, axis=1))


def test_directional_flow_none_for_depthwise():
    # A depthwise SurfaceConv3d (Sequential) is not single-tap decomposable.
    from qldpc_bench.decoders.cascade.convs import SurfaceConv3d

    conv = SurfaceConv3d(4, kernel_time=1, kernel_space=3, use_depthwise_spatial=True)
    z = torch.randn(2, 4, 1, 5, 5)
    res = directional_flow_surface(
        conv, z, np.zeros((3, 3), dtype=int), np.ones((1, 5, 5), dtype=bool), topk=8, device=torch.device("cpu")
    )
    assert res is None

import torch

from qldpc_bench.decoders.cascade.config import CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.surface_code_capacity import (
    RotatedSurfaceCode,
    SurfaceCodeCapacityTask,
    surface_code_capacity_geometry,
)
from qldpc_bench.decoders.cascade_visualization.hooks import BlockActivationCapture


def _tiny_model_and_batch():
    code = RotatedSurfaceCode.build(3)
    geom = surface_code_capacity_geometry(code, "z")
    cfg = CascadeModelConfig(
        code_family="surface",
        distance=3,
        rounds=1,
        hidden_dim=8,
        depth=3,
        task_basis="z",
        data_mode="surface_code_capacity",
        conv_kernel_time=1,
        num_observables=1,
        input_channels=2,
    )
    model = CascadeNet(cfg, geom).eval()
    task = SurfaceCodeCapacityTask(distance=3, memory_basis="z", noise=NoiseConfig(model="data_depolarizing", p=0.08), seed=0)
    batch = task.sample_tensor_batch(5)
    return model, torch.from_numpy(batch.inputs).float()


def test_hooks_capture_layers():
    model, x = _tiny_model_and_batch()
    with BlockActivationCapture(model) as cap:
        with torch.no_grad():
            model(x)
        hidden = cap.layer_hidden_states()
        deltas = cap.block_deltas()
        conv_in = cap.conv_inputs()
    assert len(hidden) == model.config.depth + 1
    assert len(deltas) == model.config.depth + 1
    assert deltas[0] is None
    assert deltas[1] is not None
    assert conv_in[1] is not None
    # every captured hidden state has the model hidden dim on the channel axis
    for h in hidden:
        assert h.shape[1] == model.config.hidden_dim


def test_hooks_preserve_model_output():
    model, x = _tiny_model_and_batch()
    with torch.no_grad():
        baseline = model(x)
    with BlockActivationCapture(model):
        with torch.no_grad():
            hooked = model(x)
    assert torch.allclose(baseline, hooked, atol=1e-6)


def test_hooks_removed_after_context():
    model, x = _tiny_model_and_batch()
    cap = BlockActivationCapture(model)
    with cap:
        with torch.no_grad():
            model(x)
    assert cap._handles == []

import torch

from qldpc_bench.decoders.cascade.bb import BBCodeGeometry
from qldpc_bench.decoders.cascade.config import CascadeModelConfig, TrainConfig
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.optim import (
    CascadeLRScheduler,
    CombinedMuonLion,
    build_optimizer,
    clip_grad_norm_finite,
    mup_learning_rate_scale,
    split_muon_lion_parameters,
)


def test_embeddings_are_grouped_with_lion_parameters():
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
    )
    model = CascadeNet(cfg, geom)
    muon_params, lion_params = split_muon_lion_parameters(model)
    muon_ids = {id(param) for param in muon_params}
    lion_ids = {id(param) for param in lion_params}
    event_embedding = model.input.event_embedding.weight

    assert id(event_embedding) in lion_ids
    assert id(event_embedding) not in muon_ids


def test_clip_grad_norm_finite_handles_large_finite_gradients():
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.tensor([1e30, 1e30])

    norm = clip_grad_norm_finite([param], max_norm=1.0)

    assert torch.isfinite(torch.tensor(norm))
    assert norm > 1e29
    assert torch.linalg.vector_norm(param.grad.double()) <= 1.000001


def test_mup_scales_hidden_matrix_learning_rates():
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
    )
    model = CascadeNet(cfg, geom)
    params = dict(model.named_parameters())
    hidden_weight = params["blocks.0.reduce.proj.weight"]
    input_weight = params["input.extra_projection.proj.weight"]
    final_readout = params["readout.head.2.weight"]

    assert mup_learning_rate_scale(model, "blocks.0.reduce.proj.weight", hidden_weight) == 0.5
    assert mup_learning_rate_scale(model, "input.extra_projection.proj.weight", input_weight) == 1.0
    assert mup_learning_rate_scale(model, "readout.head.2.weight", final_readout) == 1.0

    train = TrainConfig(lr_muon=3e-3, lr_lion=2e-4, warmup_steps=1)
    optimizer = build_optimizer(model, train)
    assert isinstance(optimizer, CombinedMuonLion)
    scaled_muon_groups = {
        group["cascade_lr_scale"]: group for group in optimizer.muon.param_groups
    }
    assert scaled_muon_groups[0.5]["base_lr"] == 1.5e-3
    assert scaled_muon_groups[1.0]["base_lr"] == 3e-3

    scheduler = CascadeLRScheduler(optimizer, train)
    scheduler.step()
    assert scaled_muon_groups[0.5]["lr"] == 1.5e-3
    assert scaled_muon_groups[1.0]["lr"] == 3e-3

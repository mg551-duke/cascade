"""Behavioral-fidelity tests pinning Cascade to the paper's described recipe.

Each test cites the source detail it locks in (docs/decoders/cascade.md, which
summarizes Gu et al., arXiv:2604.08358). These are deliberately exact so that an
accidental change to the architecture/training recipe fails loudly. See
docs/decoders/fidelity_audit.md for the full component-to-source mapping.
"""

from math import cos, pi, sqrt

import pytest
import torch
from torch import nn

from cascade.config import TrainConfig, curriculum_p
from cascade.metrics import logical_error_per_cycle
from cascade.model import CascadeNet, SurfaceLogicalReadout, SurfacePointwise
from cascade.optim import (
    CascadeLRScheduler,
    build_optimizer,
    split_muon_lion_named_parameters,
)

stim = pytest.importorskip("stim")

from cascade.config import CascadeModelConfig, NoiseConfig  # noqa: E402
from cascade.surface import SurfaceStimTask  # noqa: E402


def _surface_model(hidden_dim: int = 32, depth: int = 4, bottleneck_factor: int = 4) -> CascadeNet:
    task = SurfaceStimTask(distance=3, rounds=3, memory_basis="z", noise=NoiseConfig(p=0.001), seed=3)
    tensorizer = task.make_tensorizer(0.001)
    cfg = CascadeModelConfig(
        code_family="surface",
        distance=3,
        rounds=3,
        hidden_dim=hidden_dim,
        depth=depth,
        bottleneck_factor=bottleneck_factor,
        input_channels=tensorizer.input_channels,
        num_observables=tensorizer.geometry.num_observables,
    )
    return CascadeNet(cfg, tensorizer.geometry)


# --- Residual + masking: h^(l+1) = mask * (h^l + F_l(h^l) / sqrt(2L)) ---------


def test_paper_residual_scale_is_inverse_sqrt_two_depth():
    """Source: cascade.md residual equation `F_l(h^l) / sqrt(2L)`."""
    for depth in (1, 4, 8, 15):
        model = _surface_model(depth=depth)
        assert model.residual_scale == pytest.approx(1.0 / sqrt(2 * depth))


def test_standard_residual_scale_is_unity():
    model = _surface_model(depth=8)
    model.config.residual_scale = "unit"
    rebuilt = CascadeNet(model.config, model.geometry)
    assert rebuilt.residual_scale == 1.0


def test_invalid_lattice_sites_are_masked_to_zero():
    """Source: cascade.md "Invalid lattice sites are zeroed ... after every block"."""
    model = _surface_model()
    h, t, x, y = model.config.hidden_dim, *model.valid_mask.shape[2:]
    ones = torch.ones(1, h, t, x, y)
    masked = model._masked(ones)
    expected = model.valid_mask[0, 0]
    for channel in range(h):
        assert torch.equal(masked[0, channel], expected)


# --- Block structure: BN/SiLU + pointwise H->H/r + conv + pointwise H/r->H ----


def test_block_bottleneck_structure_matches_paper():
    """Source: cascade.md "pointwise H to H/4 ... convolution ... H/4 to H"."""
    hidden_dim, bottleneck = 32, 4
    model = _surface_model(hidden_dim=hidden_dim, bottleneck_factor=bottleneck)
    block = model.blocks[0]
    mid = max(1, hidden_dim // bottleneck)
    assert isinstance(block.act, nn.SiLU)
    assert isinstance(block.norm1, nn.BatchNorm3d)
    assert isinstance(block.reduce, SurfacePointwise)
    assert block.reduce.proj.out_channels == mid
    assert block.reduce.proj.in_channels == hidden_dim
    assert block.expand.proj.out_channels == hidden_dim
    assert block.expand.proj.in_channels == mid
    # 1x1x1 pointwise mixing, bias-free, as described.
    assert block.reduce.proj.kernel_size == (1, 1, 1)
    assert block.reduce.proj.bias is None


def test_surface_default_readout_is_logical_support_pool():
    """Source: cascade.md "logical-support pooling" default readout."""
    model = _surface_model()
    assert model.config.readout == "logical_support_pool"
    assert isinstance(model.readout, SurfaceLogicalReadout)


# --- Optimizer partition: Muon(matrix weights) / Lion(bias,norm,embed,readout) -


def test_muon_lion_partition_matches_paper_grouping():
    """Source: cascade.md "Muon for matrix-valued conv/projection weights; Lion
    for biases, normalization parameters, embeddings, and readout layers"."""
    model = _surface_model()
    muon_named, lion_named = split_muon_lion_named_parameters(model)
    muon = {n for n, _ in muon_named}
    lion = {n for n, _ in lion_named}

    # Convolution + pointwise projection weights -> Muon.
    assert any(n.startswith("blocks.0.conv") and n.endswith("weight") for n in muon)
    assert "blocks.0.reduce.proj.weight" in muon
    assert "blocks.0.expand.proj.weight" in muon

    # Norm params, embeddings, and readout layers -> Lion.
    assert "blocks.0.norm1.weight" in lion
    assert "input.event_embedding.weight" in lion
    assert any("readout" in n for n in lion)

    # Muon must never receive norm / readout / embedding parameters.
    assert all("norm" not in n for n in muon)
    assert all("readout" not in n for n in muon)
    assert all("embedding" not in n for n in muon)
    # Every trainable parameter is assigned exactly once.
    total = sum(1 for _ in model.named_parameters())
    assert len(muon) + len(lion) == total


# --- LR schedule: 1000-step linear warmup, 50000-step cosine to 10% -----------


def test_scheduler_warmup_then_cosine_to_final_fraction():
    """Source: cascade.md "1000-step linear warmup and 50000-step cosine decay to
    10% of peak LR"."""
    train = TrainConfig(warmup_steps=1000, cosine_steps=50000, final_lr_fraction=0.1)
    model = _surface_model(depth=1)
    sched = CascadeLRScheduler(build_optimizer(model, train), train)

    assert sched._factor(0) == pytest.approx(0.0)
    assert sched._factor(500) == pytest.approx(0.5)
    assert sched._factor(1000) == pytest.approx(1.0)  # end of warmup == peak
    # Cosine midpoint (progress=0.5): 0.1 + 0.9 * 0.5*(1+cos(pi/2)) = 0.55.
    mid = 1000 + 25000
    expected_mid = 0.1 + 0.9 * 0.5 * (1.0 + cos(pi * 0.5))
    assert sched._factor(mid) == pytest.approx(expected_mid)
    assert sched._factor(1000 + 50000) == pytest.approx(0.1)  # floor at 10%
    # Monotonic non-increasing across the cosine region.
    factors = [sched._factor(s) for s in range(1000, 51001, 2500)]
    assert all(a >= b - 1e-12 for a, b in zip(factors, factors[1:]))


# --- Curriculum: bootstrap_p -> linear anneal -> target_p ---------------------


def test_curriculum_p_bootstrap_anneal_target_stages():
    """Source: cascade.md "trains at bootstrap_p, linearly anneals to target_p,
    then trains at the target"."""
    train = TrainConfig(bootstrap_p=0.001, target_p=0.0055, bootstrap_steps=200, anneal_steps=400)
    assert curriculum_p(train, 0) == pytest.approx(0.001)
    assert curriculum_p(train, 199) == pytest.approx(0.001)
    # First anneal step: fraction = 1/400 of the way from bootstrap to target.
    first = 0.001 + (1.0 / 400.0) * (0.0055 - 0.001)
    assert curriculum_p(train, 200) == pytest.approx(first)
    # End of anneal window reaches the target and stays there.
    assert curriculum_p(train, 599) == pytest.approx(0.0055)
    assert curriculum_p(train, 600) == pytest.approx(0.0055)
    assert curriculum_p(train, 10_000) == pytest.approx(0.0055)


# --- Per-cycle logical error transform ----------------------------------------


def test_logical_error_per_cycle_identity_for_single_obs_single_round():
    """Source: cascade.md P_L formula; for k=1, R=1 it reduces to P_block."""
    for p_block in (0.0, 0.01, 0.1, 0.37, 0.5):
        assert logical_error_per_cycle(p_block, k=1, rounds=1) == pytest.approx(p_block)


def test_logical_error_per_cycle_zero_and_bounds_and_monotonic():
    assert logical_error_per_cycle(0.0, k=3, rounds=5) == pytest.approx(0.0)
    values = [logical_error_per_cycle(pb, k=2, rounds=4) for pb in (0.0, 0.05, 0.1, 0.2, 0.4)]
    assert all(0.0 <= v <= 0.5 for v in values)
    assert all(a <= b + 1e-12 for a, b in zip(values, values[1:]))


def test_logical_error_per_cycle_matches_closed_form_k2_r2():
    p_block = 0.19
    inside = 2.0 * (1.0 - p_block) ** 0.5 - 1.0
    expected = (1.0 - inside**0.5) / 2.0
    assert logical_error_per_cycle(p_block, k=2, rounds=2) == pytest.approx(expected)

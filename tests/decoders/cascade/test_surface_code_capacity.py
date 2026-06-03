import numpy as np
import pytest
import torch

from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.data import SurfaceCodeCapacityDataSource, build_data_source
from qldpc_bench.decoders.cascade.model import CascadeNet
from qldpc_bench.decoders.cascade.surface_code_capacity import (
    RotatedSurfaceCode,
    SurfaceCodeCapacityTask,
    surface_code_capacity_geometry,
)


@pytest.mark.parametrize("distance", [3, 5])
def test_rotated_surface_code_invariants(distance):
    code = RotatedSurfaceCode.build(distance)
    expected_checks = (distance * distance - 1) // 2
    assert code.hx.shape == (expected_checks, distance * distance)
    assert code.hz.shape == (expected_checks, distance * distance)
    # CSS commutation and logical (anti)commutation.
    assert int(((code.hx @ code.hz.T) % 2).sum()) == 0
    assert int(((code.hz @ code.canonical_lx.T) % 2).sum()) == 0
    assert int(((code.hx @ code.canonical_lz.T) % 2).sum()) == 0
    assert int(((code.canonical_lx @ code.canonical_lz.T) % 2)[0, 0]) == 1
    assert code.data_coords.shape == (distance * distance, 2)


def test_geometry_is_single_slice_and_consistent():
    code = RotatedSurfaceCode.build(3)
    geom = surface_code_capacity_geometry(code, basis="z")
    assert geom.valid_mask.shape[0] == 1  # T == 1
    assert geom.num_detectors == code.hx.shape[0]
    assert geom.num_observables == 1
    assert geom.data_scatter_weights.shape[0] == code.num_data
    assert geom.logical_data_supports.shape == (1, code.num_data)
    # Every detector site is marked valid.
    sites = geom.detector_sites
    assert geom.valid_mask[sites[:, 0], sites[:, 1], sites[:, 2]].all()


def test_task_sampling_label_and_syndrome_match_matrices():
    noise = NoiseConfig(model="data_depolarizing", p=0.08)
    task = SurfaceCodeCapacityTask(distance=3, memory_basis="z", noise=noise, seed=0)
    syndrome, labels, errors = task.sample(64)
    assert syndrome.shape == (64, task.check_matrix.shape[0])
    assert labels.shape == (64, 1)
    assert errors.shape == (64, task.num_data)
    expected_syndrome = (errors.astype(np.uint8) @ task.check_matrix.T) % 2
    expected_labels = (errors.astype(np.uint8) @ task.observables_matrix.T) % 2
    assert np.array_equal(syndrome.astype(np.uint8), expected_syndrome)
    assert np.array_equal(labels.astype(np.uint8), expected_labels)


def test_build_data_source_and_model_forward():
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=1,
            hidden_dim=8,
            depth=1,
            task_basis="z",
            data_mode="surface_code_capacity",
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.08),
    )
    source = build_data_source(cfg)
    assert isinstance(source, SurfaceCodeCapacityDataSource)
    assert cfg.model.input_channels == 2
    assert cfg.model.num_observables == 1

    batch = source.sample_tensor_batch(4)
    assert batch.inputs.ndim == 5  # [B, C, T=1, X, Y]
    assert batch.inputs.shape[2] == 1

    model = CascadeNet(cfg.model, source.geometry)
    out = model(torch.from_numpy(batch.inputs).float())
    assert out.shape == (4, 1)

    trace_out = model(torch.from_numpy(batch.inputs).float(), return_trace=True)
    assert "trace" in trace_out
    assert len(trace_out["trace"].node_energy) == cfg.model.depth + 1


def test_surface_code_capacity_mwpm_baseline_runs():
    pytest.importorskip("pymatching")
    from qldpc_bench.decoders.cascade.baselines import evaluate_decoders_on_config

    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=1,
            hidden_dim=8,
            depth=1,
            task_basis="z",
            data_mode="surface_code_capacity",
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.05),
    )
    rows = evaluate_decoders_on_config(cfg, [0.05], ["mwpm"], max_shots=200, batch_size=200, seed=0)
    assert rows
    row = rows[0]
    assert row["decoder"] == "mwpm"
    assert row["code"] == "surface_rotated_d3"
    # MWPM should be well below the trivial no-correction rate at p=0.05, d=3.
    assert row["p_block"] <= row["no_flip_p_block"]

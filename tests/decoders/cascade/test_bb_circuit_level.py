import numpy as np
import pytest

pytest.importorskip("stim")

from cascade.bb import BBCircuitLevelTask, BBCodeGeometry
from cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from cascade.data import build_data_source


def test_bb_circuit_level_task_samples_and_tensorizes_without_noise():
    task = BBCircuitLevelTask(
        BBCodeGeometry.from_spec("bb72", rounds=2),
        basis="x",
        p=0.0,
        noise=NoiseConfig(p=0.0),
        seed=3,
    )
    dets, obs = task.sample(8, p=0.0)
    assert dets.shape == (8, task.circuit.num_detectors)
    assert obs.shape == (8, task.geometry.num_observables)
    assert dets.sum() == 0
    assert obs.sum() == 0
    batch = task.sample_tensor_batch(5, p=0.0)
    assert batch.inputs.shape == (5, 2, 3, 2, 6, 6)
    assert batch.observables.shape == (5, 12)
    assert np.all(batch.inputs[:, 1] == task.geometry.valid_mask[None])
    assert len(task.tensorizer.detector_sites) == task.circuit.num_detectors
    assert task.geometry.num_detectors == task.circuit.num_detectors
    assert task.geometry.num_detectors == int(task.geometry.valid_mask.sum())
    assert task.geometry.detector_coords.shape == (task.circuit.num_detectors, 4)


def test_bb_circuit_level_data_source_sets_geometry_and_channels():
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="bb",
            distance=6,
            rounds=2,
            hidden_dim=8,
            depth=1,
            bb_spec="bb72",
            task_basis="x",
            data_mode="bb_circuit_level",
        ),
        noise=NoiseConfig(p=0.001),
    )
    source = build_data_source(cfg)
    batch = source.sample_tensor_batch(3, p=0.001)
    assert cfg.model.input_channels == 2
    assert cfg.model.num_observables == 12
    assert source.geometry.valid_mask.shape == (3, 2, 6, 6)
    assert batch.inputs.shape == (3, 2, 3, 2, 6, 6)


def test_bb_circuit_level_p_override_uses_advancing_cached_sampler():
    task = BBCircuitLevelTask(
        BBCodeGeometry.from_spec("bb72", rounds=2),
        basis="x",
        p=0.0055,
        noise=NoiseConfig(p=0.0055),
        seed=7,
    )

    first_dets, first_obs = task.sample(64, p=0.001)
    cached_sampler = task._sampler_cache[0.001]
    second_dets, second_obs = task.sample(64, p=0.001)

    assert task._sampler_cache[0.001] is cached_sampler
    assert not (
        np.array_equal(first_dets, second_dets)
        and np.array_equal(first_obs, second_obs)
    )

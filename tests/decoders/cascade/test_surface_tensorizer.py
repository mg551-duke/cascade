import numpy as np
import pytest

pytest.importorskip("stim")

from qldpc_bench.decoders.cascade.config import NoiseConfig
from qldpc_bench.decoders.cascade.surface import SurfaceStimTask


def test_surface_tensorizer_samples_and_masks_d3():
    task = SurfaceStimTask(distance=3, rounds=3, memory_basis="z", noise=NoiseConfig(p=0.001), seed=5)
    dets, obs = task.sample(16, p=0.001)
    tensorizer = task.make_tensorizer(0.001)
    x = tensorizer.tensorize(dets)
    assert dets.shape == (16, tensorizer.geometry.num_detectors)
    assert obs.shape[0] == 16
    assert x.shape[0] == 16
    assert x.shape[1] == 2
    assert x.shape[2:] == tensorizer.geometry.valid_mask.shape
    invalid = ~tensorizer.geometry.valid_mask
    assert np.all(x[:, 0, invalid] == 0)
    assert np.all(x[:, 1] == tensorizer.geometry.valid_mask[None])


def test_surface_data_depolarizing_noise_only_sets_round_data_noise():
    noise = NoiseConfig(model="data_depolarizing", p=0.13)

    assert noise.stim_kwargs() == {
        "after_clifford_depolarization": 0.0,
        "before_round_data_depolarization": 0.13,
        "before_measure_flip_probability": 0.0,
        "after_reset_flip_probability": 0.0,
    }

    task = SurfaceStimTask(distance=3, rounds=3, memory_basis="z", noise=noise, seed=5)
    circuit_text = str(task.circuit(0.13))

    assert "DEPOLARIZE1(0.13)" in circuit_text
    assert "DEPOLARIZE2" not in circuit_text
    assert "X_ERROR" not in circuit_text
    assert "Z_ERROR" not in circuit_text


def test_surface_logical_support_is_extracted_from_observable_include():
    for basis in ["x", "z"]:
        task = SurfaceStimTask(distance=5, rounds=5, memory_basis=basis, noise=NoiseConfig(p=0.0), seed=5)
        geometry = task.make_tensorizer(0.0).geometry
        assert len(geometry.observable_data_qubits) == geometry.num_observables == 1
        assert len(geometry.observable_data_qubits[0]) == 5
        assert len(geometry.final_data_qubits) == 25
        assert geometry.logical_support_mask.shape[0] == geometry.num_observables
        assert geometry.logical_support_mask.any()
        assert geometry.logical_data_supports.shape == (geometry.num_observables, len(geometry.final_data_qubits))
        assert geometry.logical_data_supports.sum(axis=1).tolist() == [5]
        assert geometry.data_scatter_weights.shape == (
            len(geometry.final_data_qubits),
            *geometry.valid_mask.shape,
        )
        assert np.allclose(geometry.data_scatter_weights.sum(axis=(1, 2, 3)), 1.0)
        assert len(geometry.detector_record_qubits) == geometry.num_detectors
        assert geometry.check_data_neighbors
        for data_index, data_qubit in enumerate(geometry.final_data_qubits):
            schedule_detectors = [
                detector_index
                for detector_index, record_qubits in enumerate(geometry.detector_record_qubits)
                if data_qubit in record_qubits
                or any(
                    data_qubit in geometry.check_data_neighbors.get(record_qubit, ())
                    for record_qubit in record_qubits
                )
            ]
            assert schedule_detectors
            expected_sites = {tuple(geometry.detector_sites[i]) for i in schedule_detectors}
            actual_sites = {
                tuple(site)
                for site in np.argwhere(geometry.data_scatter_weights[data_index] > 0)
            }
            assert actual_sites <= expected_sites
            assert len(actual_sites) > 1
            assert np.all(geometry.valid_mask[geometry.data_scatter_weights[data_index] > 0])
        coords = [geometry.data_qubit_coords[q] for q in geometry.observable_data_qubits[0]]
        xs = {x for x, _ in coords}
        ys = {y for _, y in coords}
        if basis == "x":
            assert len(xs) == 1
        else:
            assert len(ys) == 1

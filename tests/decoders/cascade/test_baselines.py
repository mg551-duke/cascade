"""Tests for the classical baseline decoders and the shared-shots harness.

These pin the paper-relevant "beats existing decoders" comparison plumbing:
MWPM (surface) and BP-OSD (BB/qLDPC) must decode from the same Stim DEM/circuit
as Cascade and beat the trivial no-flip decoder.
"""

import numpy as np
import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")
pytest.importorskip("ldpc")
pytest.importorskip("scipy")

import stim  # noqa: E402

from cascade.baselines import (  # noqa: E402
    BpOsdDecoder,
    MwpmDecoder,
    build_baseline_decoders,
    dem_to_matrices,
    evaluate_decoders_on_config,
)
from cascade.config import (  # noqa: E402
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from cascade.data import build_data_source  # noqa: E402


def _surface_config(p: float = 0.005) -> CascadeExperimentConfig:
    return CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface", distance=3, rounds=3, data_mode="surface_stim", task_basis="z"
        ),
        noise=NoiseConfig(model="circuit_depolarizing", p=p),
    )


def _bb_code_capacity_config(p: float = 0.03) -> CascadeExperimentConfig:
    return CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="bb", distance=6, rounds=1, bb_spec="bb72",
            data_mode="bb_code_capacity", task_basis="x",
        ),
        noise=NoiseConfig(model="data_depolarizing", p=p),
    )


def test_dem_to_matrices_shapes_and_priors():
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3,
        after_clifford_depolarization=0.01, before_round_data_depolarization=0.01,
        before_measure_flip_probability=0.01, after_reset_flip_probability=0.01,
    )
    dem = circuit.detector_error_model(decompose_errors=False)
    mats = dem_to_matrices(dem)
    assert mats.check_matrix.shape == (dem.num_detectors, mats.priors.shape[0])
    assert mats.observables_matrix.shape == (dem.num_observables, mats.priors.shape[0])
    assert mats.num_detectors == dem.num_detectors
    assert mats.num_observables == dem.num_observables
    assert np.all((mats.priors > 0.0) & (mats.priors < 1.0))
    # The check matrix is binary.
    assert set(np.unique(mats.check_matrix.toarray())).issubset({0, 1})


def test_mwpm_and_bposd_beat_no_flip_on_surface():
    config = _surface_config(p=0.005)
    rows = evaluate_decoders_on_config(config, [0.005], ["mwpm", "bposd"], max_shots=3000, batch_size=1500)
    by_decoder = {row["decoder"]: row for row in rows}
    assert set(by_decoder) == {"mwpm", "bposd"}
    for decoder, row in by_decoder.items():
        assert row["shots"] == 3000
        assert row["p_block"] < row["no_flip_p_block"], decoder
        # Both decoders should be well below the trivial decoder at p=0.5%.
        assert row["p_block"] < 0.5 * row["no_flip_p_block"], decoder
        assert 0.0 <= row["p_l_per_cycle"] <= row["p_block"]


def test_bposd_beats_no_flip_on_bb_code_capacity():
    config = _bb_code_capacity_config(p=0.03)
    rows = evaluate_decoders_on_config(config, [0.03], ["bposd"], max_shots=2000, batch_size=1000)
    (row,) = rows
    assert row["decoder"] == "bposd"
    assert row["num_observables"] == 12  # bb72 -> k=12
    assert row["p_block"] < row["no_flip_p_block"]
    assert row["p_block"] < 0.2  # BP-OSD is far below threshold at p=3%


def test_mwpm_rejected_for_bb_code_capacity():
    config = _bb_code_capacity_config()
    source = build_data_source(config)
    with pytest.raises(ValueError, match="MWPM is not applicable"):
        build_baseline_decoders(source, config, 0.03, ["mwpm"])


def test_extra_decoder_sees_identical_shots():
    """A no-flip extra decoder must reproduce the row's no_flip_* counts exactly,
    proving every decoder is scored on the same sampled shots."""

    class _NoFlip:
        name = "zeros"
        num_observables = 1

        def decode_batch(self, dets: np.ndarray) -> np.ndarray:
            return np.zeros((dets.shape[0], self.num_observables), dtype=bool)

    config = _surface_config(p=0.006)
    rows = evaluate_decoders_on_config(
        config, [0.006], ["mwpm"], max_shots=2000, batch_size=2000,
        extra_decoders={"zeros": _NoFlip()},
    )
    by_decoder = {row["decoder"]: row for row in rows}
    assert by_decoder["zeros"]["block_errors"] == by_decoder["mwpm"]["no_flip_block_errors"]
    assert by_decoder["zeros"]["p_block"] == by_decoder["mwpm"]["no_flip_p_block"]


def test_cli_writes_jsonl(tmp_path):
    import json

    from cascade.baselines import main
    from cascade.config import save_config

    config_path = tmp_path / "surface.yaml"
    save_config(_surface_config(0.005), config_path)
    output = tmp_path / "baseline_eval.jsonl"
    rows = main([
        "--config", str(config_path),
        "--decoder", "mwpm",
        "--p-values", "0.005",
        "--max-shots", "1000",
        "--batch-size", "1000",
        "--output", str(output),
    ])
    assert len(rows) == 1 and rows[0]["decoder"] == "mwpm"
    lines = output.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["code"] == "surface_rotated_d3"
    assert parsed["data_mode"] == "surface_stim"
    assert parsed["p"] == 0.005


def test_decoder_classes_construct_from_dem():
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=2,
        after_clifford_depolarization=0.008, before_round_data_depolarization=0.008,
        before_measure_flip_probability=0.008, after_reset_flip_probability=0.008,
    )
    sampler = circuit.compile_detector_sampler(seed=7)
    dets, obs = sampler.sample(500, separate_observables=True)

    mwpm = MwpmDecoder(circuit.detector_error_model(decompose_errors=True))
    bposd = BpOsdDecoder.from_dem(circuit.detector_error_model(decompose_errors=False))
    mwpm_pred = mwpm.decode_batch(dets.astype(np.uint8))
    bposd_pred = bposd.decode_batch(dets.astype(np.uint8))

    assert mwpm_pred.shape == (500, circuit.num_observables)
    assert bposd_pred.shape == (500, circuit.num_observables)
    mwpm_err = np.mean((mwpm_pred != obs).any(axis=1))
    bposd_err = np.mean((bposd_pred != obs).any(axis=1))
    no_flip_err = np.mean(obs.any(axis=1))
    assert mwpm_err < no_flip_err
    assert bposd_err < no_flip_err


def test_cascade_arm_decodes_same_shots_as_baseline(tmp_path):
    """End-to-end: tiny train -> checkpoint -> cascade decoder scored on the same
    shots as MWPM. We do not require the undertrained model to beat MWPM, only
    that the head-to-head harness produces a valid, comparable cascade row."""
    pytest.importorskip("torch")

    from cascade.baselines import build_cascade_decoder, evaluate_decoders_on_config
    from cascade.train import train

    config = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface", distance=3, rounds=3, hidden_dim=8, depth=1,
            data_mode="surface_stim", task_basis="z",
        ),
        noise=NoiseConfig(model="circuit_depolarizing", p=0.01),
    )
    config.train.total_steps = 5
    config.train.batch_size = 16
    config.train.bootstrap_steps = 1
    config.train.anneal_steps = 1
    config.train.target_p = 0.01
    config.train.bootstrap_p = 0.01
    config.train.output_dir = str(tmp_path / "run")
    config.train.checkpoint_every = 1000
    config.train.device = "cpu"
    config.train.use_adamw_fallback = True

    checkpoint = train(config)
    ckpt_config, cascade_decoder = build_cascade_decoder(checkpoint, "cpu", use_ema=True)

    rows = evaluate_decoders_on_config(
        ckpt_config, [0.01], ["mwpm"], max_shots=400, batch_size=400,
        extra_decoders={"cascade": cascade_decoder},
    )
    by_decoder = {row["decoder"]: row for row in rows}
    assert set(by_decoder) == {"mwpm", "cascade"}
    cascade_row = by_decoder["cascade"]
    assert cascade_row["shots"] == 400
    assert cascade_row["num_observables"] == 1
    assert 0.0 <= cascade_row["p_block"] <= 1.0
    assert "p_l_per_cycle" in cascade_row
    # Identical shots -> identical no-flip baseline counts across decoders.
    assert cascade_row["no_flip_block_errors"] == by_decoder["mwpm"]["no_flip_block_errors"]

import pytest
import torch

from qldpc_bench.decoders.cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.data import build_data_source
from qldpc_bench.decoders.cascade.eval import evaluate_checkpoint
from qldpc_bench.decoders.cascade.train import train


def test_checkpoint_records_git_geometry_and_code_capacity_provenance(tmp_path):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="bb",
            distance=6,
            rounds=1,
            hidden_dim=8,
            depth=1,
            bb_spec="bb72",
            task_basis="x",
            data_mode="bb_code_capacity",
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.01),
    )
    cfg.train.total_steps = 1
    cfg.train.batch_size = 4
    cfg.train.output_dir = str(tmp_path)
    cfg.train.checkpoint_every = 1000
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True

    checkpoint = train(cfg)
    state = torch.load(checkpoint, map_location="cpu")
    provenance = state["provenance"]

    assert provenance["geometry_strong_id"] == state["geometry_strong_id"]
    assert provenance["git"]["dirty"] in {True, False}
    assert provenance["runtime"]["device"] == "cpu"
    assert provenance["runtime"]["python"]
    assert provenance["runtime"]["torch"]
    assert provenance["paper"]["run_scale"] == "unknown"
    assert provenance["data_source"]["kind"] == "bb_code_capacity"
    assert provenance["data_source"]["bb_spec"] == "bb72"
    assert provenance["data_source"]["noise_model"] == "data_depolarizing"
    assert len(provenance["data_source"]["hx_sha256"]) == 64
    assert len(provenance["data_source"]["hz_sha256"]) == 64

    rows = evaluate_checkpoint(
        checkpoint,
        p_values=[0.01],
        max_shots=4,
        max_errors=4,
        batch_size=4,
        confidence_mode="product",
        output_path=tmp_path / "eval.jsonl",
        device_name="cpu",
        use_ema=False,
    )
    assert rows[0]["confidence_mode"] == "product"
    assert rows[0]["experiment"] == cfg.name
    assert rows[0]["code"] == "bb72"
    assert rows[0]["code_family"] == "bb"
    assert rows[0]["data_mode"] == "bb_code_capacity"
    assert rows[0]["data_source_kind"] == "bb_code_capacity"
    assert rows[0]["noise_model"] == "data_depolarizing"
    assert rows[0]["data_source"]["hx_sha256"] == provenance["data_source"]["hx_sha256"]


def test_surface_data_source_provenance_records_stim_circuit_hash():
    pytest.importorskip("stim")
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=3,
            hidden_dim=8,
            depth=1,
            task_basis="z",
            data_mode="surface_stim",
        ),
        noise=NoiseConfig(p=0.001),
    )
    source = build_data_source(cfg)
    provenance = source.provenance(0.001)

    assert provenance["kind"] == "surface_stim"
    assert provenance["noise_model"] == "circuit_depolarizing"
    assert provenance["stim_noise_kwargs"]["after_clifford_depolarization"] == 0.001
    assert provenance["stim_noise_kwargs"]["before_round_data_depolarization"] == 0.001
    assert len(provenance["stim_circuit_sha256"]) == 64
    assert provenance["stim_num_detectors"] == source.geometry.num_detectors
    assert provenance["stim_num_observables"] == source.geometry.num_observables

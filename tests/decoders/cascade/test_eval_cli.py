import json

import pytest
import torch

from qldpc_bench.decoders.cascade.config import CascadeExperimentConfig, CascadeModelConfig, NoiseConfig
from qldpc_bench.decoders.cascade.data import build_data_source
from qldpc_bench.decoders.cascade.eval import (
    EVAL_CSV_FIELDNAMES,
    _csv_row,
    _evaluation_metadata,
    load_model_from_checkpoint,
    parse_args,
)
from qldpc_bench.decoders.cascade.model import CascadeNet


def test_eval_cli_accepts_confidence_mode_override():
    args = parse_args(["--checkpoint", "model.pt", "--confidence-mode", "product"])
    assert args.confidence_mode == "product"


def test_eval_metadata_is_self_describing_for_surface_results():
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=3,
            hidden_dim=4,
            depth=1,
            task_basis="z",
            data_mode="surface_stim",
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.13),
    )
    source = build_data_source(cfg)
    row = _evaluation_metadata(cfg, source, {"step": 12, "ema": {}}, p=0.13, use_ema=True)

    assert row["experiment"] == cfg.name
    assert row["code"] == "surface_rotated_d3"
    assert row["code_family"] == "surface"
    assert row["data_mode"] == "surface_stim"
    assert row["hidden_dim"] == 4
    assert row["depth"] == 1
    assert row["parameterization"] == "standard"
    assert row["input_embedding"] == "binary_embedding"
    assert row["optimizer"] == "muon_lion"
    assert row["use_adamw_fallback"] is False
    assert row["checkpoint_step"] == 12
    assert row["eval_use_ema"] is True
    assert row["ema_decay"] == cfg.train.ema_decay
    assert row["ema_weight_mass"] == 1.0 - cfg.train.ema_decay**12
    assert row["data_source_kind"] == "surface_stim"
    assert row["noise_model"] == "data_depolarizing"
    assert row["data_source"]["stim_noise_kwargs"]["before_round_data_depolarization"] == 0.13


def test_eval_csv_row_preserves_raw_counts_and_nested_diagnostics():
    row = {
        "experiment": "demo",
        "shots": 4,
        "block_errors": 1,
        "p_block_interval": (0.04, 0.70),
        "p_l_per_cycle_interval": (0.01, 0.30),
        "no_flip_block_errors": 2,
        "no_flip_p_block_interval": (0.15, 0.85),
        "no_flip_p_l_per_cycle_interval": (0.08, 0.50),
        "per_observable_errors": [1, 0],
        "per_observable_error_rate": [0.25, 0.0],
        "per_observable_error_interval": [(0.04, 0.70), (0.0, 0.49)],
        "per_observable_predicted_positive": [3, 1],
        "per_observable_actual_positive": [2, 1],
        "confidence_mode": "minimum",
        "confidence": [{"discard_fraction": 0.25, "accepted": 3, "discarded": 1}],
        "reliability_bins": [{"bin_start": 0.0, "bin_end": 1.0, "count": 8}],
        "hardware": "test-platform",
        "dtype": "fp32_eval",
        "hidden_dim": 8,
        "depth": 2,
        "parameterization": "mup",
        "input_embedding": "binary_embedding",
        "bb_convolution": "factorized",
        "bb_conv_backend": "torch",
        "bb_readout_scatter": "learned",
        "optimizer": "muon_lion",
        "use_adamw_fallback": False,
        "ema_decay": 0.9998,
        "ema_weight_mass": 0.25,
        "data_source": {"kind": "surface_stim", "p": 0.007},
    }

    csv_row = _csv_row(row)

    for field in [
        "p_block_interval",
        "p_l_per_cycle_interval",
        "no_flip_block_errors",
        "no_flip_p_block_interval",
        "no_flip_p_l_per_cycle_interval",
        "per_observable_errors",
        "per_observable_error_rate",
        "per_observable_error_interval",
        "per_observable_predicted_positive",
        "per_observable_actual_positive",
        "confidence",
        "reliability_bins",
        "hardware",
        "dtype",
        "hidden_dim",
        "depth",
        "parameterization",
        "input_embedding",
        "bb_convolution",
        "bb_conv_backend",
        "bb_readout_scatter",
        "optimizer",
        "use_adamw_fallback",
        "ema_decay",
        "ema_weight_mass",
        "data_source",
    ]:
        assert field in EVAL_CSV_FIELDNAMES
    assert csv_row["optimizer"] == "muon_lion"
    assert csv_row["use_adamw_fallback"] is False
    assert csv_row["ema_decay"] == 0.9998
    assert csv_row["ema_weight_mass"] == 0.25
    assert json.loads(csv_row["p_block_interval"]) == [0.04, 0.7]
    assert json.loads(csv_row["p_l_per_cycle_interval"]) == [0.01, 0.3]
    assert json.loads(csv_row["per_observable_errors"]) == [1, 0]
    assert json.loads(csv_row["per_observable_error_rate"]) == [0.25, 0.0]
    assert json.loads(csv_row["per_observable_error_interval"]) == [[0.04, 0.7], [0.0, 0.49]]
    assert json.loads(csv_row["confidence"])[0]["discarded"] == 1
    assert json.loads(csv_row["reliability_bins"])[0]["count"] == 8
    assert json.loads(csv_row["data_source"])["kind"] == "surface_stim"


def test_load_model_infers_legacy_linear_projection_input_checkpoint(tmp_path):
    pytest.importorskip("stim")
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=3,
            hidden_dim=4,
            depth=1,
            input_embedding="linear_projection",
            task_basis="z",
            data_mode="surface_stim",
        ),
        noise=NoiseConfig(p=0.001),
    )
    source = build_data_source(cfg)
    model = CascadeNet(cfg.model, source.geometry)
    legacy_config = cfg.to_dict()
    legacy_config["model"].pop("input_embedding")
    checkpoint = tmp_path / "legacy_linear_projection.pt"
    torch.save({"config": legacy_config, "model": model.state_dict(), "step": 0}, checkpoint)

    loaded_cfg, _, loaded_model, _ = load_model_from_checkpoint(checkpoint, torch.device("cpu"), use_ema=False)

    assert loaded_cfg.model.input_embedding == "linear_projection"
    assert "input.proj.weight" in loaded_model.state_dict()

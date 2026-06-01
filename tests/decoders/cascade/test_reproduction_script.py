import importlib.util
from pathlib import Path

from qldpc_bench.decoders.cascade.config import load_config
from qldpc_bench.decoders.cascade.train import parse_args as parse_train_args


def _load_runner_module():
    path = Path(__file__).parents[3] / "scripts" / "run_cascade_experiments.py"
    spec = importlib.util.spec_from_file_location("run_cascade_experiments", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_paper_target_smoke_experiments_cover_comparator_targets():
    module = _load_runner_module()
    names = {exp["name"] for exp in module.PAPER_TARGET_SMOKE_EXPERIMENTS}
    p_values = {exp["name"]: exp["p_values"] for exp in module.PAPER_TARGET_SMOKE_EXPERIMENTS}

    assert "bb144_gross_code_capacity" in names
    assert "bb288_double_gross_code_capacity" in names
    assert p_values["bb144_gross_code_capacity"] == "0.001"
    assert p_values["bb288_double_gross_code_capacity"] == "0.002"


def test_runner_train_args_parse_for_all_experiment_definitions():
    module = _load_runner_module()
    experiments = [
        *module.SMOKE_EXPERIMENTS,
        *module.SURFACE_MEMORY_X_SMOKE_EXPERIMENTS,
        *module.SURFACE_LAMBDA_SMOKE_EXPERIMENTS,
        *module.SURFACE_LEARNED_SCALING_SMOKE_EXPERIMENTS,
        *module.PAPER_TARGET_SMOKE_EXPERIMENTS,
        *module.PAPER_TARGET_CIRCUIT_SMOKE_EXPERIMENTS,
        *module.BB72_FULL_ROUND_SMOKE_EXPERIMENTS,
        *module.BB72_MUON_LION_SMOKE_EXPERIMENTS,
    ]

    for exp in experiments:
        args = parse_train_args(
            [
                "--config",
                exp["config"],
                "--total-steps",
                str(exp["steps"]),
                "--batch-size",
                str(exp["batch_size"]),
                "--output-dir",
                "runs/test",
                "--device",
                "cpu",
                *exp["extra_train_args"],
            ]
        )
        assert args.config == exp["config"]


def test_runner_experiment_filter_selects_named_experiments():
    module = _load_runner_module()
    experiments = [*module.SMOKE_EXPERIMENTS, *module.BB72_MUON_LION_SMOKE_EXPERIMENTS]

    selected = module.filter_experiments(experiments, ["bb72_circuit_level_full_round_muon_lion"])

    assert [exp["name"] for exp in selected] == ["bb72_circuit_level_full_round_muon_lion"]


def test_surface_memory_x_smoke_experiment_uses_memory_x_config():
    module = _load_runner_module()
    exp = module.SURFACE_MEMORY_X_SMOKE_EXPERIMENTS[0]
    cfg = load_config(exp["config"])

    assert exp["name"] == "surface_d3_memory_x"
    assert cfg.model.code_family == "surface"
    assert cfg.model.task_basis == "x"
    assert cfg.model.data_mode == "surface_stim"
    assert exp["p_values"] == "0.002,0.007"


def test_surface_lambda_smoke_experiments_cover_paper_distances_without_compile():
    module = _load_runner_module()
    by_name = {exp["name"]: exp for exp in module.SURFACE_LAMBDA_SMOKE_EXPERIMENTS}

    assert set(by_name) == {
        "surface_d7_lambda",
        "surface_d11_lambda",
        "surface_d15_lambda",
        "surface_d19_lambda",
    }
    for distance in (7, 11, 15, 19):
        exp = by_name[f"surface_d{distance}_lambda"]
        cfg = load_config(exp["config"])
        assert cfg.model.code_family == "surface"
        assert cfg.model.distance == distance
        assert cfg.model.rounds == distance
        assert cfg.model.data_mode == "surface_stim"
        assert cfg.model.torch_compile is True
        assert exp["p_values"] == "0.002"
        assert exp["steps"] == 1
        assert "--no-torch-compile" in exp["extra_train_args"]


def test_surface_learned_scaling_smoke_experiments_cover_small_distances():
    module = _load_runner_module()
    by_name = {exp["name"]: exp for exp in module.SURFACE_LEARNED_SCALING_SMOKE_EXPERIMENTS}

    assert set(by_name) == {"surface_d3_learned_scaling", "surface_d5_learned_scaling"}
    for distance in (3, 5):
        exp = by_name[f"surface_d{distance}_learned_scaling"]
        cfg = load_config(exp["config"])
        assert cfg.model.code_family == "surface"
        assert cfg.model.distance == distance
        assert cfg.model.data_mode == "surface_stim"
        assert exp["p_values"] == "0.002"
        assert exp["steps"] == 600
        assert "--adamw-fallback" not in exp["extra_train_args"]


def test_paper_target_circuit_smoke_uses_full_round_configs():
    module = _load_runner_module()
    by_name = {exp["name"]: exp for exp in module.PAPER_TARGET_CIRCUIT_SMOKE_EXPERIMENTS}

    assert by_name["bb144_gross_circuit_level"]["config"].endswith("bb144_gross_circuit_level.yaml")
    assert by_name["bb144_gross_circuit_level"]["p_values"] == "0.001"
    assert by_name["bb288_double_gross_circuit_level"]["config"].endswith(
        "bb288_double_gross_circuit_level.yaml"
    )
    assert by_name["bb288_double_gross_circuit_level"]["p_values"] == "0.002"


def test_gross_circuit_level_configs_use_full_distance_rounds():
    bb144 = load_config("configs/cascade/bb144_gross_circuit_level.yaml")
    bb288 = load_config("configs/cascade/bb288_double_gross_circuit_level.yaml")

    assert bb144.model.bb_spec == "bb144_gross"
    assert bb144.model.data_mode == "bb_circuit_level"
    assert bb144.model.rounds == 12
    assert bb288.model.bb_spec == "bb288_double_gross"
    assert bb288.model.data_mode == "bb_circuit_level"
    assert bb288.model.rounds == 18


def test_bb72_full_round_smoke_uses_distance_rounds():
    module = _load_runner_module()
    exp = module.BB72_FULL_ROUND_SMOKE_EXPERIMENTS[0]
    cfg = load_config(exp["config"])

    assert exp["name"] == "bb72_circuit_level_full_round"
    assert cfg.model.bb_spec == "bb72"
    assert cfg.model.data_mode == "bb_circuit_level"
    assert cfg.model.rounds == cfg.model.distance == 6
    assert cfg.paper.run_scale == "smoke"
    assert exp["p_values"] == "0.0001,0.001,0.0055"
    assert exp["extra_train_args"] == [
        "--bootstrap-p",
        "0.0001",
        "--target-p",
        "0.001",
        "--bootstrap-steps",
        "4",
        "--anneal-steps",
        "4",
        "--warmup-steps",
        "20",
        "--cosine-steps",
        "240",
        "--adamw-fallback",
    ]


def test_bb72_muon_lion_smoke_uses_paper_optimizer_split():
    module = _load_runner_module()
    exp = module.BB72_MUON_LION_SMOKE_EXPERIMENTS[0]
    cfg = load_config(exp["config"])

    assert exp["name"] == "bb72_circuit_level_full_round_muon_lion"
    assert cfg.model.bb_spec == "bb72"
    assert cfg.model.data_mode == "bb_circuit_level"
    assert cfg.model.rounds == cfg.model.distance == 6
    assert exp["steps"] == 1200
    assert exp["eval_batch_size"] == 512
    assert "--adamw-fallback" not in exp["extra_train_args"]
    assert "--bb-readout-scatter" in exp["extra_train_args"]


def test_train_summary_extracts_loss_and_final_batch_diagnostics(tmp_path):
    module = _load_runner_module()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "train_log.jsonl").write_text(
        (
            '{"step": 1, "p": 0.001, "loss": 0.7, "block_error": 0.5, '
            '"per_observable_bce": [0.7], "per_observable_error_rate": [0.5], '
            '"per_observable_error_count": [4], "predicted_positive": 2, '
            '"actual_positive": 4, "lr": [0.001], "grad_norm": 0.8, "shots_s": 10.0}\n'
            '{"step": 20, "p": 0.0055, "loss": 0.4, "block_error": 0.25, '
            '"per_observable_bce": [0.4], "per_observable_error_rate": [0.25], '
            '"per_observable_error_count": [2], "predicted_positive": 6, '
            '"actual_positive": 8, "lr": [0.0001], "grad_norm": 0.2, "shots_s": 32.0}\n'
            '{"event": "training_complete", "seconds": 12.5, '
            '"checkpoint": "runs/demo/checkpoint_last.pt"}\n'
        ),
        encoding="utf-8",
    )

    info = module.train_summary(run_dir)

    assert info["train_log_path"] == str(run_dir / "train_log.jsonl")
    assert info["train_log_exists"] is True
    assert info["train_log_records"] == 3
    assert info["train_logged_steps"] == 2
    assert info["train_completed"] is True
    assert info["train_initial_step"] == 1
    assert info["train_final_step"] == 20
    assert info["train_initial_p"] == 0.001
    assert info["train_final_p"] == 0.0055
    assert info["train_initial_loss"] == 0.7
    assert info["train_final_loss"] == 0.4
    assert round(info["train_loss_delta"], 6) == -0.3
    assert round(info["train_loss_decrease"], 6) == 0.3
    assert info["train_final_block_error"] == 0.25
    assert info["train_final_per_observable_error_rate"] == [0.25]
    assert info["train_final_per_observable_error_count"] == [2]
    assert info["train_final_predicted_positive"] == 6
    assert info["train_final_actual_positive"] == 8
    assert info["train_final_lr"] == [0.0001]
    assert info["train_final_grad_norm"] == 0.2
    assert info["train_final_shots_s"] == 32.0
    assert info["train_seconds"] == 12.5
    assert info["train_checkpoint"] == "runs/demo/checkpoint_last.pt"


def test_train_summary_handles_missing_log(tmp_path):
    module = _load_runner_module()
    info = module.train_summary(tmp_path)

    assert info["train_log_path"] == str(tmp_path / "train_log.jsonl")
    assert info["train_log_exists"] is False
    assert info["train_log_records"] == 0
    assert info["train_logged_steps"] == 0


def test_summary_rows_keep_decoder_diagnostics(tmp_path):
    module = _load_runner_module()
    eval_path = tmp_path / "eval_raw.jsonl"
    eval_path.write_text(
        (
            '{"p": 0.001, "shots": 10, "block_errors": 3, "p_block": 0.3, '
            '"p_l_per_cycle": 0.01, "no_flip_block_errors": 4, '
            '"no_flip_p_block": 0.4, "no_flip_p_l_per_cycle": 0.02, '
            '"p_l_per_cycle_interval": [0.005, 0.02], '
            '"per_observable_errors": [1, 2], '
            '"per_observable_error_rate": [0.1, 0.2], '
            '"per_observable_error_interval": [[0.01, 0.4], [0.02, 0.5]], '
            '"predicted_positive": 7, "actual_positive": 8, '
            '"per_observable_predicted_positive": [3, 4], '
            '"per_observable_actual_positive": [4, 4], '
            '"code": "surface_rotated_d3", "code_family": "surface", '
            '"data_mode": "surface_stim", "task_basis": "x", '
            '"hidden_dim": 8, "depth": 2, "parameterization": "mup", '
            '"input_embedding": "binary_embedding", "bb_convolution": null, '
            '"bb_conv_backend": null, "bb_readout_scatter": null, '
            '"optimizer": "muon_lion", "use_adamw_fallback": false, '
            '"distance": 3, "rounds": 3, "tensor_rounds": 3, '
            '"num_observables": 2, "checkpoint_step": 12, "eval_use_ema": false, '
            '"ema_decay": 0.9998, "ema_weight_mass": 0.33, '
            '"geometry_strong_id": "surface-demo", '
            '"noise_model": "circuit_depolarizing", "data_source_kind": "surface_stim", '
            '"stim_circuit_sha256": "abc123", "confidence_mode": "minimum", '
            '"confidence": [{"discard_fraction": 0.0, "accepted": 10}], '
            '"reliability_bins": [{"bin_start": 0.0, "count": 20}], '
            '"seconds": 1.5, "model_latency_s": 0.01, "batch_size": 5, '
            '"hardware": "test-hw", "device": "cpu", "dtype": "fp32_eval", '
            '"checkpoint": "demo.pt", '
            '"data_source": {"kind": "surface_stim", "stim_num_detectors": 24}}\n'
        ),
        encoding="utf-8",
    )
    train_info = {
        "train_log_exists": True,
        "train_initial_loss": 0.7,
        "train_final_loss": 0.4,
        "train_loss_delta": -0.3,
        "train_final_predicted_positive": 6,
        "train_final_actual_positive": 8,
    }
    row = module.summary_row("demo", module.read_jsonl(eval_path)[0], train_info)

    assert row["experiment"] == "demo"
    assert row["code"] == "surface_rotated_d3"
    assert row["task_basis"] == "x"
    assert row["hidden_dim"] == 8
    assert row["depth"] == 2
    assert row["parameterization"] == "mup"
    assert row["input_embedding"] == "binary_embedding"
    assert row["optimizer"] == "muon_lion"
    assert row["use_adamw_fallback"] is False
    assert row["distance"] == 3
    assert row["rounds"] == 3
    assert row["checkpoint_step"] == 12
    assert row["ema_decay"] == 0.9998
    assert row["ema_weight_mass"] == 0.33
    assert row["geometry_strong_id"] == "surface-demo"
    assert row["noise_model"] == "circuit_depolarizing"
    assert row["stim_circuit_sha256"] == "abc123"
    assert row["no_flip_p_block"] == 0.4
    assert row["p_l_per_cycle_interval"] == [0.005, 0.02]
    assert row["per_observable_errors"] == [1, 2]
    assert row["per_observable_error_rate"] == [0.1, 0.2]
    assert row["per_observable_error_interval"] == [[0.01, 0.4], [0.02, 0.5]]
    assert row["predicted_positive"] == 7
    assert row["actual_positive"] == 8
    assert row["per_observable_predicted_positive"] == [3, 4]
    assert row["per_observable_actual_positive"] == [4, 4]
    assert row["confidence_mode"] == "minimum"
    assert row["confidence"][0]["accepted"] == 10
    assert row["reliability_bins"][0]["count"] == 20
    assert row["seconds"] == 1.5
    assert row["model_latency_s"] == 0.01
    assert row["batch_size"] == 5
    assert row["hardware"] == "test-hw"
    assert row["device"] == "cpu"
    assert row["dtype"] == "fp32_eval"
    assert row["checkpoint"] == "demo.pt"
    assert row["data_source"]["stim_num_detectors"] == 24
    assert row["train_log_exists"] is True
    assert row["train_initial_loss"] == 0.7
    assert row["train_final_loss"] == 0.4
    assert row["train_loss_delta"] == -0.3
    assert row["train_final_predicted_positive"] == 6
    assert row["train_final_actual_positive"] == 8

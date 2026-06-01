import json

import torch

from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
    scaled_curriculum_steps,
)
from qldpc_bench.decoders.cascade.eval import load_model_from_checkpoint
from qldpc_bench.decoders.cascade.train import (
    checkpoint_model_state_dict,
    main as train_main,
    parse_args,
    train,
    training_batch_metrics,
)


def _resume_config(output_dir, total_steps):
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
    cfg.train.total_steps = total_steps
    cfg.train.batch_size = 4
    cfg.train.bootstrap_steps = 1
    cfg.train.anneal_steps = 1
    cfg.train.output_dir = str(output_dir)
    cfg.train.checkpoint_every = 1000
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    return cfg


class _FakeCompiledModule(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def test_checkpoint_model_state_dict_unwraps_compiled_modules():
    module = torch.nn.Linear(2, 1)
    compiled = _FakeCompiledModule(module)

    assert any(key.startswith("_orig_mod.") for key in compiled.state_dict())
    assert sorted(checkpoint_model_state_dict(compiled)) == ["bias", "weight"]


def test_training_batch_metrics_include_per_observable_errors():
    logits = torch.tensor([[2.0, -2.0], [2.0, 2.0]])
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    metrics = training_batch_metrics(logits, labels)

    assert metrics["block_error"] == 0.5
    assert metrics["per_observable_error_count"] == [1, 0]
    assert metrics["per_observable_error_rate"] == [0.5, 0.0]
    assert metrics["predicted_positive"] == 3
    assert metrics["actual_positive"] == 2
    assert len(metrics["per_observable_bce"]) == 2


def test_train_resume_continues_step_optimizer_scheduler_and_ema(tmp_path):
    first = _resume_config(tmp_path / "first", total_steps=2)
    first_checkpoint = train(first)
    first_state = torch.load(first_checkpoint, map_location="cpu")

    resumed = _resume_config(tmp_path / "resumed", total_steps=4)
    resumed_checkpoint = train(resumed, resume_checkpoint=first_checkpoint)
    resumed_state = torch.load(resumed_checkpoint, map_location="cpu")

    assert first_state["step"] == 2
    assert resumed_state["step"] == 4
    assert resumed_state["scheduler"]["step_num"] == 4
    assert resumed_state["ema"]["decay"] == first_state["ema"]["decay"]
    assert resumed_state["geometry_strong_id"] == first_state["geometry_strong_id"]


def test_training_writes_jsonl_log_artifact(tmp_path):
    cfg = _resume_config(tmp_path / "logged", total_steps=2)
    cfg.train.log_every = 1

    checkpoint = train(cfg)
    log_path = checkpoint.parent / "train_log.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

    assert log_path.exists()
    assert [row["step"] for row in rows if "step" in row] == [1, 2]
    assert all("per_observable_bce" in row for row in rows if "step" in row)
    assert rows[-1]["event"] == "training_complete"
    assert rows[-1]["checkpoint"] == str(checkpoint)


def test_scaled_curriculum_steps_preserves_paper_stage_ratios_for_short_runs():
    assert scaled_curriculum_steps(400, 1200, 80000, 200) == (1, 3)
    assert scaled_curriculum_steps(400, 1200, 80000, 1) == (1, 0)
    assert scaled_curriculum_steps(0, 1200, 80000, 200) == (0, 3)


def test_train_torch_compile_saves_unwrapped_checkpoint(tmp_path, monkeypatch):
    def fake_compile(module):
        return _FakeCompiledModule(module)

    monkeypatch.setattr(torch, "compile", fake_compile, raising=False)
    cfg = _resume_config(tmp_path / "compiled", total_steps=1)
    cfg.model.torch_compile = True

    checkpoint = train(cfg)
    state = torch.load(checkpoint, map_location="cpu")

    assert not any(key.startswith("_orig_mod.") for key in state["model"])
    assert not any(key.startswith("_orig_mod.") for key in state["ema"]["shadow"])
    load_model_from_checkpoint(checkpoint, torch.device("cpu"), use_ema=True)

    legacy_state = dict(state)
    legacy_state["model"] = {f"_orig_mod.{key}": value for key, value in state["model"].items()}
    legacy_state["ema"] = dict(state["ema"])
    legacy_state["ema"]["shadow"] = {
        f"_orig_mod.{key}": value for key, value in state["ema"]["shadow"].items()
    }
    legacy_checkpoint = tmp_path / "legacy_compiled_checkpoint.pt"
    torch.save(legacy_state, legacy_checkpoint)

    load_model_from_checkpoint(legacy_checkpoint, torch.device("cpu"), use_ema=True)
    resumed = _resume_config(tmp_path / "legacy_resumed", total_steps=2)
    train(resumed, resume_checkpoint=legacy_checkpoint)


def test_train_cli_accepts_resume_checkpoint():
    args = parse_args(
        [
            "--config",
            "configs/cascade/bb72.yaml",
            "--resume-checkpoint",
            "ckpt.pt",
            "--warmup-steps",
            "20",
            "--cosine-steps",
            "240",
            "--final-lr-fraction",
            "0.2",
            "--task-basis",
            "x",
            "--bb-readout-scatter",
            "learned",
            "--num-data-workers",
            "2",
            "--log-every",
            "5",
            "--no-torch-compile",
        ]
    )
    assert args.resume_checkpoint == "ckpt.pt"
    assert args.warmup_steps == 20
    assert args.cosine_steps == 240
    assert args.final_lr_fraction == 0.2
    assert args.task_basis == "x"
    assert args.bb_readout_scatter == "learned"
    assert args.num_data_workers == 2
    assert args.log_every == 5
    assert args.torch_compile is False


def test_train_cli_scales_curriculum_when_total_steps_is_overridden(tmp_path):
    out = tmp_path / "short_surface"

    checkpoint = train_main(
        [
            "--config",
            "configs/cascade/surface_rotated_d3.yaml",
            "--total-steps",
            "1",
            "--batch-size",
            "1",
            "--log-every",
            "1",
            "--output-dir",
            str(out),
            "--device",
            "cpu",
        ]
    )
    resolved = json.loads((out / "config.resolved.json").read_text(encoding="utf-8"))

    assert checkpoint == out / "checkpoint_last.pt"
    assert resolved["train"]["total_steps"] == 1
    assert resolved["train"]["bootstrap_steps"] == 1
    assert resolved["train"]["anneal_steps"] == 0


def test_train_cli_explicit_curriculum_overrides_are_not_scaled():
    args = parse_args(
        [
            "--config",
            "configs/cascade/surface_rotated_d3.yaml",
            "--total-steps",
            "200",
            "--bootstrap-steps",
            "4",
            "--anneal-steps",
            "4",
        ]
    )

    assert args.bootstrap_steps == 4
    assert args.anneal_steps == 4

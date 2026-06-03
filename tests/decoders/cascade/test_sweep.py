from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from cascade.sweep import (
    JobResult,
    SweepJob,
    build_job_steps,
    jobs_from_configs,
    parse_gpu_list,
    resolve_configs,
    run_sweep,
    subprocess_runner,
    summarize_results,
)


def _steps_dict(job: SweepJob, gpu: int, out_dir: Path, device: str = "cuda"):
    env, steps = build_job_steps(job, gpu, out_dir, python="py", repo_root=Path("/repo"), device=device)
    return env, {name: argv for name, argv in steps}


def test_build_job_steps_train_eval_cuda():
    job = SweepJob(name="s", config="configs/c.yaml", train_args=["--total-steps", "100"])
    env, steps = _steps_dict(job, gpu=3, out_dir=Path("/repo/runs/s"))

    assert env == {"CUDA_VISIBLE_DEVICES": "3"}
    assert list(steps) == ["train", "eval"]
    train = steps["train"]
    assert train[0] == "py"
    assert train[1].endswith("scripts/train_cascade.py")
    assert "--config" in train and "configs/c.yaml" in train
    assert train[train.index("--output-dir") + 1] == str(Path("/repo/runs/s"))
    assert train[train.index("--device") + 1] == "cuda"
    assert train[-2:] == ["--total-steps", "100"]
    eval_cmd = steps["eval"]
    assert eval_cmd[1].endswith("scripts/eval_cascade.py")
    assert eval_cmd[eval_cmd.index("--checkpoint") + 1] == str(Path("/repo/runs/s/checkpoint_last.pt"))
    assert eval_cmd[eval_cmd.index("--output-path") + 1] == str(Path("/repo/runs/s/eval.jsonl"))


def test_build_job_steps_compare_and_pvalues():
    job = SweepJob(name="s", config="c.yaml", eval_p_values="0.002,0.003", compare_baseline=True)
    _, steps = _steps_dict(job, gpu=0, out_dir=Path("/repo/runs/s"))

    assert list(steps) == ["train", "eval", "compare"]
    assert steps["eval"][steps["eval"].index("--p-values") + 1] == "0.002,0.003"
    compare = steps["compare"]
    assert compare[1].endswith("scripts/compare_decoders.py")
    assert compare[compare.index("--checkpoint") + 1] == str(Path("/repo/runs/s/checkpoint_last.pt"))
    assert compare[compare.index("--output") + 1] == str(Path("/repo/runs/s/baseline_compare.jsonl"))


def test_build_job_steps_cpu_has_no_cuda_env():
    job = SweepJob(name="s", config="c.yaml")
    env, steps = _steps_dict(job, gpu=0, out_dir=Path("/repo/runs/s"), device="cpu")
    assert env == {}
    assert steps["train"][steps["train"].index("--device") + 1] == "cpu"
    assert steps["eval"][steps["eval"].index("--device") + 1] == "cpu"


def test_jobs_from_configs_applies_overrides():
    jobs = jobs_from_configs(
        ["configs/cascade/surface_rotated_d3.yaml", "configs/cascade/bb72.yaml"],
        total_steps=500, batch_size=64, eval_p_values="0.002", max_shots=2000,
        eval_batch_size=512, no_torch_compile=True, no_ema=True, compare_baseline=True,
        extra_train_args=["--adamw-fallback"],
    )
    assert [j.name for j in jobs] == ["surface_rotated_d3", "bb72"]
    j0 = jobs[0]
    assert j0.train_args == ["--total-steps", "500", "--batch-size", "64", "--no-torch-compile", "--adamw-fallback"]
    assert j0.eval_args == ["--max-shots", "2000", "--batch-size", "512", "--no-ema"]
    assert j0.eval_p_values == "0.002"
    assert j0.compare_baseline is True


def test_parse_gpu_list():
    assert parse_gpu_list("0,1,2,3") == [0, 1, 2, 3]
    assert parse_gpu_list("2") == [2]
    # Empty/None falls back to detected devices (>=1 entry).
    assert len(parse_gpu_list(None)) >= 1


def test_run_sweep_runs_all_jobs_and_uses_only_given_gpus(tmp_path):
    seen: list[tuple[str, int]] = []
    lock = threading.Lock()

    def fake_runner(job: SweepJob, gpu: int, out_dir: Path) -> JobResult:
        with lock:
            seen.append((job.name, gpu))
        return JobResult(name=job.name, gpu=gpu, returncode=0, seconds=0.01, steps=["train", "eval"])

    jobs = [SweepJob(name=f"j{i}", config=f"c{i}.yaml") for i in range(6)]
    results = run_sweep(jobs, gpus=[0, 1, 2, 3], output_root=tmp_path, runner=fake_runner)

    assert len(results) == 6
    assert {r.name for r in results} == {f"j{i}" for i in range(6)}
    assert {gpu for _, gpu in seen} <= {0, 1, 2, 3}
    assert all(r.ok for r in results)


def test_run_sweep_concurrency_bounded_by_slots(tmp_path):
    current = 0
    peak = 0
    lock = threading.Lock()

    def fake_runner(job: SweepJob, gpu: int, out_dir: Path) -> JobResult:
        nonlocal current, peak
        with lock:
            current += 1
            peak = max(peak, current)
        time.sleep(0.05)
        with lock:
            current -= 1
        return JobResult(name=job.name, gpu=gpu, returncode=0, seconds=0.05, steps=["train"])

    jobs = [SweepJob(name=f"j{i}", config=f"c{i}.yaml") for i in range(8)]
    run_sweep(jobs, gpus=[0, 1], jobs_per_gpu=1, output_root=tmp_path, runner=fake_runner)
    assert peak <= 2

    peak = 0
    run_sweep(jobs, gpus=[0, 1], jobs_per_gpu=2, output_root=tmp_path, runner=fake_runner)
    assert peak <= 4


def test_run_sweep_continues_after_job_failure(tmp_path):
    def fake_runner(job: SweepJob, gpu: int, out_dir: Path) -> JobResult:
        rc = 1 if job.name == "j1" else 0
        failed = "train" if rc else None
        return JobResult(name=job.name, gpu=gpu, returncode=rc, seconds=0.01, steps=["train"], failed_step=failed)

    jobs = [SweepJob(name=f"j{i}", config=f"c{i}.yaml") for i in range(3)]
    results = run_sweep(jobs, gpus=[0], output_root=tmp_path, runner=fake_runner)

    assert len(results) == 3
    summary = summarize_results(results)
    assert summary["num_jobs"] == 3
    assert summary["num_failed"] == 1
    assert summary["num_ok"] == 2
    failed = next(r for r in results if not r.ok)
    assert failed.name == "j1" and failed.failed_step == "train"


def test_dry_run_returns_plan_without_invoking_runner(tmp_path):
    def exploding_runner(job, gpu, out_dir):  # pragma: no cover - must not be called
        raise AssertionError("runner should not run during dry-run")

    jobs = [SweepJob(name="j0", config="c0.yaml", compare_baseline=True)]
    results = run_sweep(jobs, gpus=[5], output_root=tmp_path, runner=exploding_runner, dry_run=True)

    assert len(results) == 1
    plan = results[0]
    assert plan.steps == ["train", "eval", "compare"]
    assert plan.planned is not None and len(plan.planned) == 3
    assert any("train_cascade.py" in part for part in plan.planned[0])


def test_subprocess_runner_records_failure_for_bad_command(tmp_path):
    # A config that does not exist makes train_cascade.py exit non-zero; the runner
    # should capture that as a failed 'train' step and write a log, not raise.
    job = SweepJob(name="bad", config="configs/does_not_exist.yaml")
    out_dir = tmp_path / "bad"
    result = subprocess_runner(job, gpu=0, out_dir=out_dir, device="cpu")

    assert result.returncode != 0
    assert result.failed_step == "train"
    assert result.ok is False
    assert Path(result.log_path).exists()


def test_resolve_configs_combines_list_and_glob():
    configs = resolve_configs(
        ["configs/cascade/surface_rotated_d3.yaml"],
        "configs/cascade/paper/surface_rotated_d*_l*_h128.yaml",
    )
    assert "configs/cascade/surface_rotated_d3.yaml" in configs
    assert any("surface_rotated_d7_l7_h128.yaml" in c for c in configs)
    assert len(configs) >= 2

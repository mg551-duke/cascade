"""Multi-GPU sweep orchestration for Cascade training/eval jobs.

The paper's reproduction needs many independent runs (a surface distance sweep
for the Lambda fit; several BB code sizes for the waterfall). Each run fits on a
single GPU, so the most efficient use of an 8x A100 node is to run one job per
GPU in parallel rather than one giant DDP job.

This module provides a robust, testable scheduler:

- ``SweepJob`` describes one run (config + train/eval overrides + optional
  baseline comparison).
- ``run_sweep`` distributes jobs across GPUs with a slot queue, runs each as a
  subprocess pinned via ``CUDA_VISIBLE_DEVICES``, captures logs, and keeps going
  if individual jobs fail.
- ``build_job_steps`` is a pure function (train -> eval -> optional compare) so
  the exact commands can be unit-tested and ``--dry-run`` can print the plan.

The per-GPU subprocess runner can be swapped out (``runner=`` argument) so the
scheduling logic is testable without real GPUs.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SweepJob:
    name: str
    config: str
    train_args: List[str] = field(default_factory=list)
    eval_p_values: Optional[str] = None
    eval_args: List[str] = field(default_factory=list)
    compare_baseline: bool = False
    compare_args: List[str] = field(default_factory=list)


@dataclass
class JobResult:
    name: str
    gpu: int
    returncode: int
    seconds: float
    steps: List[str]
    failed_step: Optional[str] = None
    log_path: Optional[str] = None
    planned: Optional[List[List[str]]] = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.failed_step is None


Runner = Callable[[SweepJob, int, Path], JobResult]


def detect_gpus() -> List[int]:
    """Return visible CUDA device ids, or ``[0]`` as a CPU/dummy fallback."""
    try:
        import torch

        count = torch.cuda.device_count()
        if count > 0:
            return list(range(count))
    except Exception:
        pass
    return [0]


def parse_gpu_list(value: Optional[str]) -> List[int]:
    if not value:
        return detect_gpus()
    return [int(part) for part in value.split(",") if part.strip() != ""]


def build_job_steps(
    job: SweepJob,
    gpu: int,
    out_dir: Path,
    python: str = sys.executable,
    repo_root: Path = _REPO_ROOT,
    device: str = "cuda",
) -> Tuple[dict, List[Tuple[str, List[str]]]]:
    """Build (env-overrides, [(step_name, argv)]) for one job. Pure / no side effects."""
    out_dir = Path(out_dir)
    repo_root = Path(repo_root)
    train_script = str(repo_root / "scripts" / "train_cascade.py")
    eval_script = str(repo_root / "scripts" / "eval_cascade.py")
    compare_script = str(repo_root / "scripts" / "compare_decoders.py")
    checkpoint = str(out_dir / "checkpoint_last.pt")
    device_arg = "cuda" if device == "cuda" else "cpu"

    train_cmd = [
        python, train_script,
        "--config", job.config,
        "--output-dir", str(out_dir),
        "--device", device_arg,
        *job.train_args,
    ]
    eval_cmd = [
        python, eval_script,
        "--checkpoint", checkpoint,
        "--output-path", str(out_dir / "eval.jsonl"),
        "--device", device_arg,
        *job.eval_args,
    ]
    if job.eval_p_values:
        eval_cmd += ["--p-values", job.eval_p_values]
    steps: List[Tuple[str, List[str]]] = [("train", train_cmd), ("eval", eval_cmd)]
    if job.compare_baseline:
        compare_cmd = [
            python, compare_script,
            "--checkpoint", checkpoint,
            "--device", device_arg,
            "--output", str(out_dir / "baseline_compare.jsonl"),
            *job.compare_args,
        ]
        steps.append(("compare", compare_cmd))

    env_overrides = {"CUDA_VISIBLE_DEVICES": str(gpu)} if device == "cuda" else {}
    return env_overrides, steps


def subprocess_runner(
    job: SweepJob,
    gpu: int,
    out_dir: Path,
    python: str = sys.executable,
    repo_root: Path = _REPO_ROOT,
    device: str = "cuda",
) -> JobResult:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_overrides, steps = build_job_steps(job, gpu, out_dir, python, repo_root, device)
    env = dict(os.environ)
    env.update(env_overrides)
    log_path = out_dir / "sweep_job.log"
    start = time.perf_counter()
    failed_step: Optional[str] = None
    returncode = 0
    with log_path.open("w", encoding="utf-8") as log:
        for name, argv in steps:
            log.write(f"\n=== STEP {name} (gpu={gpu}) ===\n{' '.join(argv)}\n")
            log.flush()
            completed = subprocess.run(argv, cwd=str(repo_root), env=env, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode != 0:
                failed_step = name
                returncode = completed.returncode
                break
    return JobResult(
        name=job.name,
        gpu=gpu,
        returncode=returncode,
        seconds=time.perf_counter() - start,
        steps=[name for name, _ in steps],
        failed_step=failed_step,
        log_path=str(log_path),
    )


def run_sweep(
    jobs: Sequence[SweepJob],
    gpus: Sequence[int],
    output_root: str | Path,
    *,
    jobs_per_gpu: int = 1,
    device: str = "cuda",
    runner: Optional[Runner] = None,
    python: str = sys.executable,
    repo_root: Path = _REPO_ROOT,
    dry_run: bool = False,
) -> List[JobResult]:
    """Run jobs across GPUs, at most ``len(gpus) * jobs_per_gpu`` concurrently."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    gpus = list(gpus) or [0]

    if dry_run:
        planned_results: List[JobResult] = []
        for job in jobs:
            out_dir = output_root / job.name
            _, steps = build_job_steps(job, gpus[0], out_dir, python, repo_root, device)
            planned_results.append(
                JobResult(
                    name=job.name, gpu=gpus[0], returncode=0, seconds=0.0,
                    steps=[name for name, _ in steps], planned=[argv for _, argv in steps],
                )
            )
        return planned_results

    if runner is None:
        def runner(job: SweepJob, gpu: int, out_dir: Path) -> JobResult:  # type: ignore[misc]
            return subprocess_runner(job, gpu, out_dir, python, repo_root, device)

    slots: "queue.Queue[int]" = queue.Queue()
    for gpu in gpus:
        for _ in range(max(1, jobs_per_gpu)):
            slots.put(gpu)

    results: List[Optional[JobResult]] = [None] * len(jobs)

    def worker(indexed_job: Tuple[int, SweepJob]) -> None:
        index, job = indexed_job
        gpu = slots.get()
        try:
            out_dir = output_root / job.name
            out_dir.mkdir(parents=True, exist_ok=True)
            results[index] = runner(job, gpu, out_dir)
        finally:
            slots.put(gpu)

    max_workers = max(1, len(gpus) * max(1, jobs_per_gpu))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(worker, list(enumerate(jobs))))
    return [result for result in results if result is not None]


def jobs_from_configs(
    configs: Sequence[str],
    *,
    total_steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    eval_p_values: Optional[str] = None,
    max_shots: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
    no_torch_compile: bool = False,
    no_ema: bool = False,
    compare_baseline: bool = False,
    extra_train_args: Optional[Sequence[str]] = None,
) -> List[SweepJob]:
    jobs: List[SweepJob] = []
    for config in configs:
        train_args: List[str] = []
        if total_steps is not None:
            train_args += ["--total-steps", str(total_steps)]
        if batch_size is not None:
            train_args += ["--batch-size", str(batch_size)]
        if no_torch_compile:
            train_args += ["--no-torch-compile"]
        if extra_train_args:
            train_args += list(extra_train_args)
        eval_args: List[str] = []
        if max_shots is not None:
            eval_args += ["--max-shots", str(max_shots)]
        if eval_batch_size is not None:
            eval_args += ["--batch-size", str(eval_batch_size)]
        if no_ema:
            eval_args += ["--no-ema"]
        jobs.append(
            SweepJob(
                name=Path(config).stem,
                config=str(config),
                train_args=train_args,
                eval_p_values=eval_p_values,
                eval_args=eval_args,
                compare_baseline=compare_baseline,
            )
        )
    return jobs


def summarize_results(results: Sequence[JobResult]) -> dict:
    return {
        "num_jobs": len(results),
        "num_ok": sum(1 for r in results if r.ok),
        "num_failed": sum(1 for r in results if not r.ok),
        "jobs": [
            {
                "name": r.name,
                "gpu": r.gpu,
                "returncode": r.returncode,
                "seconds": r.seconds,
                "steps": r.steps,
                "failed_step": r.failed_step,
                "log_path": r.log_path,
                "ok": r.ok,
            }
            for r in results
        ],
    }


def resolve_configs(configs: Optional[Sequence[str]], config_glob: Optional[str]) -> List[str]:
    resolved: List[str] = list(configs or [])
    if config_glob:
        matched = sorted(glob.glob(config_glob))
        if not matched:
            matched = sorted(glob.glob(str(_REPO_ROOT / config_glob)))
        resolved += matched
    return resolved


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Cascade train/eval jobs in parallel across GPUs.")
    parser.add_argument("--configs", nargs="+", help="Explicit list of config YAML paths.")
    parser.add_argument("--config-glob", help="Glob for config paths, e.g. 'configs/cascade/paper/surface_*.yaml'.")
    parser.add_argument("--gpus", help="Comma-separated GPU ids (default: all visible CUDA devices).")
    parser.add_argument("--jobs-per-gpu", type=int, default=1)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--output-root", default="runs/sweep")
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--eval-p-values")
    parser.add_argument("--max-shots", type=int)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--no-torch-compile", action="store_true")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--compare-baseline", action="store_true", help="Also run compare_decoders per job.")
    parser.add_argument("--extra-train-arg", action="append", default=[], help="Extra arg passed to training. Repeatable.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> List[JobResult]:
    args = parse_args(argv)
    configs = resolve_configs(args.configs, args.config_glob)
    if not configs:
        raise SystemExit("No configs provided. Use --configs and/or --config-glob.")
    gpus = parse_gpu_list(args.gpus)
    jobs = jobs_from_configs(
        configs,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        eval_p_values=args.eval_p_values,
        max_shots=args.max_shots,
        eval_batch_size=args.eval_batch_size,
        no_torch_compile=args.no_torch_compile,
        no_ema=args.no_ema,
        compare_baseline=args.compare_baseline,
        extra_train_args=args.extra_train_arg,
    )
    print(f"Planned {len(jobs)} job(s) across GPUs {gpus} (jobs_per_gpu={args.jobs_per_gpu}, device={args.device}).")
    results = run_sweep(
        jobs, gpus, args.output_root,
        jobs_per_gpu=args.jobs_per_gpu, device=args.device, dry_run=args.dry_run,
    )
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        for result in results:
            print(f"\n[{result.name}] (gpu {result.gpu})")
            for argv_step in result.planned or []:
                print("  " + " ".join(argv_step))
        return results
    summary = summarize_results(results)
    (output_root / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for result in results:
        status = "OK" if result.ok else f"FAILED@{result.failed_step}(rc={result.returncode})"
        print(f"[{result.name}] gpu={result.gpu} {status} {result.seconds:.1f}s log={result.log_path}")
    print(f"{summary['num_ok']}/{summary['num_jobs']} jobs ok -> {output_root / 'sweep_summary.json'}")
    return results


if __name__ == "__main__":  # pragma: no cover
    main()

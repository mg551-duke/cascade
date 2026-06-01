#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


SMOKE_EXPERIMENTS = [
    {
        "name": "surface_d3",
        "config": "configs/cascade/surface_rotated_d3.yaml",
        "steps": 300,
        "batch_size": 64,
        "p_values": "0.002,0.007",
        "eval_batch_size": 512,
        "extra_train_args": ["--bootstrap-steps", "4", "--anneal-steps", "4"],
    },
    {
        "name": "bb72_code_capacity",
        "config": "configs/cascade/bb72.yaml",
        "steps": 200,
        "batch_size": 64,
        "p_values": "0.001,0.0055",
        "eval_batch_size": 256,
        "extra_train_args": ["--bootstrap-steps", "4", "--anneal-steps", "4", "--adamw-fallback"],
    },
    {
        "name": "bb72_circuit_level",
        "config": "configs/cascade/bb72_circuit_level.yaml",
        "steps": 120,
        "batch_size": 32,
        "p_values": "0.001,0.0055",
        "eval_batch_size": 64,
        "extra_train_args": ["--bootstrap-steps", "4", "--anneal-steps", "4", "--adamw-fallback"],
    },
]


SURFACE_MEMORY_X_SMOKE_EXPERIMENTS = [
    {
        "name": "surface_d3_memory_x",
        "config": "configs/cascade/surface_rotated_d3_memory_x.yaml",
        "steps": 60,
        "batch_size": 32,
        "p_values": "0.002,0.007",
        "eval_batch_size": 128,
        "extra_train_args": ["--bootstrap-steps", "2", "--anneal-steps", "2"],
    },
]


SURFACE_LAMBDA_SMOKE_EXPERIMENTS = [
    {
        "name": "surface_d7_lambda",
        "config": "configs/cascade/paper/surface_rotated_d7_l7_h128.yaml",
        "steps": 1,
        "batch_size": 1,
        "p_values": "0.002",
        "eval_batch_size": 8,
        "extra_train_args": [
            "--bootstrap-p",
            "0.002",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--warmup-steps",
            "1",
            "--cosine-steps",
            "1",
            "--no-torch-compile",
        ],
    },
    {
        "name": "surface_d11_lambda",
        "config": "configs/cascade/paper/surface_rotated_d11_l11_h128.yaml",
        "steps": 1,
        "batch_size": 1,
        "p_values": "0.002",
        "eval_batch_size": 8,
        "extra_train_args": [
            "--bootstrap-p",
            "0.002",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--warmup-steps",
            "1",
            "--cosine-steps",
            "1",
            "--no-torch-compile",
        ],
    },
    {
        "name": "surface_d15_lambda",
        "config": "configs/cascade/paper/surface_rotated_d15_l15_h128.yaml",
        "steps": 1,
        "batch_size": 1,
        "p_values": "0.002",
        "eval_batch_size": 8,
        "extra_train_args": [
            "--bootstrap-p",
            "0.002",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--warmup-steps",
            "1",
            "--cosine-steps",
            "1",
            "--no-torch-compile",
        ],
    },
    {
        "name": "surface_d19_lambda",
        "config": "configs/cascade/paper/surface_rotated_d19_l19_h128.yaml",
        "steps": 1,
        "batch_size": 1,
        "p_values": "0.002",
        "eval_batch_size": 8,
        "extra_train_args": [
            "--bootstrap-p",
            "0.002",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--warmup-steps",
            "1",
            "--cosine-steps",
            "1",
            "--no-torch-compile",
        ],
    },
]


SURFACE_LEARNED_SCALING_SMOKE_EXPERIMENTS = [
    {
        "name": "surface_d3_learned_scaling",
        "config": "configs/cascade/surface_rotated_d3.yaml",
        "steps": 600,
        "batch_size": 64,
        "p_values": "0.002",
        "eval_batch_size": 512,
        "extra_train_args": [
            "--bootstrap-p",
            "0.002",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--warmup-steps",
            "50",
            "--cosine-steps",
            "600",
        ],
    },
    {
        "name": "surface_d5_learned_scaling",
        "config": "configs/cascade/surface_rotated_d5.yaml",
        "steps": 600,
        "batch_size": 32,
        "p_values": "0.002",
        "eval_batch_size": 512,
        "extra_train_args": [
            "--bootstrap-p",
            "0.002",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--warmup-steps",
            "50",
            "--cosine-steps",
            "600",
        ],
    },
]


PAPER_TARGET_SMOKE_EXPERIMENTS = [
    {
        "name": "bb144_gross_code_capacity",
        "config": "configs/cascade/bb144_gross.yaml",
        "steps": 8,
        "batch_size": 8,
        "p_values": "0.001",
        "eval_batch_size": 64,
        "extra_train_args": [
            "--bootstrap-p",
            "0.001",
            "--target-p",
            "0.001",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--adamw-fallback",
        ],
    },
    {
        "name": "bb288_double_gross_code_capacity",
        "config": "configs/cascade/bb288_double_gross.yaml",
        "steps": 8,
        "batch_size": 8,
        "p_values": "0.002",
        "eval_batch_size": 64,
        "extra_train_args": [
            "--bootstrap-p",
            "0.001",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--adamw-fallback",
        ],
    },
]


PAPER_TARGET_CIRCUIT_SMOKE_EXPERIMENTS = [
    {
        "name": "bb144_gross_circuit_level",
        "config": "configs/cascade/bb144_gross_circuit_level.yaml",
        "steps": 2,
        "batch_size": 2,
        "p_values": "0.001",
        "eval_batch_size": 8,
        "extra_train_args": [
            "--bootstrap-p",
            "0.001",
            "--target-p",
            "0.001",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--adamw-fallback",
        ],
    },
    {
        "name": "bb288_double_gross_circuit_level",
        "config": "configs/cascade/bb288_double_gross_circuit_level.yaml",
        "steps": 2,
        "batch_size": 2,
        "p_values": "0.002",
        "eval_batch_size": 4,
        "extra_train_args": [
            "--bootstrap-p",
            "0.001",
            "--target-p",
            "0.002",
            "--bootstrap-steps",
            "1",
            "--anneal-steps",
            "1",
            "--adamw-fallback",
        ],
    },
]


BB72_FULL_ROUND_SMOKE_EXPERIMENTS = [
    {
        "name": "bb72_circuit_level_full_round",
        "config": "configs/cascade/bb72_circuit_level_full_round_smoke.yaml",
        "steps": 240,
        "batch_size": 16,
        "p_values": "0.0001,0.001,0.0055",
        "eval_batch_size": 32,
        "extra_train_args": [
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
        ],
    },
]


BB72_MUON_LION_SMOKE_EXPERIMENTS = [
    {
        "name": "bb72_circuit_level_full_round_muon_lion",
        "config": "configs/cascade/bb72_circuit_level_full_round_smoke.yaml",
        "steps": 1200,
        "batch_size": 16,
        "p_values": "0.0001,0.001,0.0055",
        "eval_batch_size": 512,
        "extra_train_args": [
            "--bootstrap-p",
            "0.0001",
            "--target-p",
            "0.001",
            "--bootstrap-steps",
            "20",
            "--anneal-steps",
            "40",
            "--warmup-steps",
            "100",
            "--cosine-steps",
            "1200",
            "--bb-readout-scatter",
            "learned",
            "--log-every",
            "100",
        ],
    },
]


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def filter_experiments(experiments: list[dict], names: list[str] | None) -> list[dict]:
    if not names:
        return list(experiments)
    by_name = {exp["name"]: exp for exp in experiments}
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise ValueError(f"Unknown experiment name(s): {unknown}. Available: {sorted(by_name)}")
    return [by_name[name] for name in names]


def train_summary(out_dir: Path) -> dict:
    log_path = out_dir / "train_log.jsonl"
    if not log_path.exists():
        return {
            "train_log_path": str(log_path),
            "train_log_exists": False,
            "train_log_records": 0,
            "train_logged_steps": 0,
        }

    rows = read_jsonl(log_path)
    step_rows = [row for row in rows if "step" in row and "loss" in row]
    complete = next((row for row in reversed(rows) if row.get("event") == "training_complete"), None)
    info = {
        "train_log_path": str(log_path),
        "train_log_exists": True,
        "train_log_records": len(rows),
        "train_logged_steps": len(step_rows),
        "train_completed": complete is not None,
        "train_seconds": complete.get("seconds") if complete else None,
        "train_checkpoint": complete.get("checkpoint") if complete else None,
    }
    if not step_rows:
        return info

    initial = step_rows[0]
    final = step_rows[-1]
    initial_loss = initial.get("loss")
    final_loss = final.get("loss")
    loss_delta = None
    loss_decrease = None
    if initial_loss is not None and final_loss is not None:
        loss_delta = final_loss - initial_loss
        loss_decrease = initial_loss - final_loss
    info.update(
        {
            "train_initial_step": initial.get("step"),
            "train_final_step": final.get("step"),
            "train_initial_p": initial.get("p"),
            "train_final_p": final.get("p"),
            "train_initial_loss": initial_loss,
            "train_final_loss": final_loss,
            "train_loss_delta": loss_delta,
            "train_loss_decrease": loss_decrease,
            "train_final_block_error": final.get("block_error"),
            "train_final_per_observable_bce": final.get("per_observable_bce"),
            "train_final_per_observable_error_rate": final.get("per_observable_error_rate"),
            "train_final_per_observable_error_count": final.get("per_observable_error_count"),
            "train_final_predicted_positive": final.get("predicted_positive"),
            "train_final_actual_positive": final.get("actual_positive"),
            "train_final_lr": final.get("lr"),
            "train_final_grad_norm": final.get("grad_norm"),
            "train_final_shots_s": final.get("shots_s"),
        }
    )
    return info


def summary_row(experiment: str, row: dict, train_info: dict | None = None) -> dict:
    summary = {
        "experiment": experiment,
        "code": row.get("code"),
        "code_family": row.get("code_family"),
        "data_mode": row.get("data_mode"),
        "task_basis": row.get("task_basis"),
        "hidden_dim": row.get("hidden_dim"),
        "depth": row.get("depth"),
        "parameterization": row.get("parameterization"),
        "input_embedding": row.get("input_embedding"),
        "bb_convolution": row.get("bb_convolution"),
        "bb_conv_backend": row.get("bb_conv_backend"),
        "bb_readout_scatter": row.get("bb_readout_scatter"),
        "optimizer": row.get("optimizer"),
        "use_adamw_fallback": row.get("use_adamw_fallback"),
        "distance": row.get("distance"),
        "rounds": row.get("rounds"),
        "tensor_rounds": row.get("tensor_rounds"),
        "num_observables": row.get("num_observables"),
        "checkpoint_step": row.get("checkpoint_step"),
        "eval_use_ema": row.get("eval_use_ema"),
        "ema_decay": row.get("ema_decay"),
        "ema_weight_mass": row.get("ema_weight_mass"),
        "geometry_strong_id": row.get("geometry_strong_id"),
        "noise_model": row.get("noise_model"),
        "data_source_kind": row.get("data_source_kind"),
        "stim_circuit_sha256": row.get("stim_circuit_sha256"),
        "p": row["p"],
        "shots": row["shots"],
        "block_errors": row["block_errors"],
        "p_block": row["p_block"],
        "p_l_per_cycle": row["p_l_per_cycle"],
        "p_block_interval": row.get("p_block_interval"),
        "p_l_per_cycle_interval": row.get("p_l_per_cycle_interval"),
        "no_flip_block_errors": row.get("no_flip_block_errors"),
        "no_flip_p_block": row.get("no_flip_p_block"),
        "no_flip_p_l_per_cycle": row.get("no_flip_p_l_per_cycle"),
        "no_flip_p_block_interval": row.get("no_flip_p_block_interval"),
        "no_flip_p_l_per_cycle_interval": row.get("no_flip_p_l_per_cycle_interval"),
        "per_observable_errors": row.get("per_observable_errors"),
        "per_observable_error_rate": row.get("per_observable_error_rate"),
        "per_observable_error_interval": row.get("per_observable_error_interval"),
        "predicted_positive": row.get("predicted_positive"),
        "actual_positive": row.get("actual_positive"),
        "per_observable_predicted_positive": row.get("per_observable_predicted_positive"),
        "per_observable_actual_positive": row.get("per_observable_actual_positive"),
        "confidence_mode": row.get("confidence_mode"),
        "confidence": row.get("confidence"),
        "reliability_bins": row.get("reliability_bins"),
        "seconds": row.get("seconds"),
        "model_latency_s": row.get("model_latency_s"),
        "batch_size": row.get("batch_size"),
        "hardware": row.get("hardware"),
        "device": row.get("device"),
        "dtype": row.get("dtype"),
        "checkpoint": row.get("checkpoint"),
        "data_source": row.get("data_source"),
    }
    if train_info:
        summary.update(train_info)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Cascade smoke reproduction experiments.")
    parser.add_argument("--output-root", default="runs/reproduction_smoke")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-shots", type=int, default=2000)
    parser.add_argument(
        "--include-paper-target-smoke",
        action="store_true",
        help="Also run tiny BB144/BB288 code-capacity rows at public target p values.",
    )
    parser.add_argument(
        "--include-surface-memory-x-smoke",
        action="store_true",
        help="Also run a tiny rotated surface-code memory_x row to cover both surface memory bases.",
    )
    parser.add_argument(
        "--include-surface-lambda-smoke",
        action="store_true",
        help="Also run tiny d=7/11/15/19 surface rows at p=0.002 for Lambda comparison plumbing.",
    )
    parser.add_argument(
        "--include-surface-learned-scaling-smoke",
        action="store_true",
        help="Also run short learned surface d3/d5 rows at p=0.002 for local scaling diagnostics.",
    )
    parser.add_argument(
        "--include-paper-target-circuit-smoke",
        action="store_true",
        help="Also run tiny full-round BB144/BB288 circuit-level rows at public target p values.",
    )
    parser.add_argument(
        "--include-bb72-full-round-smoke",
        action="store_true",
        help="Also run a BB72 circuit-level smoke with R=d rounds instead of the faster R=2 default.",
    )
    parser.add_argument(
        "--include-bb72-muon-lion-smoke",
        action="store_true",
        help="Also run the longer BB72 R=d smoke with the intended Muon+Lion optimizer split.",
    )
    parser.add_argument(
        "--experiment",
        action="append",
        help="Run only a named experiment from the assembled default/optional set. May be repeated.",
    )
    args = parser.parse_args()

    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    experiments = list(SMOKE_EXPERIMENTS)
    if args.include_surface_memory_x_smoke:
        experiments.extend(SURFACE_MEMORY_X_SMOKE_EXPERIMENTS)
    if args.include_surface_lambda_smoke:
        experiments.extend(SURFACE_LAMBDA_SMOKE_EXPERIMENTS)
    if args.include_surface_learned_scaling_smoke:
        experiments.extend(SURFACE_LEARNED_SCALING_SMOKE_EXPERIMENTS)
    if args.include_paper_target_smoke:
        experiments.extend(PAPER_TARGET_SMOKE_EXPERIMENTS)
    if args.include_paper_target_circuit_smoke:
        experiments.extend(PAPER_TARGET_CIRCUIT_SMOKE_EXPERIMENTS)
    if args.include_bb72_full_round_smoke:
        experiments.extend(BB72_FULL_ROUND_SMOKE_EXPERIMENTS)
    if args.include_bb72_muon_lion_smoke:
        experiments.extend(BB72_MUON_LION_SMOKE_EXPERIMENTS)
    try:
        experiments = filter_experiments(experiments, args.experiment)
    except ValueError as exc:
        parser.error(str(exc))
    for exp in experiments:
        out_dir = root / exp["name"]
        run(
            [
                sys.executable,
                "scripts/train_cascade.py",
                "--config",
                exp["config"],
                "--total-steps",
                str(exp["steps"]),
                "--batch-size",
                str(exp["batch_size"]),
                "--output-dir",
                str(out_dir),
                "--device",
                args.device,
                *exp["extra_train_args"],
            ]
        )
        eval_path = out_dir / "eval_raw.jsonl"
        run(
            [
                sys.executable,
                "scripts/eval_cascade.py",
                "--checkpoint",
                str(out_dir / "checkpoint_last.pt"),
                "--p-values",
                exp["p_values"],
                "--max-shots",
                str(args.max_shots),
                "--batch-size",
                str(exp["eval_batch_size"]),
                "--output-path",
                str(eval_path),
                "--device",
                args.device,
                "--no-ema",
            ]
        )
        train_info = train_summary(out_dir)
        for row in read_jsonl(eval_path):
            summary.append(summary_row(exp["name"], row, train_info))
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()

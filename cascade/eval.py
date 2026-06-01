from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch

from .config import config_from_dict, merge_p_values, update_dataclass
from .data import build_data_source
from .metrics import aggregate_counts_with_confidence_mode
from .model import CascadeNet
from .train import apply_legacy_model_config_from_state, normalize_compiled_state_dict, resolve_device

EVAL_CSV_FIELDNAMES = [
    "experiment",
    "code",
    "code_family",
    "data_mode",
    "task_basis",
    "hidden_dim",
    "depth",
    "parameterization",
    "input_embedding",
    "bb_convolution",
    "bb_conv_backend",
    "bb_readout_scatter",
    "optimizer",
    "use_adamw_fallback",
    "distance",
    "rounds",
    "tensor_rounds",
    "num_observables",
    "checkpoint_step",
    "eval_use_ema",
    "ema_decay",
    "ema_weight_mass",
    "geometry_strong_id",
    "data_source_kind",
    "noise_model",
    "stim_circuit_sha256",
    "p",
    "shots",
    "block_errors",
    "p_block",
    "p_l_per_cycle",
    "p_block_interval",
    "p_l_per_cycle_interval",
    "no_flip_block_errors",
    "no_flip_p_block",
    "no_flip_p_l_per_cycle",
    "no_flip_p_block_interval",
    "no_flip_p_l_per_cycle_interval",
    "per_observable_errors",
    "per_observable_error_rate",
    "per_observable_error_interval",
    "predicted_positive",
    "actual_positive",
    "per_observable_predicted_positive",
    "per_observable_actual_positive",
    "confidence_mode",
    "confidence",
    "reliability_bins",
    "seconds",
    "model_latency_s",
    "batch_size",
    "hardware",
    "device",
    "dtype",
    "checkpoint",
    "data_source",
]

CSV_JSON_FIELDS = {
    "p_block_interval",
    "p_l_per_cycle_interval",
    "no_flip_p_block_interval",
    "no_flip_p_l_per_cycle_interval",
    "per_observable_errors",
    "per_observable_error_rate",
    "per_observable_error_interval",
    "per_observable_predicted_positive",
    "per_observable_actual_positive",
    "confidence",
    "reliability_bins",
    "data_source",
}


def _csv_value(key: str, value):
    if key in CSV_JSON_FIELDS and value is not None:
        return json.dumps(value, sort_keys=True)
    return value


def _csv_row(row: dict) -> dict:
    return {key: _csv_value(key, row.get(key)) for key in EVAL_CSV_FIELDNAMES}


def _result_code(config) -> str:
    if config.model.code_family == "bb":
        return config.model.bb_spec or "bb"
    distance = config.model.distance if config.model.distance is not None else "unknown"
    return f"surface_rotated_d{distance}"


def _evaluation_metadata(config, source, state: dict, *, p: float, use_ema: bool) -> dict:
    data_source = source.provenance(p) if hasattr(source, "provenance") else {}
    checkpoint_step = int(state.get("step", 0))
    eval_use_ema = bool(use_ema and "ema" in state)
    ema_decay = None
    ema_weight_mass = None
    if eval_use_ema:
        ema_decay = float(state["ema"].get("decay", config.train.ema_decay))
        ema_weight_mass = 1.0 - ema_decay**checkpoint_step
    return {
        "experiment": config.name,
        "code": _result_code(config),
        "code_family": config.model.code_family,
        "data_mode": config.model.data_mode,
        "task_basis": config.model.task_basis,
        "hidden_dim": config.model.hidden_dim,
        "depth": config.model.depth,
        "parameterization": config.model.parameterization,
        "input_embedding": config.model.input_embedding,
        "bb_convolution": config.model.bb_convolution if config.model.code_family == "bb" else None,
        "bb_conv_backend": config.model.bb_conv_backend if config.model.code_family == "bb" else None,
        "bb_readout_scatter": config.model.bb_readout_scatter if config.model.code_family == "bb" else None,
        "optimizer": "adamw_fallback" if config.train.use_adamw_fallback else "muon_lion",
        "use_adamw_fallback": config.train.use_adamw_fallback,
        "distance": config.model.distance,
        "rounds": config.model.rounds,
        "tensor_rounds": getattr(source.geometry, "rounds", config.model.rounds),
        "num_observables": getattr(source.geometry, "num_observables", config.model.num_observables),
        "checkpoint_step": checkpoint_step,
        "eval_use_ema": eval_use_ema,
        "ema_decay": ema_decay,
        "ema_weight_mass": ema_weight_mass,
        "geometry_strong_id": state.get("geometry_strong_id", getattr(source.geometry, "strong_id", None)),
        "data_source_kind": data_source.get("kind"),
        "noise_model": data_source.get("noise_model"),
        "stim_circuit_sha256": data_source.get("stim_circuit_sha256"),
        "data_source": data_source,
    }


def load_model_from_checkpoint(checkpoint: str | Path, device: torch.device, use_ema: bool = True):
    state = torch.load(checkpoint, map_location=device)
    config = config_from_dict(state["config"])
    model_state = normalize_compiled_state_dict(state["model"])
    apply_legacy_model_config_from_state(config, model_state)
    source = build_data_source(config)
    model = CascadeNet(config.model, source.geometry).to(device)
    model.load_state_dict(model_state, strict=True)
    if use_ema and "ema" in state:
        shadow = normalize_compiled_state_dict(state["ema"]["shadow"])
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in shadow:
                    param.copy_(shadow[name].to(device=device, dtype=param.dtype))
    model.eval()
    return config, source, model, state


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint: str | Path,
    p_values: list[float] | None = None,
    max_shots: int | None = None,
    max_errors: int | None = None,
    batch_size: int | None = None,
    confidence_mode: Literal["product", "minimum"] | None = None,
    output_path: str | Path | None = None,
    device_name: str = "auto",
    use_ema: bool = True,
) -> list[dict]:
    device = resolve_device(device_name)
    config, source, model, state = load_model_from_checkpoint(checkpoint, device, use_ema=use_ema)
    p_values = list(config.eval.p_values if p_values is None else p_values)
    max_shots = config.eval.max_shots if max_shots is None else max_shots
    max_errors = config.eval.max_errors if max_errors is None else max_errors
    batch_size = config.eval.batch_size if batch_size is None else batch_size
    confidence_mode = config.eval.confidence_mode if confidence_mode is None else confidence_mode
    output_path = Path(output_path or config.eval.output_path)
    results = []
    for p in p_values:
        logits_chunks: list[np.ndarray] = []
        label_chunks: list[np.ndarray] = []
        shots = 0
        block_errors = 0
        start = time.perf_counter()
        inference_seconds = 0.0
        while shots < max_shots and block_errors < max_errors:
            take = min(batch_size, max_shots - shots)
            batch = source.sample_tensor_batch(take, p=p)
            x = torch.from_numpy(batch.inputs).to(device=device, dtype=torch.float32)
            if x.ndim == 5:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            t0 = time.perf_counter()
            logits = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds += time.perf_counter() - t0
            logits_np = logits.detach().float().cpu().numpy()
            labels_np = batch.observables.astype(np.bool_)
            logits_chunks.append(logits_np)
            label_chunks.append(labels_np)
            pred = logits_np > 0
            block_errors += int((pred != labels_np).any(axis=1).sum())
            shots += take
        elapsed = time.perf_counter() - start
        all_logits = np.concatenate(logits_chunks, axis=0)
        all_labels = np.concatenate(label_chunks, axis=0)
        counts = aggregate_counts_with_confidence_mode(
            all_logits,
            all_labels,
            config.model.rounds,
            config.eval.confidence_discard_rates,
            confidence_mode,
        )
        counts.update(
            {
                **_evaluation_metadata(config, source, state, p=p, use_ema=use_ema),
                "p": p,
                "seconds": elapsed,
                "model_latency_s": inference_seconds / max(1, shots),
                "batch_size": batch_size,
                "hardware": platform.platform(),
                "device": str(device),
                "dtype": "fp32_eval",
                "checkpoint": str(checkpoint),
            }
        )
        results.append(counts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    csv_path = output_path.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=EVAL_CSV_FIELDNAMES,
        )
        writer.writeheader()
        for row in results:
            writer.writerow(_csv_row(row))
    return results


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Cascade checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--p-values")
    parser.add_argument("--max-shots", type=int)
    parser.add_argument("--max-errors", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--confidence-mode", choices=["minimum", "product"])
    parser.add_argument("--output-path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ema", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> list[dict]:
    args = parse_args(argv)
    device = args.device
    state = torch.load(args.checkpoint, map_location="cpu")
    config = config_from_dict(state["config"])
    update_dataclass(
        config.eval,
        max_shots=args.max_shots,
        max_errors=args.max_errors,
        batch_size=args.batch_size,
        confidence_mode=args.confidence_mode,
    )
    p_values = merge_p_values(config.eval.p_values, args.p_values)
    output_path = args.output_path or config.eval.output_path
    return evaluate_checkpoint(
        args.checkpoint,
        p_values=p_values,
        max_shots=config.eval.max_shots,
        max_errors=config.eval.max_errors,
        batch_size=config.eval.batch_size,
        confidence_mode=config.eval.confidence_mode,
        output_path=output_path,
        device_name=device,
        use_ema=not args.no_ema,
    )


if __name__ == "__main__":  # pragma: no cover
    main()

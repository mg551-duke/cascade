from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .config import (
    CascadeExperimentConfig,
    curriculum_p,
    load_config,
    scaled_curriculum_steps,
    update_dataclass,
)
from .data import CascadeBatchProvider, build_data_source
from .ema import EMA
from .model import CascadeNet
from .optim import CascadeLRScheduler, build_optimizer, clip_grad_norm_finite

COMPILED_MODULE_PREFIX = "_orig_mod."


def git_metadata(cwd: str | Path = ".") -> dict:
    root = Path(cwd)

    def run_git(args: list[str]) -> str | None:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception:
            return None
        return result.stdout.strip()

    commit = run_git(["rev-parse", "HEAD"])
    status = run_git(["status", "--short"])
    branch = run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status),
        "status_short": status,
    }


def checkpoint_provenance(config: CascadeExperimentConfig, source) -> dict:
    return {
        "git": git_metadata(),
        "runtime": runtime_metadata(resolve_device(config.train.device)),
        "geometry_strong_id": source.geometry.strong_id,
        "data_source": source.provenance(config.train.target_p),
        "paper": config.paper.to_dict() if hasattr(config.paper, "to_dict") else config.paper.__dict__,
    }


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def runtime_metadata(device: torch.device) -> dict:
    cuda_available = torch.cuda.is_available()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "mps_available": bool(
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        ),
    }


def autocast_context(device: torch.device, dtype_name: str):
    if device.type == "cuda" and dtype_name == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if device.type == "cuda" and dtype_name == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _tensor_batch_to_device(batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(batch.inputs).to(device=device, dtype=torch.float32)
    if x.ndim == 5:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    y = torch.from_numpy(batch.observables).to(device=device, dtype=torch.float32)
    return x, y


def unwrap_compiled_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def checkpoint_model_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return dict(unwrap_compiled_model(model).state_dict())


def normalize_compiled_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not any(key.startswith(COMPILED_MODULE_PREFIX) for key in state_dict):
        return state_dict
    normalized = {}
    for key, value in state_dict.items():
        normalized_key = key.removeprefix(COMPILED_MODULE_PREFIX)
        if normalized_key in normalized:
            raise ValueError(f"Duplicate checkpoint key after compile-prefix normalization: {normalized_key}")
        normalized[normalized_key] = value
    return normalized


def normalize_ema_state_dict(state: dict) -> dict:
    normalized = dict(state)
    if "shadow" in normalized:
        normalized["shadow"] = normalize_compiled_state_dict(normalized["shadow"])
    return normalized


def apply_legacy_model_config_from_state(config: CascadeExperimentConfig, model_state: dict[str, torch.Tensor]) -> None:
    if "input.proj.weight" in model_state and "input.event_embedding.weight" not in model_state:
        config.model.input_embedding = "linear_projection"


def training_batch_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    logits = logits.detach()
    labels_bool = labels.detach().bool()
    pred = logits > 0
    mismatch = pred != labels_bool
    per_obs_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels.detach(), reduction="none"
    ).mean(dim=0)
    return {
        "per_observable_bce": per_obs_loss.cpu().tolist(),
        "block_error": float(mismatch.any(dim=1).float().mean().cpu()),
        "per_observable_error_rate": mismatch.float().mean(dim=0).cpu().tolist(),
        "per_observable_error_count": mismatch.sum(dim=0).cpu().tolist(),
        "predicted_positive": int(pred.sum().cpu()),
        "actual_positive": int(labels_bool.sum().cpu()),
    }


def _emit_training_log(record: dict, log_file) -> None:
    line = json.dumps(record)
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


def save_checkpoint(
    path: Path,
    config: CascadeExperimentConfig,
    model: nn.Module,
    ema: EMA,
    optimizer,
    scheduler: CascadeLRScheduler,
    step: int,
    provenance: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config.to_dict(),
            "model": checkpoint_model_state_dict(model),
            "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "geometry_strong_id": provenance["geometry_strong_id"],
            "provenance": provenance,
        },
        path,
    )


def train(config: CascadeExperimentConfig, resume_checkpoint: str | Path | None = None) -> Path:
    set_seeds(config.train.seed)
    resume_state = None
    if resume_checkpoint is not None:
        resume_state = torch.load(resume_checkpoint, map_location=resolve_device(config.train.device))
        apply_legacy_model_config_from_state(config, normalize_compiled_state_dict(resume_state["model"]))
    device = resolve_device(config.train.device)
    source = build_data_source(config)
    provenance = checkpoint_provenance(config, source)
    model = CascadeNet(config.model, source.geometry).to(device)
    optimizer = build_optimizer(model, config.train)
    scheduler = CascadeLRScheduler(optimizer, config.train)
    ema = EMA(model, decay=config.train.ema_decay)
    start_step = 0
    if resume_state is not None:
        state = resume_state
        checkpoint_geometry = state.get("geometry_strong_id")
        if checkpoint_geometry is not None and checkpoint_geometry != source.geometry.strong_id:
            raise ValueError(
                "Resume checkpoint geometry does not match current config: "
                f"{checkpoint_geometry!r} != {source.geometry.strong_id!r}"
            )
        model.load_state_dict(normalize_compiled_state_dict(state["model"]), strict=True)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        if "ema" in state:
            ema.load_state_dict(normalize_ema_state_dict(state["ema"]))
        start_step = int(state.get("step", 0))
        if start_step > config.train.total_steps:
            raise ValueError(
                f"Resume checkpoint step {start_step} is beyond requested total_steps {config.train.total_steps}"
            )
    forward_model: nn.Module = model
    if config.model.torch_compile and hasattr(torch, "compile"):
        forward_model = torch.compile(model)  # type: ignore[assignment]
    loss_fn = nn.BCEWithLogitsLoss()
    out_dir = Path(config.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.resolved.json").open("w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2)
    train_log_path = out_dir / "train_log.jsonl"
    train_log_mode = "a" if resume_checkpoint is not None else "w"

    accum = max(1, int(config.train.grad_accum_steps))
    effective_batch = config.train.batch_size * accum
    total_micro = config.train.total_steps * accum
    start = time.perf_counter()
    last_log = start
    last_step = start_step
    with train_log_path.open(train_log_mode, encoding="utf-8") as train_log, CascadeBatchProvider(
        config, source
    ) as batches:
        next_prefetch_micro = start_step * accum
        if batches.is_prefetching:
            prefetch_until = min(total_micro, next_prefetch_micro + batches.prefetch_depth)
            while next_prefetch_micro < prefetch_until:
                batches.prefetch(
                    next_prefetch_micro,
                    config.train.batch_size,
                    p=curriculum_p(config.train, next_prefetch_micro // accum),
                )
                next_prefetch_micro += 1
        for step in range(start_step, config.train.total_steps):
            p = curriculum_p(config.train, step)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            logits = y = None
            for micro in range(accum):
                micro_id = step * accum + micro
                if batches.is_prefetching:
                    batch = batches.get(micro_id)
                    if next_prefetch_micro < total_micro:
                        batches.prefetch(
                            next_prefetch_micro,
                            config.train.batch_size,
                            p=curriculum_p(config.train, next_prefetch_micro // accum),
                        )
                        next_prefetch_micro += 1
                else:
                    batch = batches.sample_tensor_batch(config.train.batch_size, p=p)
                x, y = _tensor_batch_to_device(batch, device)
                with autocast_context(device, config.train.dtype):
                    logits = forward_model(x)
                    loss = loss_fn(logits, y) / accum
                loss.backward()
                step_loss += float(loss.detach())
            grad_norm = clip_grad_norm_finite(model.parameters(), config.train.grad_clip_norm)
            scheduler.step()
            optimizer.step()
            ema.update(model)

            if (step + 1) % config.train.log_every == 0 or step == start_step:
                now = time.perf_counter()
                elapsed = max(now - last_log, 1e-9)
                shots_s = (step + 1 - last_step) * effective_batch / elapsed
                with torch.no_grad():
                    batch_metrics = training_batch_metrics(logits, y)
                mem = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0
                _emit_training_log(
                    {
                        "step": step + 1,
                        "p": p,
                        "loss": step_loss,
                        **batch_metrics,
                        "lr": scheduler.get_last_lr(),
                        "grad_norm": grad_norm,
                        "shots_s": shots_s,
                        "effective_batch": effective_batch,
                        "grad_accum_steps": accum,
                        "gpu_mem_mib": mem,
                    },
                    train_log,
                )
                last_log = now
                last_step = step + 1

            if (step + 1) % config.train.checkpoint_every == 0:
                save_checkpoint(
                    out_dir / f"checkpoint_{step + 1}.pt",
                    config,
                    model,
                    ema,
                    optimizer,
                    scheduler,
                    step + 1,
                    provenance,
                )

        ckpt = out_dir / "checkpoint_last.pt"
        save_checkpoint(ckpt, config, model, ema, optimizer, scheduler, config.train.total_steps, provenance)
        total = time.perf_counter() - start
        _emit_training_log(
            {"event": "training_complete", "seconds": total, "checkpoint": str(ckpt)},
            train_log,
        )
    return ckpt


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Cascade decoder.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int)
    parser.add_argument("--log-every", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-data-workers", type=int)
    parser.add_argument("--target-p", type=float)
    parser.add_argument("--bootstrap-p", type=float)
    parser.add_argument("--bootstrap-steps", type=int)
    parser.add_argument("--anneal-steps", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--cosine-steps", type=int)
    parser.add_argument("--final-lr-fraction", type=float)
    parser.add_argument("--torch-compile", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--task-basis", choices=["x", "z"])
    parser.add_argument("--bb-readout-scatter", choices=["fixed", "learned"])
    parser.add_argument("--mup-readout-zero-init", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume-checkpoint")
    parser.add_argument("--adamw-fallback", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Path:
    args = parse_args(argv)
    config = load_config(args.config)
    bootstrap_steps = args.bootstrap_steps
    anneal_steps = args.anneal_steps
    if args.total_steps is not None:
        scaled_bootstrap, scaled_anneal = scaled_curriculum_steps(
            config.train.bootstrap_steps,
            config.train.anneal_steps,
            config.train.total_steps,
            args.total_steps,
        )
        if bootstrap_steps is None:
            bootstrap_steps = scaled_bootstrap
        if anneal_steps is None:
            anneal_steps = scaled_anneal
    update_dataclass(
        config.model,
        bb_readout_scatter=args.bb_readout_scatter,
        task_basis=args.task_basis,
        torch_compile=args.torch_compile,
        grad_checkpoint=args.grad_checkpoint,
        mup_readout_zero_init=args.mup_readout_zero_init,
    )
    update_dataclass(
        config.train,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        num_data_workers=args.num_data_workers,
        target_p=args.target_p,
        bootstrap_p=args.bootstrap_p,
        bootstrap_steps=bootstrap_steps,
        anneal_steps=anneal_steps,
        warmup_steps=args.warmup_steps,
        cosine_steps=args.cosine_steps,
        final_lr_fraction=args.final_lr_fraction,
    )
    if args.adamw_fallback:
        config.train.use_adamw_fallback = True
    return train(config, resume_checkpoint=args.resume_checkpoint)


if __name__ == "__main__":  # pragma: no cover
    main()

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import torch
from torch import nn

from .convs import BBTorusConv, CheckToDataTorusConv, DataToCheckTorusConv
from .eval import load_model_from_checkpoint
from .model import count_parameters
from .train import resolve_device, unwrap_compiled_model


def _profile_autocast(device: torch.device, dtype_name: str):
    if dtype_name == "fp32":
        return nullcontext()
    if dtype_name == "bf16":
        if device.type in {"cpu", "cuda"}:
            return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        raise ValueError(f"bf16 profiling is not supported on device type {device.type!r}")
    if dtype_name == "fp16":
        if device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        raise ValueError("fp16 profiling requires a CUDA device")
    raise ValueError("dtype must be one of: fp32, bf16, fp16")


def _dtype_size_bytes(dtype_name: str) -> int:
    return 4 if dtype_name == "fp32" else 2


@torch.no_grad()
def estimate_forward_macs_and_activations(
    model: nn.Module,
    x: torch.Tensor,
    dtype_name: str = "fp32",
) -> tuple[int, int]:
    macs = 0
    activation_elements = 0
    handles = []

    def add_activation(output) -> None:
        nonlocal activation_elements
        if isinstance(output, torch.Tensor):
            activation_elements += int(output.numel())

    def conv3d_hook(module: nn.Conv3d, inputs, output) -> None:
        nonlocal macs
        add_activation(output)
        kernel = module.kernel_size
        kernel_ops = (module.in_channels // module.groups) * kernel[0] * kernel[1] * kernel[2]
        macs += int(output.numel() * kernel_ops)

    def linear_hook(module: nn.Linear, inputs, output) -> None:
        nonlocal macs
        add_activation(output)
        macs += int(output.numel() * module.in_features)

    def bb_torus_hook(module: BBTorusConv, inputs, output) -> None:
        nonlocal macs
        add_activation(output)
        b, _, t, _, ell, m = inputs[0].shape
        macs += int(len(module.offsets) * b * t * ell * m * module.channels * module.channels)

    def bb_bipartite_hook(module: CheckToDataTorusConv | DataToCheckTorusConv, inputs, output) -> None:
        nonlocal macs
        add_activation(output)
        b, _, t, _, ell, m = inputs[0].shape
        in_channels = module.weight.shape[1]
        out_channels = module.weight.shape[2]
        macs += int(len(module.edges) * b * t * ell * m * in_channels * out_channels)

    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            handles.append(module.register_forward_hook(conv3d_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, BBTorusConv):
            handles.append(module.register_forward_hook(bb_torus_hook))
        elif isinstance(module, (CheckToDataTorusConv, DataToCheckTorusConv)):
            handles.append(module.register_forward_hook(bb_bipartite_hook))
    try:
        with _profile_autocast(x.device, dtype_name):
            _ = model(x)
    finally:
        for handle in handles:
            handle.remove()
    return macs, activation_elements


@torch.no_grad()
def profile_checkpoint(
    checkpoint: str | Path,
    batch_sizes: list[int],
    repeats: int = 20,
    warmup: int = 5,
    device: str = "auto",
    dtype: str = "fp32",
    use_torch_compile: bool = False,
) -> list[dict]:
    dev = resolve_device(device)
    config, source, model, _ = load_model_from_checkpoint(checkpoint, dev, use_ema=True)
    if use_torch_compile:
        if not hasattr(torch, "compile"):
            raise ValueError("torch.compile is not available in this PyTorch build")
        model = torch.compile(model)  # type: ignore[assignment]
    params = count_parameters(unwrap_compiled_model(model))
    rows = []
    for batch_size in batch_sizes:
        batch = source.sample_tensor_batch(batch_size, p=config.noise.p)
        x = torch.from_numpy(batch.inputs).to(device=dev, dtype=torch.float32)
        if x.ndim == 5:
            x = x.contiguous(memory_format=torch.channels_last_3d)
        cold_start = time.perf_counter()
        with _profile_autocast(dev, dtype):
            _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        cold_seconds = time.perf_counter() - cold_start
        for _ in range(warmup):
            with _profile_autocast(dev, dtype):
                _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        start = time.perf_counter()
        for _ in range(repeats):
            with _profile_autocast(dev, dtype):
                _ = model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        seconds = time.perf_counter() - start
        macs, activation_elements = estimate_forward_macs_and_activations(unwrap_compiled_model(model), x, dtype)
        rows.append(
            {
                "batch_size": batch_size,
                "cold_start_s": cold_seconds,
                "warm_latency_s": seconds / repeats,
                "samples_s": batch_size * repeats / seconds,
                "parameters": params,
                "macs_per_batch": macs,
                "macs_per_sample": macs / batch_size,
                "activation_elements": int(x.numel()),
                "profiled_activation_elements": activation_elements,
                "activation_memory_bytes": activation_elements * _dtype_size_bytes(dtype),
                "device": str(dev),
                "dtype": dtype,
                "torch_compile": use_torch_compile,
            }
        )
    return rows


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile Cascade inference latency.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-sizes", default="1,8,64,512")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--torch-compile", action="store_true")
    parser.add_argument("--output")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> list[dict]:
    args = parse_args(argv)
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    rows = profile_checkpoint(
        args.checkpoint,
        batch_sizes,
        args.repeats,
        args.warmup,
        args.device,
        args.dtype,
        args.torch_compile,
    )
    text = "\n".join(json.dumps(row) for row in rows)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return rows


if __name__ == "__main__":  # pragma: no cover
    main()

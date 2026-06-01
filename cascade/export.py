from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch

from .eval import load_model_from_checkpoint
from .train import resolve_device


@torch.no_grad()
def export_checkpoint(
    checkpoint: str | Path,
    output: str | Path,
    format: str = "torchscript",
    device: str = "auto",
) -> Path:
    dev = resolve_device(device)
    config, source, model, _ = load_model_from_checkpoint(checkpoint, dev, use_ema=True)
    batch = source.sample_tensor_batch(1, p=config.noise.p)
    x = torch.from_numpy(batch.inputs).to(device=dev, dtype=torch.float32)
    if x.ndim == 5:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if format == "torchscript":
        traced = torch.jit.trace(model, x)
        traced.save(str(output))
    elif format == "onnx":
        torch.onnx.export(model, x, str(output), input_names=["detectors"], output_names=["logical_logits"])
    else:
        raise ValueError("format must be 'torchscript' or 'onnx'")
    return output


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a Cascade checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--format", choices=["torchscript", "onnx"], default="torchscript")
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Path:
    args = parse_args(argv)
    return export_checkpoint(args.checkpoint, args.output, args.format, args.device)


if __name__ == "__main__":  # pragma: no cover
    main()

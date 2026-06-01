from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .eval import load_model_from_checkpoint
from .train import resolve_device


def export_trace(
    path: str | Path,
    *,
    syndrome: np.ndarray,
    true_observables: np.ndarray,
    predicted_observables: np.ndarray,
    trace: dict,
    detector_coords: np.ndarray,
    valid_mask: np.ndarray,
    geometry_metadata: dict,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        syndrome=syndrome,
        true_observables=true_observables,
        predicted_observables=predicted_observables,
        logical_probs_by_layer=np.asarray(trace["logical_probs"], dtype=object),
        logical_logits_by_layer=np.asarray(trace["logical_logits"], dtype=object),
        node_energy_by_layer=np.asarray(trace["node_energy"], dtype=object),
        node_delta_energy_by_layer=np.asarray(trace["node_delta_energy"], dtype=object),
        detector_coords=detector_coords,
        valid_mask=valid_mask,
        geometry_metadata=json.dumps(geometry_metadata),
    )
    return path


def render_surface_energy_frames(trace_npz: str | Path, output_dir: str | Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("matplotlib is required for rendering trace frames") from exc
    data = np.load(trace_npz, allow_pickle=True)
    energy_layers = data["node_energy_by_layer"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for layer_idx, energy in enumerate(energy_layers):
        arr = np.asarray(energy)[0]
        while arr.ndim > 2:
            arr = arr.mean(axis=0)
        plt.figure(figsize=(5, 5))
        plt.imshow(arr, cmap="magma")
        plt.colorbar(label="normalized feature L2")
        plt.title(f"Cascade diagnostic node energy layer {layer_idx}")
        plt.tight_layout()
        plt.savefig(output_dir / f"energy_layer_{layer_idx:03d}.png", dpi=150)
        plt.close()


@torch.no_grad()
def visualize_checkpoint_sample(checkpoint: str | Path, output_path: str | Path, p: Optional[float] = None, device: str = "auto") -> Path:
    dev = resolve_device(device)
    config, source, model, _ = load_model_from_checkpoint(checkpoint, dev, use_ema=True)
    batch = source.sample_tensor_batch(1, p=p or config.noise.p)
    x = torch.from_numpy(batch.inputs).to(device=dev, dtype=torch.float32)
    if x.ndim == 5:
        x = x.contiguous(memory_format=torch.channels_last_3d)
    out = model(x, return_trace=True)
    logits = out["logits"]
    trace = out["trace"].as_detached_cpu()
    pred = (logits.detach().cpu().numpy() > 0).astype(np.uint8)
    geom = source.geometry
    metadata = {"code_family": config.model.code_family, "strong_id": geom.strong_id}
    detector_coords = getattr(geom, "detector_coords", np.zeros((0, 3)))
    return export_trace(
        output_path,
        syndrome=batch.inputs,
        true_observables=batch.observables,
        predicted_observables=pred,
        trace=trace,
        detector_coords=detector_coords,
        valid_mask=geom.valid_mask,
        geometry_metadata=metadata,
    )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a Cascade diagnostic trace for one sample.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="cascade_trace.npz")
    parser.add_argument("--p", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--render-dir")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> Path:
    args = parse_args(argv)
    path = visualize_checkpoint_sample(args.checkpoint, args.output, p=args.p, device=args.device)
    if args.render_dir:
        render_surface_energy_frames(path, args.render_dir)
    return path


if __name__ == "__main__":  # pragma: no cover
    main()

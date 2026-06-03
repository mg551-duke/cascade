"""Export Cascade traces to a self-contained, frontend-ready bundle.

Layout::

    trace_bundle/
        manifest.json
        geometry.json
        sample_0000.npz
        ...
        viewer_index.json
        static/   (PNG frames, written by render_static)

Visualization float tensors are stored as ``float16`` by default; integer arrays
are kept compact. Large traces can also be written as Zarr.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from .schema import CascadeTrace, LayerTrace


def _float(arr, float_dtype: str):
    return np.asarray(arr, dtype=np.float16 if float_dtype == "float16" else np.float32)


def _stack_layer(layers: List[LayerTrace], attr: str, fill_shape, float_dtype: str) -> Optional[np.ndarray]:
    vals = [getattr(layer, attr) for layer in layers]
    if all(v is None for v in vals):
        return None
    out = []
    for v in vals:
        if v is None:
            out.append(np.full(fill_shape, np.nan, dtype=np.float32))
        else:
            out.append(np.asarray(v, dtype=np.float32).reshape(fill_shape))
    return _float(np.stack(out, axis=0), float_dtype)


def _stack_scalar(layers: List[LayerTrace], attr: str, float_dtype: str) -> Optional[np.ndarray]:
    vals = [getattr(layer, attr) for layer in layers]
    if all(v is None for v in vals):
        return None
    arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
    return _float(arr, float_dtype)


def _node_shape(node_count: int, sample_layer: Optional[np.ndarray]) -> tuple:
    if sample_layer is None:
        return (node_count,)
    arr = np.asarray(sample_layer)
    return arr.shape


def _sample_npz_dict(trace: CascadeTrace, float_dtype: str) -> dict:
    layers = trace.layers
    node_count = int(trace.geometry.get("node_count", 0))
    sample = trace.sample
    layer_indices = np.array([layer.layer_index for layer in layers], dtype=np.int32)

    # Reference shapes from the first non-None layer entry.
    def ref(attr, default):
        for layer in layers:
            v = getattr(layer, attr)
            if v is not None:
                return np.asarray(v).shape
        return default

    out: dict = {
        "syndrome": np.asarray(sample["syndrome"], dtype=np.uint8),
        "final_logits": _float(sample["logits_final"], float_dtype),
        "final_probs": _float(sample["probs_final"], float_dtype),
        "final_predicted_observables": np.asarray(sample["observables_pred"], dtype=np.uint8),
        "layer_indices": layer_indices,
    }

    node_energy = _stack_layer(layers, "node_energy", ref("node_energy", (node_count,)), float_dtype)
    if node_energy is not None:
        out["node_energy_by_layer"] = node_energy
    node_delta = _stack_layer(layers, "node_delta_energy", ref("node_delta_energy", (node_count,)), float_dtype)
    if node_delta is not None:
        out["node_delta_energy_by_layer"] = node_delta

    logical_probs = _stack_layer(layers, "logical_probs", ref("logical_probs", (1,)), float_dtype)
    if logical_probs is not None:
        out["logical_probs_by_layer"] = logical_probs
        out["logical_logits_by_layer"] = _stack_layer(
            layers, "logical_logits", ref("logical_logits", (1,)), float_dtype
        )
        ent = _stack_scalar(layers, "logical_entropy", float_dtype)
        mar = _stack_scalar(layers, "logical_margin", float_dtype)
        if ent is not None:
            out["logical_entropy_by_layer"] = ent
        if mar is not None:
            out["logical_margin_by_layer"] = mar

    # Optional fields.
    if sample.get("observables_true") is not None:
        out["true_observables"] = np.asarray(sample["observables_true"], dtype=np.uint8)
    if sample.get("true_error") is not None:
        out["true_error"] = np.asarray(sample["true_error"], dtype=np.uint8)

    pca = _stack_layer(layers, "node_pca3", ref("node_pca3", (node_count, 3)), float_dtype)
    if pca is not None:
        out["node_pca3_by_layer"] = pca
    edge_probe = _stack_layer(layers, "edge_probe_prob", ref("edge_probe_prob", (1,)), float_dtype)
    if edge_probe is not None:
        out["edge_probe_prob_by_layer"] = edge_probe
    residual = _stack_layer(layers, "soft_residual_defect_prob", ref("soft_residual_defect_prob", (node_count,)), float_dtype)
    if residual is not None:
        out["soft_residual_defect_prob_by_layer"] = residual
    attribution = _stack_layer(layers, "node_attribution", ref("node_attribution", (node_count,)), float_dtype)
    if attribution is not None:
        out["node_attribution_by_layer"] = attribution

    # Top messages: stored as an object array of [K, cols] per layer (ragged-safe).
    if any(layer.top_messages is not None for layer in layers):
        msgs = np.empty(len(layers), dtype=object)
        for i, layer in enumerate(layers):
            msgs[i] = (
                np.zeros((0, 5), dtype=np.float32)
                if layer.top_messages is None
                else np.asarray(layer.top_messages, dtype=np.float32)
            )
        out["top_messages_by_layer"] = msgs

    # Recovery overlays (added by representative_recovery / M5).
    for key in ("base_recovery", "predicted_logical_representative", "representative_recovery_final"):
        if sample.get(key) is not None:
            out[key] = np.asarray(sample[key], dtype=np.uint8)
    if sample.get("representative_recovery_by_layer") is not None:
        out["representative_recovery_by_layer"] = np.asarray(sample["representative_recovery_by_layer"], dtype=np.uint8)
    return out


def _final_confidence(probs_final) -> float:
    p = np.asarray(probs_final, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return 1.0
    return float(np.mean(np.maximum(p, 1.0 - p)))


def export_trace_bundle(
    traces: List[CascadeTrace],
    output_dir: str | Path,
    *,
    float_dtype: str = "float16",
    use_zarr: bool = False,
) -> Path:
    if not traces:
        raise ValueError("export_trace_bundle requires at least one trace")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "static").mkdir(exist_ok=True)

    (out / "manifest.json").write_text(json.dumps(traces[0].manifest, indent=2, default=_json_default) + "\n", encoding="utf-8")
    (out / "geometry.json").write_text(json.dumps(traces[0].geometry, default=_json_default) + "\n", encoding="utf-8")

    samples_index = []
    for i, trace in enumerate(traces):
        sample_id = f"sample_{i:04d}"
        npz_dict = _sample_npz_dict(trace, float_dtype)
        npz_path = out / f"{sample_id}.npz"
        if use_zarr:
            _write_zarr(out / f"{sample_id}.zarr", npz_dict)
            stored = f"{sample_id}.zarr"
        else:
            np.savez_compressed(npz_path, **npz_dict)
            stored = f"{sample_id}.npz"
        sample = trace.sample
        samples_index.append(
            {
                "sample_id": sample_id,
                "npz_path": stored,
                "has_true_error": sample.get("true_error") is not None,
                "has_edge_probe": "edge_probe_prob_by_layer" in npz_dict,
                "has_attribution": "node_attribution_by_layer" in npz_dict,
                "has_representative_recovery": "representative_recovery_final" in npz_dict,
                "final_predicted_observables": np.asarray(sample["observables_pred"], dtype=int).tolist(),
                "true_observables": None
                if sample.get("observables_true") is None
                else np.asarray(sample["observables_true"], dtype=int).tolist(),
                "final_confidence": _final_confidence(sample["probs_final"]),
            }
        )

    viewer_index = {
        "samples": samples_index,
        "layer_indices": list(traces[0].manifest.get("layer_indices", [])),
        "geometry_path": "geometry.json",
        "manifest_path": "manifest.json",
        "code_family": traces[0].manifest.get("code_family"),
        "code_id": traces[0].manifest.get("code_id"),
        "logical_evidence_label": traces[0].manifest.get("logical_evidence_label"),
        "semantic_warnings": traces[0].manifest.get("semantic_warnings", []),
    }
    (out / "viewer_index.json").write_text(json.dumps(viewer_index, indent=2, default=_json_default) + "\n", encoding="utf-8")

    # Relay-compatible viewer manifest (panels, honest labels, color scales).
    from .viewer_manifest import build_viewer_manifest

    viewer_manifest = build_viewer_manifest(traces[0].manifest, traces[0].geometry)
    (out / "viewer_manifest.json").write_text(
        json.dumps(viewer_manifest, indent=2, default=_json_default) + "\n", encoding="utf-8"
    )
    return out


def _write_zarr(path: Path, arrays: dict) -> None:
    import zarr  # optional dependency

    root = zarr.open(str(path), mode="w")
    for key, value in arrays.items():
        if value.dtype == object:
            continue
        root.create_dataset(key, data=value, overwrite=True)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def load_trace_bundle(output_dir: str | Path) -> dict:
    """Reload a bundle's manifest, geometry, viewer index, and per-sample arrays."""
    out = Path(output_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    geometry = json.loads((out / "geometry.json").read_text(encoding="utf-8"))
    viewer_index = json.loads((out / "viewer_index.json").read_text(encoding="utf-8"))
    samples = []
    for entry in viewer_index["samples"]:
        path = out / entry["npz_path"]
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=True) as data:
                samples.append({k: data[k] for k in data.files})
        else:
            samples.append({"_path": str(path)})
    return {"manifest": manifest, "geometry": geometry, "viewer_index": viewer_index, "samples": samples}

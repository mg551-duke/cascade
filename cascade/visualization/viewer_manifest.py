"""Relay-compatible viewer manifest + browser-friendly JSON bundle.

The static ``.npz`` bundle written by :mod:`cascade.visualization.export` is ideal
for Python/matplotlib but cannot be ``fetch``-ed directly in a browser. This module

* builds a ``viewer_manifest.json`` describing the ordered visualization *panels*,
  their honest semantic labels, color scales, and which fields are available, and
* writes a parallel JSON bundle (``geometry.json`` + ``sample_XXXX.json``) that the
  ``CascadeTraceViewer`` React/D3 component (and the relay docs viewer) can load
  without an npz reader.

Every panel label is passed through the forbidden-label guard so the viewer can
never present hidden activations as BP messages, LLRs, or physical probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from .schema import SEMANTIC_LABELS, SEMANTIC_WARNINGS, assert_no_forbidden_labels

SCHEMA_VERSION = "1.0"


# Ordered "story" of panels. ``domain`` says where values live; ``kind`` and
# ``color_scale`` are rendering hints (the exported data carries no colors).
_PANELS = [
    {
        "id": "detection_events",
        "field": "syndrome",
        "label": SEMANTIC_LABELS["syndrome"],
        "kind": "node_binary",
        "domain": "detector_node",
        "color_scale": "reds",
        "diverging": False,
        "always": True,
        "semantic_note": "Input detector bits (detection events).",
    },
    {
        "id": "feature_activity",
        "field": "node_energy_by_layer",
        "label": SEMANTIC_LABELS["node_energy"],
        "kind": "node_scalar_by_layer",
        "domain": "detector_node",
        "color_scale": "viridis",
        "diverging": False,
        "flag": "node_energy",
        "semantic_note": "Calibrated learned-feature magnitude. NOT a probability.",
    },
    {
        "id": "feature_change",
        "field": "node_delta_energy_by_layer",
        "label": SEMANTIC_LABELS["node_delta_energy"],
        "kind": "node_scalar_by_layer",
        "domain": "detector_node",
        "color_scale": "magma",
        "diverging": False,
        "flag": "node_delta_energy",
        "semantic_note": "Per-layer change in learned-feature magnitude.",
    },
    {
        "id": "feature_embedding",
        "field": "node_pca3_by_layer",
        "label": "Feature embedding (PCA-3 -> RGB)",
        "kind": "node_rgb_by_layer",
        "domain": "detector_node",
        "color_scale": "rgb",
        "diverging": False,
        "flag": "node_pca3",
        "semantic_note": "3D PCA of learned features mapped to color. NOT physical.",
    },
    {
        "id": "directional_flow",
        "field": "top_messages_by_layer",
        "label": SEMANTIC_LABELS["directional_flow"],
        "kind": "flow_by_layer",
        "domain": "detector_node",
        "color_scale": "grays",
        "diverging": False,
        "flag": "top_messages",
        "semantic_note": "Top geometry-conv feature contributions; learned features, not message-passing beliefs.",
    },
    {
        "id": "logical_evidence",
        "field": "logical_probs_by_layer",
        "label": SEMANTIC_LABELS["logical_probs"],
        "kind": "logical_curve",
        "domain": "global",
        "color_scale": "category",
        "diverging": False,
        "flag": "logical_probs",
        "semantic_note": "Logical evidence vs depth (see logical_evidence_label).",
    },
    {
        "id": "edge_probe",
        "field": "edge_probe_prob_by_layer",
        "label": SEMANTIC_LABELS["edge_probe_prob"],
        "kind": "data_scalar_by_layer",
        "domain": "data_qubit",
        "color_scale": "purples",
        "diverging": False,
        "flag": "edge_probe_prob",
        "semantic_note": "Post-hoc diagnostic probe estimate; not a native decoder readout.",
    },
    {
        "id": "residual_defects",
        "field": "soft_residual_defect_prob_by_layer",
        "label": SEMANTIC_LABELS["soft_residual_defect_prob"],
        "kind": "node_scalar_by_layer",
        "domain": "detector_node",
        "color_scale": "oranges",
        "diverging": False,
        "flag": "soft_residual_defect_prob",
        "semantic_note": "Soft residual defect from the diagnostic edge probe.",
    },
    {
        "id": "attribution",
        "field": "node_attribution_by_layer",
        "label": SEMANTIC_LABELS["node_attribution"],
        "kind": "node_scalar_by_layer",
        "domain": "detector_node",
        "color_scale": "rdbu",
        "diverging": True,
        "flag": "node_attribution",
        "semantic_note": "Saliency of the logical decision w.r.t. each node.",
    },
    {
        "id": "representative_recovery",
        "field": "representative_recovery_final",
        "label": SEMANTIC_LABELS["representative_recovery"],
        "kind": "data_overlay",
        "domain": "data_qubit",
        "color_scale": "greens",
        "diverging": False,
        "flag": "representative_recovery",
        "semantic_note": "A representative recovery (r_base XOR L(lambda_hat)); not the network's raw output.",
    },
    {
        "id": "true_error",
        "field": "true_error",
        "label": SEMANTIC_LABELS["true_error"],
        "kind": "data_overlay",
        "domain": "data_qubit",
        "color_scale": "blues",
        "diverging": False,
        "flag": "true_error",
        "semantic_note": "Ground-truth simulated error (when available).",
    },
]


def _layout(geometry: dict) -> str:
    if geometry.get("bb_metadata"):
        return geometry["bb_metadata"].get("layout", "unwrapped_torus_planes")
    if geometry.get("surface_metadata"):
        return geometry["surface_metadata"].get("layout", "spacetime")
    return "generic"


def build_viewer_manifest(manifest: dict, geometry: dict) -> dict:
    """Build the relay-compatible viewer manifest (panels + labels + availability)."""
    available = manifest.get("available_fields", {})
    panels = []
    for spec in _PANELS:
        assert_no_forbidden_labels(spec["label"], spec["semantic_note"])
        is_available = bool(spec.get("always") or available.get(spec.get("flag", ""), False))
        panel = {k: v for k, v in spec.items() if k not in ("always", "flag")}
        panel["available"] = is_available
        panels.append(panel)
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "cascade_visualization_viewer_manifest",
        "code": {
            "id": manifest.get("code_id"),
            "family": manifest.get("code_family"),
            "layout": _layout(geometry),
            "node_count": geometry.get("node_count"),
        },
        "layers": [
            {"index": int(i), "name": "input_embedding" if i == 0 else f"residual_block_{i - 1}"}
            for i in manifest.get("layer_indices", [])
        ],
        "panels": panels,
        "available_fields": available,
        "logical_evidence_label": manifest.get("logical_evidence_label"),
        "semantic": {
            "labels": SEMANTIC_LABELS,
            "warnings": list(SEMANTIC_WARNINGS),
            "forbidden_label_guard": True,
        },
        "geometry_path": "geometry.json",
        "viewer_index_path": "viewer_index.json",
    }


def _jsonify(value, round_to: int = 5):
    arr = np.asarray(value)
    if arr.dtype == object:  # ragged (e.g. top_messages per layer)
        return [_jsonify(v, round_to) for v in arr]
    if np.issubdtype(arr.dtype, np.floating):
        out = np.where(np.isfinite(arr), np.round(arr.astype(np.float64), round_to), None)
        return out.tolist()
    return arr.tolist()


def sample_to_json(arrays: dict, round_to: int = 5) -> dict:
    """Convert a per-sample array dict (npz layout) to a JSON-safe dict."""
    return {key: _jsonify(value, round_to) for key, value in arrays.items()}


def write_relay_json_bundle(
    bundle_dir: str | Path,
    *,
    round_to: int = 5,
    max_samples: Optional[int] = None,
) -> Path:
    """Convert an exported npz bundle into a browser-loadable JSON bundle in-place.

    Adds ``viewer_manifest.json`` and ``json/sample_XXXX.json`` alongside the npz
    files, so a static web viewer can ``fetch`` the trace without an npz reader.
    """
    from .export import load_trace_bundle

    bundle_dir = Path(bundle_dir)
    bundle = load_trace_bundle(bundle_dir)
    manifest, geometry, viewer_index = bundle["manifest"], bundle["geometry"], bundle["viewer_index"]

    viewer_manifest = build_viewer_manifest(manifest, geometry)
    (bundle_dir / "viewer_manifest.json").write_text(
        json.dumps(viewer_manifest, indent=2), encoding="utf-8"
    )

    json_dir = bundle_dir / "json"
    json_dir.mkdir(exist_ok=True)
    entries = viewer_index["samples"]
    if max_samples is not None:
        entries = entries[:max_samples]
    sample_paths: List[str] = []
    for entry, arrays in zip(entries, bundle["samples"]):
        payload = sample_to_json(arrays, round_to)
        sample_path = json_dir / f"{entry['sample_id']}.json"
        sample_path.write_text(json.dumps(payload), encoding="utf-8")
        sample_paths.append(f"json/{entry['sample_id']}.json")

    web_index = {
        "viewer_manifest_path": "viewer_manifest.json",
        "geometry_path": "geometry.json",
        "samples": [
            {**entry, "json_path": path} for entry, path in zip(entries, sample_paths)
        ],
    }
    (bundle_dir / "web_index.json").write_text(json.dumps(web_index, indent=2), encoding="utf-8")
    return bundle_dir

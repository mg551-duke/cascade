import numpy as np
import pytest

from qldpc_bench.decoders.cascade_visualization.export import export_trace_bundle, load_trace_bundle
from qldpc_bench.decoders.cascade_visualization.schema import (
    CascadeTrace,
    LayerTrace,
    assert_no_forbidden_labels,
)


def _fake_trace(node_count=4, num_layers=3, num_obs=1):
    manifest = {
        "artifact_type": "cascade_visualization_trace",
        "schema_version": "1.0",
        "code_family": "surface",
        "code_id": "surface_rotated_d3",
        "layer_indices": list(range(num_layers)),
        "logical_evidence_label": "final decision only",
        "semantic_warnings": ["Hidden features are not BP messages or LLRs."],
    }
    geometry = {
        "node_count": node_count,
        "detector_coords": [[0.0, float(i), 0.0] for i in range(node_count)],
        "detector_sites": [],
        "surface_metadata": {"layout": "planar"},
        "bb_metadata": None,
    }
    layers = []
    for layer in range(num_layers):
        layers.append(
            LayerTrace(
                layer_index=layer,
                layer_name=f"residual_block_{layer}",
                node_energy=np.random.rand(node_count).astype(np.float32),
                node_delta_energy=np.random.rand(node_count).astype(np.float32),
                node_pca3=np.random.rand(node_count, 3).astype(np.float32),
                logical_logits=np.random.randn(num_obs).astype(np.float32),
                logical_probs=np.random.rand(num_obs).astype(np.float32),
                logical_entropy=0.5,
                logical_margin=0.3,
                predicted_logical_class=np.zeros(num_obs, dtype=np.int8),
            )
        )
    sample = {
        "syndrome": np.zeros(node_count, np.uint8),
        "observables_true": np.zeros(num_obs, np.uint8),
        "observables_pred": np.zeros(num_obs, np.uint8),
        "logits_final": np.zeros(num_obs, np.float32),
        "probs_final": np.full(num_obs, 0.5, np.float32),
        "true_error": None,
        "sample_source": "manual",
        "physical_error_rate": 0.08,
        "seed": 0,
    }
    return CascadeTrace(manifest=manifest, geometry=geometry, sample=sample, layers=layers)


def test_export_reload_roundtrip(tmp_path):
    traces = [_fake_trace(), _fake_trace()]
    out = export_trace_bundle(traces, tmp_path / "bundle")
    assert (out / "manifest.json").exists()
    assert (out / "geometry.json").exists()
    assert (out / "sample_0000.npz").exists()
    assert (out / "viewer_index.json").exists()

    bundle = load_trace_bundle(out)
    sample = bundle["samples"][0]
    required = [
        "syndrome",
        "final_logits",
        "final_probs",
        "final_predicted_observables",
        "layer_indices",
        "node_energy_by_layer",
        "node_delta_energy_by_layer",
        "logical_probs_by_layer",
        "logical_entropy_by_layer",
        "logical_margin_by_layer",
    ]
    for key in required:
        assert key in sample, key
    assert sample["node_energy_by_layer"].shape == (3, 4)
    assert sample["logical_probs_by_layer"].shape == (3, 1)
    assert bundle["viewer_index"]["samples"][0]["sample_id"] == "sample_0000"
    assert bundle["manifest"]["semantic_warnings"]


def test_forbidden_labels_guard():
    # Honest labels are allowed.
    assert_no_forbidden_labels("Feature activity", "Logical probability", "Directional feature flow")
    # Misleading physical labels are rejected.
    for bad in ["this is an LLR heatmap", "qubit marginal field", "physical error probability", "the CNN correction"]:
        with pytest.raises(ValueError):
            assert_no_forbidden_labels(bad)

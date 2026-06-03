import numpy as np

from qldpc_bench.decoders.cascade_visualization.export import export_trace_bundle
from qldpc_bench.decoders.cascade_visualization.render_static import render_bundle, render_sample
from qldpc_bench.decoders.cascade_visualization.schema import CascadeTrace, LayerTrace


def _surface_trace(node_count=9, num_layers=3, num_obs=1):
    # 3x3 planar grid of detector coords (t, x, y).
    coords = [[0.0, float(i % 3), float(i // 3)] for i in range(node_count)]
    manifest = {
        "code_family": "surface",
        "code_id": "surface_rotated_d3",
        "layer_indices": list(range(num_layers)),
        "logical_evidence_label": "final readout applied to intermediate representation",
        "semantic_warnings": ["Hidden features are not BP messages or LLRs."],
    }
    geometry = {
        "node_count": node_count,
        "detector_coords": coords,
        "detector_sites": [],
        "surface_metadata": {"layout": "planar"},
        "bb_metadata": None,
    }
    layers = [
        LayerTrace(
            layer_index=layer,
            layer_name=f"residual_block_{layer}",
            node_energy=np.random.rand(node_count).astype(np.float32),
            node_delta_energy=np.random.rand(node_count).astype(np.float32),
            logical_logits=np.random.randn(num_obs).astype(np.float32),
            logical_probs=np.random.rand(num_obs).astype(np.float32),
            logical_entropy=0.4,
            logical_margin=0.2,
        )
        for layer in range(num_layers)
    ]
    syndrome = (np.random.rand(node_count) > 0.6).astype(np.uint8)
    sample = {
        "syndrome": syndrome,
        "observables_true": np.zeros(num_obs, np.uint8),
        "observables_pred": np.zeros(num_obs, np.uint8),
        "logits_final": np.zeros(num_obs, np.float32),
        "probs_final": np.full(num_obs, 0.4, np.float32),
        "true_error": None,
        "sample_source": "manual",
        "physical_error_rate": 0.08,
        "seed": 0,
    }
    return CascadeTrace(manifest=manifest, geometry=geometry, sample=sample, layers=layers)


def test_render_bundle_writes_pngs(tmp_path):
    traces = [_surface_trace(), _surface_trace()]
    out = export_trace_bundle(traces, tmp_path / "bundle")
    rendered = render_bundle(out)
    assert rendered
    assert all(p.endswith(".png") for p in rendered)
    pngs = list((out / "static").glob("*.png"))
    assert len(pngs) >= 2
    assert any("feature_activity" in p.name for p in pngs)
    assert any("logical_evidence" in p.name for p in pngs)
    assert (out / "index.html").exists()
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "Hidden features are not BP messages" in html


def test_render_sample_returns_paths(tmp_path):
    trace = _surface_trace()
    arrays = {
        "layer_indices": np.array([0, 1, 2]),
        "syndrome": np.asarray(trace.sample["syndrome"]),
        "node_energy_by_layer": np.random.rand(3, trace.geometry["node_count"]).astype(np.float32),
        "logical_probs_by_layer": np.random.rand(3, 1).astype(np.float32),
        "logical_entropy_by_layer": np.array([0.4, 0.3, 0.2], dtype=np.float32),
    }
    paths = render_sample(trace.geometry, arrays, trace.manifest, tmp_path, "sample_0000")
    assert len(paths) == 2

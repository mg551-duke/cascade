import json

import numpy as np
import pytest

from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade_visualization.config import VisualizationConfig
from qldpc_bench.decoders.cascade_visualization.export import export_trace_bundle
from qldpc_bench.decoders.cascade_visualization.schema import FORBIDDEN_LABELS
from qldpc_bench.decoders.cascade_visualization.trace import CascadeTraceExtractor
from qldpc_bench.decoders.cascade_visualization.viewer_manifest import (
    build_viewer_manifest,
    write_relay_json_bundle,
)


def _train_tiny_surface(tmp_path):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=1,
            hidden_dim=8,
            depth=2,
            task_basis="z",
            data_mode="surface_code_capacity",
            conv_kernel_time=1,
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.1),
    )
    cfg.train.total_steps = 3
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    cfg.train.checkpoint_every = 1000
    cfg.train.output_dir = str(tmp_path / "train")
    return train(cfg)


def _extract(tmp_path):
    ckpt = _train_tiny_surface(tmp_path)
    viz = VisualizationConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        code_family="surface",
        output_dir=str(tmp_path / "bundle"),
        sample_source="dataset",
        num_samples=3,
        p=0.1,
        logical_evidence_mode="final_head_on_each_layer",
        device="cpu",
        save_attribution=True,
        attribution_method="grad_x_activation",
        save_representative_recovery=True,
        base_recovery_backend="canonical_solver",
        save_edge_probe=False,
        save_directional_flow=True,
    )
    return CascadeTraceExtractor(viz).extract()


def test_build_viewer_manifest_panels_and_labels(tmp_path):
    traces = _extract(tmp_path)
    vm = build_viewer_manifest(traces[0].manifest, traces[0].geometry)
    assert vm["artifact_type"] == "cascade_visualization_viewer_manifest"
    assert vm["code"]["family"] == "surface"
    assert len(vm["layers"]) == len(traces[0].manifest["layer_indices"])
    ids = {p["id"] for p in vm["panels"]}
    assert {"detection_events", "feature_activity", "logical_evidence", "attribution"} <= ids
    # detection_events is always available; availability mirrors manifest flags.
    by_id = {p["id"]: p for p in vm["panels"]}
    assert by_id["detection_events"]["available"] is True
    assert by_id["attribution"]["available"] is traces[0].manifest["available_fields"]["node_attribution"]
    # No panel label or note may contain a forbidden physical label.
    for panel in vm["panels"]:
        text = (panel["label"] + " " + panel["semantic_note"]).lower()
        for bad in FORBIDDEN_LABELS:
            assert bad not in text


def test_write_relay_json_bundle_roundtrip(tmp_path):
    traces = _extract(tmp_path)
    out = export_trace_bundle(traces, tmp_path / "bundle")
    # export always writes the viewer manifest.
    vm = json.loads((out / "viewer_manifest.json").read_text())
    assert vm["code"]["id"] == "surface_rotated_d3"

    write_relay_json_bundle(out)
    web_index = json.loads((out / "web_index.json").read_text())
    assert len(web_index["samples"]) == len(traces)
    for entry in web_index["samples"]:
        sample = json.loads((out / entry["json_path"]).read_text())
        assert "syndrome" in sample
        assert "node_energy_by_layer" in sample
        # by-layer arrays carry one row per selected layer.
        assert len(sample["node_energy_by_layer"]) == len(traces[0].manifest["layer_indices"])
        # JSON values are plain lists/None, never NaN tokens.
        flat = json.dumps(sample)
        assert "NaN" not in flat


def test_viewer_manifest_exported_for_bb(tmp_path):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="bb",
            distance=6,
            bb_spec="bb72",
            rounds=1,
            hidden_dim=8,
            depth=2,
            task_basis="z",
            data_mode="bb_code_capacity",
            conv_kernel_time=1,
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.05),
    )
    cfg.train.total_steps = 3
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    cfg.train.checkpoint_every = 1000
    cfg.train.output_dir = str(tmp_path / "train")
    ckpt = train(cfg)

    viz = VisualizationConfig(
        checkpoint_path=ckpt,
        code_id="bb72",
        code_family="bb",
        output_dir=str(tmp_path / "bundle"),
        sample_source="dataset",
        num_samples=2,
        p=0.05,
        logical_evidence_mode="final_head_on_each_layer",
        device="cpu",
        save_attribution=False,
        save_representative_recovery=False,
        save_edge_probe=False,
        save_directional_flow=False,
    )
    traces = CascadeTraceExtractor(viz).extract()
    vm = build_viewer_manifest(traces[0].manifest, traces[0].geometry)
    assert vm["code"]["layout"] == "unwrapped_torus_planes"
    # Directional flow is surface-only -> not available for BB.
    flow = next(p for p in vm["panels"] if p["id"] == "directional_flow")
    assert flow["available"] is False

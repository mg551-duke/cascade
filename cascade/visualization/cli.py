"""Command-line entry points for building and rendering Cascade trace bundles."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .config import VisualizationConfig
from .export import export_trace_bundle
from .trace import CascadeTraceExtractor


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="Path to a trained Cascade checkpoint.")
    parser.add_argument("--code-id", required=True, help="Human-readable code id, e.g. surface_rotated_d5.")
    parser.add_argument("--code-family", choices=["surface", "bb", "generic"], required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ema", action="store_true")


def build_viz_config(args: argparse.Namespace) -> VisualizationConfig:
    return VisualizationConfig(
        checkpoint_path=args.checkpoint,
        code_id=args.code_id,
        code_family=args.code_family,
        output_dir=args.output_dir,
        sample_source=args.sample_source,
        sample_path=args.sample_path,
        p=args.p,
        num_samples=args.num_samples,
        seed=args.seed,
        layer_selection=args.layer_selection,
        every_n=args.every_n,
        logical_evidence_mode=args.logical_evidence_mode,
        logical_probe_path=args.logical_probe,
        edge_probe_path=args.edge_probe,
        base_recovery_backend=args.base_recovery_backend,
        save_representative_recovery=not args.no_representative_recovery,
        save_edge_probe=not args.no_edge_probe,
        save_attribution=not args.no_attribution,
        attribution_method=args.attribution_method,
        save_directional_flow=not args.no_directional_flow,
        save_topk_messages=args.topk_messages,
        export_format=args.export_format,
        float_dtype=args.float_dtype,
        device=args.device,
        use_ema=not args.no_ema,
    )


def make_trace_main(argv: Optional[List[str]] = None) -> str:
    parser = argparse.ArgumentParser(description="Build a Cascade visualization trace bundle.")
    _add_common(parser)
    parser.add_argument("--sample-source", choices=["stim", "npz", "dataset", "manual"], default="dataset")
    parser.add_argument("--sample-path")
    parser.add_argument("--p", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layer-selection", choices=["all", "blocks", "every_n", "custom"], default="blocks")
    parser.add_argument("--every-n", type=int, default=1)
    parser.add_argument(
        "--logical-evidence-mode",
        choices=["final_head_on_each_layer", "posthoc_logical_probe", "native_auxiliary_heads", "final_only"],
        default="posthoc_logical_probe",
    )
    parser.add_argument("--logical-probe", default=None)
    parser.add_argument("--edge-probe", default=None)
    parser.add_argument("--base-recovery-backend", choices=["repo_baseline", "pymatching", "canonical_solver", "none"], default="repo_baseline")
    parser.add_argument("--no-representative-recovery", action="store_true")
    parser.add_argument("--no-edge-probe", action="store_true")
    parser.add_argument("--no-attribution", action="store_true")
    parser.add_argument("--attribution-method", choices=["grad_x_activation", "integrated_gradients", "none"], default="grad_x_activation")
    parser.add_argument("--no-directional-flow", action="store_true")
    parser.add_argument("--topk-messages", type=int, default=512)
    parser.add_argument("--export-format", choices=["npz", "zarr", "json_npz_bundle"], default="json_npz_bundle")
    parser.add_argument("--float-dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--render", action="store_true", help="Also render static PNG frames.")
    parser.add_argument(
        "--relay-json",
        action="store_true",
        help="Also write a browser-loadable JSON bundle (viewer_manifest.json + json/sample_*.json).",
    )
    parser.add_argument("--max-points", type=int, default=20000)
    args = parser.parse_args(argv)

    viz = build_viz_config(args)
    extractor = CascadeTraceExtractor(viz)

    if viz.logical_evidence_mode == "posthoc_logical_probe" and viz.logical_probe_path:
        from .probes import LogicalProbe

        extractor.attach_logical_probe(LogicalProbe.load(viz.logical_probe_path, extractor))
    if viz.edge_probe_path:
        from .edge_probe import EdgeProbe

        extractor.attach_edge_probe(EdgeProbe.load(viz.edge_probe_path, extractor))

    traces = extractor.extract()
    out = export_trace_bundle(traces, viz.output_dir, float_dtype=viz.float_dtype, use_zarr=(viz.export_format == "zarr"))
    print(f"Wrote trace bundle -> {out} ({len(traces)} sample(s), layers={traces[0].manifest['layer_indices']})")

    if args.render:
        from .render_static import render_bundle

        rendered = render_bundle(out, max_points=args.max_points)
        print(f"Rendered {len(rendered)} static frame(s) -> {out / 'static'}")

    if args.relay_json:
        from .viewer_manifest import write_relay_json_bundle

        write_relay_json_bundle(out)
        print(f"Wrote relay-compatible JSON bundle -> {out / 'web_index.json'}")
    return str(out)


def render_trace_main(argv: Optional[List[str]] = None) -> List[str]:
    parser = argparse.ArgumentParser(description="Render static PNG frames from a Cascade trace bundle.")
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-points", type=int, default=20000)
    args = parser.parse_args(argv)

    from .render_static import render_bundle

    rendered = render_bundle(args.bundle_dir, max_samples=args.max_samples, max_points=args.max_points)
    print(f"Rendered {len(rendered)} static frame(s) -> {Path(args.bundle_dir) / 'static'}")
    return rendered


def _parse_layers(value: Optional[str]):
    if value is None or value in ("blocks", "all"):
        return value or "blocks"
    return [int(part) for part in value.split(",") if part.strip() != ""]


def fit_logical_probes_main(argv: Optional[List[str]] = None) -> str:
    from .config import ProbeTrainingConfig
    from .probes import fit_logical_probes

    parser = argparse.ArgumentParser(description="Fit post-hoc diagnostic logical probes on frozen Cascade features.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--code-id", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--sample-source", choices=["stim", "dataset", "npz"], default="dataset")
    parser.add_argument("--num-train-samples", type=int, default=50000)
    parser.add_argument("--num-val-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--p", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", default="blocks", help="'blocks', 'all', or comma-separated layer indices.")
    parser.add_argument("--probe-model", choices=["linear", "two_layer_mlp"], default="linear")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args(argv)

    cfg = ProbeTrainingConfig(
        checkpoint_path=args.checkpoint,
        code_id=args.code_id,
        output_path=args.output_path,
        probe_type="logical",
        sample_source=args.sample_source,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        batch_size=args.batch_size,
        p=args.p,
        seed=args.seed,
        selected_layers=_parse_layers(args.layers),
        probe_model=args.probe_model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        early_stop_patience=args.early_stop_patience,
        device=args.device,
        use_ema=not args.no_ema,
    )
    probe = fit_logical_probes(cfg)
    metrics = probe.meta.get("val_metrics", {})
    summary = ", ".join(
        f"L{layer}: acc={m['val_block_acc']:.3f}" for layer, m in sorted(metrics.items())
    )
    print(f"Saved logical probe -> {args.output_path}\n  val block accuracy by layer: {summary}")
    return args.output_path


def fit_edge_probe_main(argv: Optional[List[str]] = None) -> str:
    from .config import ProbeTrainingConfig
    from .edge_probe import fit_edge_probes

    parser = argparse.ArgumentParser(description="Fit post-hoc diagnostic edge probes on frozen Cascade features.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--code-id", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--sample-source", choices=["stim", "dataset", "npz"], default="dataset")
    parser.add_argument("--num-train-samples", type=int, default=50000)
    parser.add_argument("--num-val-samples", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--p", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", default="blocks", help="'blocks', 'all', or comma-separated layer indices.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--edge-target", choices=["true_error", "representative_recovery"], default="representative_recovery")
    parser.add_argument("--base-recovery-backend", choices=["repo_baseline", "pymatching", "canonical_solver", "none"], default="repo_baseline")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args(argv)

    cfg = ProbeTrainingConfig(
        checkpoint_path=args.checkpoint,
        code_id=args.code_id,
        output_path=args.output_path,
        probe_type="edge",
        sample_source=args.sample_source,
        num_train_samples=args.num_train_samples,
        num_val_samples=args.num_val_samples,
        batch_size=args.batch_size,
        p=args.p,
        seed=args.seed,
        selected_layers=_parse_layers(args.layers),
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        early_stop_patience=args.early_stop_patience,
        device=args.device,
        use_ema=not args.no_ema,
        edge_target=args.edge_target,
        base_recovery_backend=args.base_recovery_backend,
    )
    probe = fit_edge_probes(cfg)
    metrics = probe.meta.get("val_metrics", {})
    summary = ", ".join(f"L{layer}: acc={m['val_edge_acc']:.3f}" for layer, m in sorted(metrics.items()))
    print(f"Saved edge probe -> {args.output_path}\n  val edge accuracy by layer: {summary}")
    return args.output_path

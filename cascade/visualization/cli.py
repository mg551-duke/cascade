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


def _family_label(payload: dict) -> str:
    """Human-readable code-family label for the viewer's code dropdown."""
    layout = payload.get("layout")
    d = payload.get("distance")
    n = payload.get("n_data")
    base = f"BB [[{n},12,{d}]]" if layout == "bb" else f"Surface code d={d}"
    if payload.get("noise_channel") == "depolarizing":
        base += " \u00b7 depolarizing"
    return base


def _assemble_belief_site(site_dir: Path, json_path: Path, payload: dict) -> None:
    """Copy the static belief-web frontend into ``site_dir`` and register the
    data file in ``data/manifest.json`` for the viewer's code + noise dropdowns.

    Each entry is keyed by ``(family, p)`` so the same code can appear at several
    physical error rates; the viewer groups by ``family`` for the code selector
    and exposes the available ``p`` values as a noise-rate selector.
    """
    import json
    import shutil

    frontend = Path(__file__).resolve().parent / "frontend" / "belief_web"
    site_dir.mkdir(parents=True, exist_ok=True)
    data_dir = site_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if frontend.is_dir():
        for name in ("index.html", "app.js", "styles.css"):
            src = frontend / name
            if src.is_file():
                shutil.copy2(src, site_dir / name)
    dest = data_dir / json_path.name
    if dest.resolve() != json_path.resolve():
        shutil.copy2(json_path, dest)
    manifest_path = data_dir / "manifest.json"
    manifest = {"codes": []}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            manifest = {"codes": []}
    p = float(payload.get("prior_error_rate") or 0.0)
    # Normalize: bit-flip payloads carry noise_channel=None (key present), so a
    # plain .get(..., "bitflip") would leak None into the family key.
    noise = payload.get("noise_channel") or "bitflip"
    family = f"{payload['code']}::{noise}"
    entry = {
        "id": f"{family}@p={p:.3f}",
        "family": family,
        "family_label": _family_label(payload),
        "layout": payload.get("layout"),
        "distance": payload.get("distance"),
        "noise_channel": noise,
        "p": p,
        "label": payload["label"],
        "file": json_path.name,
    }
    manifest["codes"] = [c for c in manifest.get("codes", []) if c.get("id") != entry["id"]] + [entry]
    # Stable ordering: surface before bb, bit-flip before depolarizing, then by
    # distance, then by p.
    def _sort_key(c):
        return (
            0 if c.get("layout") != "bb" else 1,
            1 if c.get("noise_channel") == "depolarizing" else 0,
            c.get("distance") or 0,
            c.get("p") or 0.0,
        )

    manifest["codes"] = sorted(manifest["codes"], key=_sort_key)
    manifest_path.write_text(json.dumps(manifest, indent=2))

    from .belief_site import stamp_site_assets

    stamp_site_assets(site_dir)


def build_belief_site_main(argv: Optional[List[str]] = None) -> str:
    """Build a relay-style "belief on the embedding" data file (and optional
    static site) animating the post-hoc edge-probe belief over network depth."""
    from .belief_site import build_belief_data, check_relay_schema, write_belief_data

    parser = argparse.ArgumentParser(
        description="Build a relay-style belief-on-embedding data file from a Cascade checkpoint + frozen edge probe."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--code-id", required=True)
    parser.add_argument("--edge-probe", required=True, help="Path to a frozen edge probe (cascade_fit_edge_probe.py).")
    parser.add_argument("--output", required=True, help="Output JSON path for the relay-schema payload.")
    parser.add_argument("--code-family", choices=["surface", "bb"], default="surface")
    parser.add_argument(
        "--noise-channel",
        choices=["bitflip", "depolarizing"],
        default="bitflip",
        help="Code-capacity error channel. 'depolarizing' (BB only) samples X/Y/Z "
        "and decodes the basis-detectable component, with per-qubit Pauli overlays.",
    )
    parser.add_argument("--p", type=float, default=None)
    parser.add_argument("--num-samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--site-dir", default=None, help="If set, assemble a static viewer site here (frontend + data/).")
    args = parser.parse_args(argv)

    payload = build_belief_data(
        checkpoint_path=args.checkpoint,
        code_id=args.code_id,
        edge_probe_path=args.edge_probe,
        code_family=args.code_family,
        p=args.p,
        num_samples=args.num_samples,
        seed=args.seed,
        device=args.device,
        use_ema=not args.no_ema,
        noise_channel=args.noise_channel,
    )
    check_relay_schema(payload)
    out_path = write_belief_data(payload, args.output)
    n_succ = sum(1 for e in payload["experiments"] if e["outcome"] == "success")
    n_exp = len(payload["experiments"])
    print(
        f"Wrote belief site data -> {out_path}\n"
        f"  code={payload['code']} layout={payload['layout']} n_data={payload['n_data']} "
        f"depth-frames={payload['max_iter'] + 1} experiments={n_exp} (success={n_succ})"
    )
    if args.site_dir:
        _assemble_belief_site(Path(args.site_dir), Path(out_path), payload)
        print(f"  assembled static viewer -> {args.site_dir}")
    return str(out_path)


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

"""Static matplotlib rendering of Cascade trace bundles.

Renders the honest visual story per sample:

- **Detection events** (input syndrome) on the code layout.
- **Feature activity** (``node_energy``) per residual layer -- learned features,
  not physical probabilities.
- **Logical evidence** vs depth (when layer-wise logical evidence is present).

Colour maps live only here; the exported data carries no colours. All panel
titles pass through :func:`assert_no_forbidden_labels` so a render can never
mislabel hidden activations as physical quantities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .schema import SEMANTIC_LABELS, assert_no_forbidden_labels  # noqa: E402

_CAVEAT = (
    "Hidden features are learned representations (not BP messages, LLRs, or physical "
    "error probabilities). Recovery overlays, when shown, are representative recoveries."
)


def _planar_xyt(geometry: dict):
    # Prefer precomputed unwrapped plotting coords (BB torus planes) when present.
    plot = geometry.get("node_plot_xy")
    if plot:
        arr = np.asarray(plot, dtype=float)
        t = np.asarray(geometry.get("node_round", np.zeros(arr.shape[0])), dtype=float)
        return arr[:, 0], arr[:, 1], t
    coords = np.asarray(geometry.get("detector_coords", []), dtype=float)
    if coords.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    if coords.shape[1] >= 4:  # BB: (t, plane, x, y) -> offset planes along x
        t = coords[:, 0]
        x = coords[:, 2] + coords[:, 1] * (coords[:, 2].max() + 2.0)
        y = coords[:, 3]
        return x, y, t
    t = coords[:, 0]
    return coords[:, 1], coords[:, 2], t


def _round_slice(t: np.ndarray, target_round: Optional[float]) -> np.ndarray:
    if t.size == 0 or target_round is None:
        return np.ones(t.shape[0], dtype=bool)
    return np.isclose(t, target_round)


def render_sample(
    geometry: dict,
    arrays: dict,
    manifest: dict,
    out_dir: str | Path,
    sample_id: str,
    *,
    max_points: int = 20000,
) -> List[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []

    x, y, t = _planar_xyt(geometry)
    if x.size == 0:
        return paths
    rounds = np.unique(t)
    target_round = rounds[0] if rounds.size else None
    mask = _round_slice(t, target_round)

    layer_indices = np.asarray(arrays.get("layer_indices", []), dtype=int).tolist()
    energy = arrays.get("node_energy_by_layer")
    syndrome = np.asarray(arrays.get("syndrome", np.zeros(x.shape[0])), dtype=float)
    logical_probs = arrays.get("logical_probs_by_layer")
    family_label = manifest.get("code_family", "surface")

    paths.append(
        _render_feature_activity(
            x[mask], y[mask], syndrome[mask] if syndrome.shape[0] == x.shape[0] else None,
            None if energy is None else np.asarray(energy)[:, mask],
            layer_indices, manifest, out_dir, sample_id, family_label,
        )
    )
    if logical_probs is not None:
        paths.append(
            _render_logical_evidence(
                np.asarray(logical_probs), layer_indices,
                arrays.get("logical_entropy_by_layer"), out_dir, sample_id,
            )
        )
    return [p for p in paths if p]


def _render_feature_activity(
    x, y, syndrome, energy, layer_indices, manifest, out_dir, sample_id, family_label
) -> str:
    panels: List[tuple] = [("Detection events", None, syndrome, True)]
    if energy is not None:
        for li, layer in enumerate(layer_indices):
            panels.append((f"Feature activity - layer {layer}", energy[li], syndrome, False))

    n = len(panels)
    cols = min(n, 5)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    layout_note = "torus planes (unwrapped)" if family_label == "bb" else "code layout"
    for idx in range(rows * cols):
        ax = axes[idx // cols][idx % cols]
        if idx >= n:
            ax.axis("off")
            continue
        title, values, synd, is_syndrome = panels[idx]
        assert_no_forbidden_labels(title)
        if is_syndrome or values is None:
            colors = synd if synd is not None else np.zeros(x.shape[0])
            sc = ax.scatter(x, y, c=colors, cmap="Reds", s=70, edgecolors="black", linewidths=0.4, vmin=0, vmax=1)
        else:
            sc = ax.scatter(x, y, c=values, cmap="viridis", s=70, edgecolors="none")
            if synd is not None:
                fired = synd > 0.5
                ax.scatter(x[fired], y[fired], facecolors="none", edgecolors="red", s=130, linewidths=1.3)
            fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    code_id = manifest.get("code_id", "")
    fig.suptitle(f"Cascade trace - {code_id} ({layout_note})  |  {sample_id}", fontsize=11)
    fig.text(0.5, 0.005, _CAVEAT, ha="center", fontsize=7, color="dimgray", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    path = Path(out_dir) / f"{sample_id}_feature_activity.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def _render_logical_evidence(logical_probs, layer_indices, entropy, out_dir, sample_id) -> str:
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    num_obs = logical_probs.shape[1]
    for o in range(num_obs):
        ax.plot(layer_indices, logical_probs[:, o], marker="o", label=f"obs {o}")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("residual layer (depth)")
    ax.set_ylabel(SEMANTIC_LABELS["logical_probs"])
    ax.set_ylim(-0.02, 1.02)
    title = "Logical evidence vs depth"
    assert_no_forbidden_labels(title, SEMANTIC_LABELS["logical_probs"])
    ax.set_title(title)
    if num_obs <= 8:
        ax.legend(fontsize=7, loc="best")
    if entropy is not None:
        ax2 = ax.twinx()
        ax2.plot(layer_indices, np.asarray(entropy), color="crimson", ls=":", marker="x", label="entropy")
        ax2.set_ylabel("logical entropy (nats)", color="crimson")
        ax2.tick_params(axis="y", labelcolor="crimson")
    fig.tight_layout()
    path = Path(out_dir) / f"{sample_id}_logical_evidence.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)


def render_bundle(bundle_dir: str | Path, *, max_samples: Optional[int] = None, max_points: int = 20000) -> List[str]:
    from .export import load_trace_bundle

    bundle = load_trace_bundle(bundle_dir)
    static_dir = Path(bundle_dir) / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    manifest = bundle["manifest"]
    geometry = bundle["geometry"]
    rendered: List[str] = []
    samples = bundle["viewer_index"]["samples"]
    if max_samples is not None:
        samples = samples[:max_samples]
    for entry, arrays in zip(samples, bundle["samples"]):
        rendered += render_sample(
            geometry, arrays, manifest, static_dir, entry["sample_id"], max_points=max_points
        )
    _write_html_index(bundle_dir, manifest, rendered)
    return rendered


def _write_html_index(bundle_dir: str | Path, manifest: dict, png_paths: List[str]) -> str:
    bundle_dir = Path(bundle_dir)
    items = "\n".join(
        f'<figure><img src="static/{Path(p).name}" style="max-width:100%"/></figure>' for p in png_paths
    )
    warnings = "".join(f"<li>{w}</li>" for w in manifest.get("semantic_warnings", []))
    html = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Cascade trace - {manifest.get('code_id','')}</title>
<style>body{{font-family:system-ui,Arial,sans-serif;margin:24px;background:#0f1117;color:#e6e6e6}}
figure{{margin:18px 0;background:#fff;padding:8px;border-radius:8px}}
.caveats{{background:#241c00;border:1px solid #6b5800;padding:12px;border-radius:8px}}</style></head>
<body><h1>Cascade decoder trace - {manifest.get('code_id','')}</h1>
<p>Logical evidence mode: <b>{manifest.get('logical_evidence_label','')}</b></p>
<div class="caveats"><b>Interpretation</b><ul>{warnings}</ul></div>
{items}
</body></html>"""
    path = bundle_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return str(path)

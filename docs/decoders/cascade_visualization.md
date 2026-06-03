# Cascade Decoder Visualization

A faithful, semantically-honest visualization stack for a trained Cascade
decoder. It shows how the network turns local syndrome **detection events** into
a global **logical decision**, layer by layer.

The canonical implementation lives in `cascade.visualization`; it is re-exported
through the `qldpc_bench.decoders.cascade_visualization` compatibility shim.

## Critical interpretation rule

Cascade hidden features are **learned representations**. They are **not** belief
propagation messages, **not** LLRs, and **not** bitwise/qubit marginals. Internal
activations are never labelled as physical error probabilities unless they come
from an explicitly trained diagnostic probe. The native decoder output is the
predicted logical observable flip:

```text
detector bits  ->  predicted logical observable flips (lambda_hat)
```

A displayed correction chain, when shown, is only a **representative recovery**
derived from a base recovery plus the predicted logical class:

```text
r_vis(s) = r_base(s) XOR L(lambda_hat)
```

These rules are enforced in code: `assert_no_forbidden_labels` rejects any panel
title or note containing a forbidden physical label, and the exporter runs every
viewer-manifest label through it.

## What each field means

| Field | Panel label | What it IS | What it is NOT |
|-------|-------------|------------|----------------|
| `syndrome` | Detection events | Input detector bits | — |
| `node_energy` | Feature activity | Calibrated \|\|h\|\| per node | a probability |
| `node_delta_energy` | Feature change | Per-layer change in feature magnitude | a physical flow |
| `node_pca3` | Feature embedding | 3D PCA of features -> RGB | a physical quantity |
| `top_messages` | Directional feature flow | Top geometry-conv feature contributions | BP messages |
| `logical_probs` | Logical probability | Sigmoid of logical evidence vs depth | a per-qubit marginal |
| `edge_probe_prob` | Diagnostic edge probe | Post-hoc probe estimate per data qubit | a native readout |
| `soft_residual_defect_prob` | Residual defects | Probe-implied unsatisfied-check probability | a measured syndrome |
| `node_attribution` | Decision attribution | Saliency of lambda_hat w.r.t. each node | a causal certainty |
| `representative_recovery_final` | Representative recovery | `r_base XOR L(lambda_hat)` | the network's raw output |
| `true_error` | True simulated error | Ground-truth Pauli (sim only) | available at deploy time |

## Trace bundle layout

`export_trace_bundle` writes a self-contained, frontend-ready directory:

```text
trace_bundle/
  manifest.json          # provenance, layer indices, available/missing fields, semantic warnings
  geometry.json          # node + data-qubit coordinates (surface planar / BB torus planes)
  viewer_index.json      # per-sample summary (predicted/true observables, confidence)
  viewer_manifest.json   # relay-compatible: ordered panels, honest labels, color scales
  sample_0000.npz        # per-sample arrays (float16 by default)
  ...
  static/                # optional PNG frames from render_static
```

With `--relay-json` (or `write_relay_json_bundle`) it additionally writes a
browser-loadable mirror (npz cannot be `fetch`-ed in a browser):

```text
  web_index.json         # sample list + json paths
  json/sample_0000.json  # per-sample arrays as JSON (rounded floats, no NaN)
```

Per-sample arrays use the `*_by_layer` convention (one row per selected layer),
e.g. `node_energy_by_layer`, `logical_probs_by_layer`, `node_attribution_by_layer`.

## Geometry: surface vs BB

- **Surface** codes export a planar embedding (`surface_metadata.layout =
  "planar"` for code capacity): detector/data-qubit coordinates on the rotated
  lattice.
- **BB / Gross** codes live on a torus. Geometry is exported as **unwrapped torus
  planes** (`bb_metadata.layout = "unwrapped_torus_planes"`): two `ell x m` check
  panels (`H_Z`, `H_X`), two data half-panels, `seam_wrap` metadata, plus the
  Tanner `check_to_data_edges` and `check_to_check_offsets`. Views are always
  labelled as unwrapped torus planes, never "planar".

## Diagnostic probes (post-hoc)

Probes are small classifiers trained on **frozen** features. They are explicitly
labelled as diagnostic and never replace the native readout.

- **Logical probe** (`probes.py`): per-layer linear/MLP head predicting the
  logical class from pooled features. Drives `logical_evidence_mode =
  posthoc_logical_probe`. On `surface_d5` the block accuracy rises with depth
  (L0 0.70 -> L5 0.91), visualizing the logical decision crystallizing.
- **Edge probe** (`edge_probe.py`): per-data-qubit head predicting whether a
  qubit carries an error (or is in a canonical recovery). Feeds the **soft
  residual defect** map `q[c] = (1 - prod_{q in N(c)}(1 - 2 p_q))/2` and
  `|s - q|`. On `surface_d5` per-layer edge accuracy is ~0.92.

```bash
python scripts/cascade_fit_logical_probes.py \
  --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
  --code-id surface_rotated_d5 --output-path runs/viz/probes/surface_d5_logical.pt \
  --p 0.08 --num-train-samples 40000 --max-steps 1500 --layers blocks

python scripts/cascade_fit_edge_probe.py \
  --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
  --code-id surface_rotated_d5 --output-path runs/viz/probes/surface_d5_edge.pt \
  --p 0.08 --edge-target true_error --num-train-samples 40000 --max-steps 1500 --layers blocks
```

## Representative recovery

`representative_recovery.py` builds an honest correction overlay. A base recovery
`r_base` is produced by a configurable backend, then corrected into the predicted
logical class:

```text
r_vis = r_base XOR L(lambda_hat),   validated by  H r_vis = s  and  L r_vis = lambda_hat
```

Backends (`--base-recovery-backend`): `repo_baseline` (BP-OSD / repo decoder),
`pymatching` (surface MWPM), `canonical_solver` (GF(2) particular solution), or
`none`. The overlay is only emitted when it satisfies both the syndrome and the
predicted logical class.

## Decision attribution

`attribution.py` computes the saliency of the logical decision w.r.t. each node's
features. Methods (`--attribution-method`): `grad_x_activation` (gradient times
activation) and `integrated_gradients`. Extraction re-enables autograd inside the
otherwise no-grad trace pass.

## CLI

```bash
# Build a full bundle (probes + recovery + attribution), render PNGs, emit relay JSON.
python scripts/cascade_make_trace.py \
  --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
  --code-id surface_rotated_d5 --code-family surface \
  --output-dir runs/viz/surface_d5 \
  --num-samples 8 --p 0.08 \
  --logical-evidence-mode posthoc_logical_probe \
  --logical-probe runs/viz/probes/surface_d5_logical.pt \
  --edge-probe runs/viz/probes/surface_d5_edge.pt \
  --base-recovery-backend pymatching \
  --attribution-method grad_x_activation \
  --render --relay-json

# Re-render an existing bundle.
python scripts/cascade_render_trace.py --bundle-dir runs/viz/surface_d5
```

BB example (torus planes; no directional flow, GF(2) recovery):

```bash
python scripts/cascade_make_trace.py \
  --checkpoint runs/codecap/bb72/checkpoint_last.pt \
  --code-id bb72 --code-family bb --output-dir runs/viz/bb72 \
  --num-samples 6 --p 0.05 --no-edge-probe --no-directional-flow \
  --base-recovery-backend canonical_solver --render --relay-json
```

## Frontend component

`cascade/visualization/frontend/CascadeTraceViewer.tsx` is a self-contained,
dependency-light (React only) viewer that consumes the relay JSON bundle
(`viewer_manifest.json` + `web_index.json` + `geometry.json` + `json/`). It is
shipped as source for the relay docs viewer; this Python repo has no Node
toolchain, so editor type errors for `react`/JSX are expected until the file is
placed in a React + TypeScript project. See `frontend/README.md`.

It renders the geometry scatter (planar or unwrapped torus planes) colored by the
selected per-layer field, a depth slider, an available-fields panel selector, and
the logical-probability-vs-depth sub-chart. Panel titles come verbatim from the
manifest; the component never invents physical labels.

## Decoder accuracy context (code capacity)

The visualization targets are trained code-capacity decoders (`runs/codecap/`):

- **Surface** (`d3,d5,d7,d9`, z-memory, `data_depolarizing`): Cascade **matches
  MWPM** across `p in [0.04, 0.11]`. Example block error at `p=0.08`: `d9`
  Cascade `0.0638` vs MWPM `0.0667`. The threshold crossing is visible near
  `p ~ 0.10-0.11`.
- **BB / Gross** (`bb72`, `bb144_gross`, `k=12`): Cascade currently
  **underperforms BP-OSD** at code capacity (e.g. `bb72` `p=0.08` block error
  `0.87` vs BP-OSD `0.46`). The BB checkpoints are still valid for exercising the
  torus viewer, but their accuracy is reported honestly as a limitation.

## Tests

```bash
python -m pytest tests/decoders/cascade_visualization/ -q
```

Covers schema/label guards, metrics, hooks, trace extraction, export round-trips,
directional flow, logical + edge probes, representative recovery, attribution,
the BB torus geometry/trace, and the viewer manifest / relay JSON bundle.

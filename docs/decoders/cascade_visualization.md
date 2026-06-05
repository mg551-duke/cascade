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

## Relay-style "belief on the embedding" web viewer

A second, self-contained viewer animates a **frozen edge probe's per-qubit belief
across network depth**, rendered on the code embedding exactly like relay animates
BP marginals across iterations. It reuses relay's JSON schema so the lattice
rendering, diverging colormap, and depth slider carry over unchanged.

`cascade/visualization/belief_site.py` builds the payload; the static D3 viewer
lives in `cascade/visualization/frontend/belief_web/` (`index.html`, `app.js`,
`styles.css`). No Cascade weights are trained or modified — only a small frozen
diagnostic probe is read.

The viewer offers a depth slider + play/step, a **code dropdown** across all
families (surface `d3-d9`, BB `[[72,12,6]]`/`[[144,12,12]]`, and their
depolarizing variants), a **noise-rate (`p`) dropdown** within each family, a
success/failure sample filter with prev/next (and arrow-key) navigation, an honest
per-sample narration line, hover-to-trace per-qubit belief vs depth, a
threshold-free **belief-separation (clean - error) vs depth** chart, a marker
legend (X/Z checks, true-error rings, logical representative; plus X/Y/Z Pauli
rings under depolarizing), and toggles for the syndrome and true-error overlays.

**Honest semantics (enforced in the payload + viewer panel):**

- **Depth is not iteration.** The animation axis is a single feedforward sweep
  (`axis_label = "network depth"`), not an iterative fixed point; values need not
  converge monotonically.
- **The probe is not the decoder's belief.** Per-qubit values are a post-hoc
  diagnostic readout on frozen features; the native Cascade output is the
  predicted logical-observable flips.
- **Belief -> color.** `belief_to_llr` maps `q = P(error)` to
  `LLR = log((1-q)/q)` (error/correction-likely -> negative -> red; clean ->
  positive -> blue), matching relay's sign convention. `color_domain` is an
  adaptive symmetric percentile so the (genuine) separation renders crisply.
- **Two probe targets, two honest readings** (driven by the probe's `edge_target`):
  - `representative_recovery` -> "belief about the decoder's correction support"
    (legend `correction-likely`). Localizes sharply and **sharpens with depth**;
    this is the recommended target for a relay-like "homing in" animation.
    Black rings mark the actual injected error, which may differ by a stabilizer.
  - `true_error` -> "belief about the actually injected error" (legend
    `error-likely`). Stays soft under syndrome degeneracy (can sit below 0.5 even
    for genuine error qubits) — honest, but visually muted.
- **Code families.** Surface codes render on the planar rotated lattice; BB codes
  render on the `(2l) x (2m)` **checkerboard torus** (L/R data shells, interleaved
  X/Z checks, wrap-around Tanner edges) built from the checkpoint's own `H_X`/`H_Z`.
- **Depolarizing (XYZ) is honest about basis.** With `--noise-channel
  depolarizing` (BB only) each qubit is `I` or `X/Y/Z` (each `p/3`). A single-basis
  decoder detects only one component, so the viewer decodes the **Z-component**
  (effective bit-flip rate `2p/3`) and overlays the per-qubit Pauli: Z (decoded),
  Y (correlated, decoded here), X (invisible to this basis). The narration reports
  the X/Y/Z split; `detectable_paulis` records the decoded set.
- **Belief separation (inferred).** A threshold-free diagnostic: mean probe LLR on
  true-clean minus true-error qubits vs depth. It grows as the probe sharpens and
  goes near-zero/negative when it cannot localize — frequently tracking the
  per-sample logical outcome (and robust across surface's all-positive LLR and BB).

### Build + serve

```bash
# 1. Fit a frozen edge probe (recommended target: representative_recovery).
python scripts/cascade_fit_edge_probe.py \
  --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
  --code-id surface_rotated_d5 \
  --output-path runs/viz/probes/surface_d5_edge_rep.pt \
  --edge-target representative_recovery --p 0.10

# 2. Build the relay-schema payload + assemble the static site (per code).
python scripts/cascade_build_belief_site.py \
  --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
  --code-id surface_rotated_d5 \
  --edge-probe runs/viz/probes/surface_d5_edge_rep.pt \
  --output runs/viz/belief/data/surface_d5.json \
  --site-dir runs/viz/belief --p 0.10 --num-samples 48

# 3. Serve (the viewer reads data/manifest.json for its code dropdown).
python -m http.server 8077 --directory runs/viz/belief
```

Re-running step 2 registers each `(family, p)` in `data/manifest.json` (the
`family` key includes the noise channel), so the same code appears at several error
rates and under both channels; the dropdowns switch across them. Both
`--code-family surface` and `--code-family bb` are supported. BB + depolarizing:

```bash
# BB bit-flip (checkerboard torus); BB uses the bposd base-recovery backend.
python scripts/cascade_fit_edge_probe.py \
  --checkpoint runs/codecap/bb72/checkpoint_last.pt --code-id bb72 \
  --output-path runs/viz/probes/bb72_edge_rep.pt \
  --edge-target representative_recovery --base-recovery-backend repo_baseline --p 0.05
python scripts/cascade_build_belief_site.py \
  --checkpoint runs/codecap/bb72/checkpoint_last.pt --code-id bb72 --code-family bb \
  --edge-probe runs/viz/probes/bb72_edge_rep.pt \
  --output runs/viz/belief/data/bb72_p050.json \
  --site-dir runs/viz/belief --p 0.05 --num-samples 64

# BB depolarizing (XYZ overlays); reuse the probe whose 2p/3 rate matches.
python scripts/cascade_build_belief_site.py \
  --checkpoint runs/codecap/bb72/checkpoint_last.pt --code-id bb72 --code-family bb \
  --noise-channel depolarizing --edge-probe runs/viz/probes/bb72_edge_rep.pt \
  --output runs/viz/belief/data/bb72_dep_p080.json \
  --site-dir runs/viz/belief --p 0.08 --num-samples 64
```

The bundled site ships **32 scenarios** (8 code/noise families x 4 error rates).

### Payload schema (additions over relay)

Beyond relay's required keys (`data_qubits`, `x_stabilizers`/`z_stabilizers` with
`data_qubits` membership, `logical_x_support`/`logical_z_support`, `experiments[].
{syndrome,support_bits,decoder_runs}`, `max_iter`), the belief payload adds:
`axis_label`, `value_label`, `legend_low`/`legend_high`, `edge_target`,
`color_domain`, `syndrome_basis`, `is_cascade`, `edge_probe_val_metrics`,
`semantic_warnings`, `noise_channel`, and (depolarizing only) `detectable_paulis`.
BB payloads also add `layout="bb"`, `lattice_l`, `lattice_m`, per-qubit `block`
(`L`/`R`), and `embedding_edges` (checkerboard-torus Tanner edges with `wrap`/`long`
flags); depolarizing experiments add `pauli_support` (`{x,y,z}` data-qubit index
lists). Each `decoder_runs.cascade_probe[0].posterior_trace` is shape
`(max_iter+1, n_data)` of LLR values. `check_relay_schema` validates these.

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
the BB torus geometry/trace, the viewer manifest / relay JSON bundle, and the
belief-site builder (`test_belief_site.py`: LLR conversion, logical-support
extraction, target-aware honest labels, end-to-end relay-schema parity +
depth/qubit shapes on a tiny surface-d3 checkpoint, BB checkerboard-torus
geometry + `embedding_edges`, depolarizing X/Y/Z `pauli_support` partition vs the
decoded `support_bits`, and `(family, p)` manifest grouping with `noise_channel`
normalization).

# Cascade trace viewer (frontend)

`CascadeTraceViewer.tsx` is a **self-contained, unwired** React component for
exploring Cascade decoder trace bundles in the browser (e.g. dropped into the
relay docs viewer). It is shipped as source only — this repository is a Python
project and intentionally has **no** Node/React toolchain, so your editor will
report `Cannot find module 'react'` / missing `JSX.IntrinsicElements`. Those
errors disappear once the file is placed in a React + TypeScript project.

## Requirements (in the host frontend project)

- `react` >= 17 and `@types/react`
- A bundler/TS setup with `"jsx": "react-jsx"` (or `"react"`)
- No other runtime dependencies (color scales and the logical-evidence chart are
  implemented inline; no `d3` import is required)

## Producing a bundle the viewer can load

The component consumes the **relay-compatible JSON bundle** (npz cannot be
`fetch`-ed in a browser). Generate it from a trained checkpoint:

```bash
python scripts/cascade_make_trace.py \
  --checkpoint runs/codecap/surface_d5/checkpoint_last.pt \
  --code-id surface_rotated_d5 --code-family surface \
  --output-dir runs/viz/surface_d5 \
  --num-samples 8 --p 0.08 --relay-json
```

Or convert an existing bundle in Python:

```python
from cascade.visualization.viewer_manifest import write_relay_json_bundle
write_relay_json_bundle("runs/viz/surface_d5")
```

This writes, alongside the npz bundle:

```
viewer_manifest.json    # ordered panels, honest labels, color scales, availability
web_index.json          # sample list + json paths
json/sample_XXXX.json   # per-sample arrays (browser-loadable)
geometry.json           # node / data-qubit coordinates (already present)
```

## Usage

```tsx
import CascadeTraceViewer from "./CascadeTraceViewer";

export default function Demo() {
  // bundleBaseUrl is the directory served statically (must contain
  // viewer_manifest.json, web_index.json, geometry.json, json/).
  return <CascadeTraceViewer bundleBaseUrl="/traces/surface_d5" />;
}
```

## Semantic-honesty contract

The viewer renders panel titles **verbatim** from `viewer_manifest.json` and
never invents physical labels. Hidden features are learned representations — not
BP messages, LLRs, or physical error probabilities. A correction overlay is only
a *representative recovery* `r_base XOR L(lambda_hat)`, never "the network's
output". The Python exporter enforces this with a forbidden-label guard; keep the
manifest as the single source of truth for labels.

## What it shows

- **Geometry scatter** of detector nodes (surface: planar; BB: unwrapped torus
  planes) colored by the selected per-layer field, with fired detectors ringed.
- **Depth slider** to scrub `*_by_layer` fields across residual blocks.
- **Panel selector** limited to fields that are actually available in the bundle.
- **Logical probability vs depth** sub-chart with the active-layer marker.
- **Data-qubit panels** (edge probe, residual recovery, true error) plotted on
  data-qubit coordinates.

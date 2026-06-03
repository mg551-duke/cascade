/**
 * CascadeTraceViewer — interactive viewer for Cascade decoder trace bundles.
 *
 * This is a self-contained, dependency-light React component (only React is
 * required) intended to be dropped into the relay docs viewer or any static
 * site. It consumes the *relay-compatible JSON bundle* produced by
 * `cascade.visualization.viewer_manifest.write_relay_json_bundle`:
 *
 *     <bundleBaseUrl>/web_index.json          (sample list + paths)
 *     <bundleBaseUrl>/viewer_manifest.json    (panels, honest labels, scales)
 *     <bundleBaseUrl>/geometry.json           (node / data-qubit coordinates)
 *     <bundleBaseUrl>/json/sample_XXXX.json   (per-sample arrays)
 *
 * Semantic-honesty contract (enforced by the Python exporter, mirrored here):
 *   Hidden features are LEARNED REPRESENTATIONS — never BP messages, LLRs, or
 *   physical error probabilities. Panel titles come verbatim from the manifest;
 *   this component never invents physical labels. A recovery overlay is only a
 *   *representative recovery* (r_base XOR L(lambda_hat)).
 *
 * It is intentionally "unwired": import it and pass a `bundleBaseUrl`.
 */
import React, { useEffect, useMemo, useState } from "react";

// ----------------------------- types ------------------------------------- //
interface Panel {
  id: string;
  field: string;
  label: string;
  kind: string;
  domain: "detector_node" | "data_qubit" | "global";
  color_scale: string;
  diverging: boolean;
  available: boolean;
  semantic_note: string;
}
interface ViewerManifest {
  code: { id: string; family: string; layout: string; node_count: number };
  layers: { index: number; name: string }[];
  panels: Panel[];
  logical_evidence_label: string;
  semantic: { warnings: string[]; forbidden_label_guard: boolean };
}
interface WebIndexSample {
  sample_id: string;
  json_path: string;
  final_confidence?: number;
  true_observables?: number[] | null;
  final_predicted_observables?: number[];
}
interface WebIndex {
  samples: WebIndexSample[];
}
type Geometry = Record<string, any>;
type SampleArrays = Record<string, any>;

// --------------------------- color scales -------------------------------- //
// Compact perceptual approximations so the component needs no d3 dependency.
const VIRIDIS: [number, number, number][] = [
  [68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142],
  [38, 130, 142], [31, 158, 137], [53, 183, 121], [110, 206, 88],
  [181, 222, 43], [253, 231, 37],
];
const MAGMA: [number, number, number][] = [
  [0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99],
  [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 253, 191],
];
function rampColor(ramp: [number, number, number][], t: number): string {
  const x = Math.max(0, Math.min(1, t)) * (ramp.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  const a = ramp[i];
  const b = ramp[Math.min(ramp.length - 1, i + 1)];
  const c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
function divergingRdBu(t: number): string {
  // t in [-1, 1]: blue (neg) -> white -> red (pos)
  const x = Math.max(-1, Math.min(1, t));
  if (x < 0) {
    const f = 1 + x; // 0..1
    return `rgb(${Math.round(33 + (247 - 33) * f)},${Math.round(102 + (247 - 102) * f)},${Math.round(172 + (247 - 172) * f)})`;
  }
  const f = 1 - x;
  return `rgb(${Math.round(178 + (247 - 178) * f)},${Math.round(24 + (247 - 24) * f)},${Math.round(43 + (247 - 43) * f)})`;
}
function singleHue(t: number, hue: [number, number, number]): string {
  const f = Math.max(0, Math.min(1, t));
  const c = hue.map((v) => Math.round(255 - (255 - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
function colorFor(scale: string, value: number, lo: number, hi: number, diverging: boolean): string {
  if (value == null || Number.isNaN(value)) return "#444";
  if (diverging) {
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    return divergingRdBu(value / m);
  }
  const t = hi > lo ? (value - lo) / (hi - lo) : 0;
  switch (scale) {
    case "viridis": return rampColor(VIRIDIS, t);
    case "magma": return rampColor(MAGMA, t);
    case "reds": return singleHue(t, [255, 30, 20]);
    case "oranges": return singleHue(t, [255, 120, 0]);
    case "purples": return singleHue(t, [120, 30, 200]);
    case "greens": return singleHue(t, [20, 160, 60]);
    case "blues": return singleHue(t, [30, 90, 220]);
    default: return rampColor(VIRIDIS, t);
  }
}

// ------------------------- coordinate helpers ----------------------------- //
function nodeCoords(geometry: Geometry): [number, number][] {
  if (Array.isArray(geometry.node_plot_xy) && geometry.node_plot_xy.length) {
    return geometry.node_plot_xy.map((p: number[]) => [p[0], p[1]]);
  }
  const coords: number[][] = geometry.detector_coords || [];
  if (!coords.length) return [];
  if (coords[0].length >= 4) {
    // BB fallback: (t, plane, x, y) -> offset planes along x.
    const maxX = Math.max(...coords.map((c) => c[2]));
    return coords.map((c) => [c[3], c[2] + c[1] * (maxX + 2)]);
  }
  return coords.map((c) => [c[1], c[2]]); // (t, x, y) -> (x, y)
}

function dataCoords(geometry: Geometry): [number, number][] {
  const bb = geometry.bb_metadata;
  if (bb && Array.isArray(bb.data_plot_xy)) return bb.data_plot_xy.map((p: number[]) => [p[0], p[1]]);
  const surf = geometry.surface_metadata;
  if (surf && Array.isArray(surf.data_coords)) return surf.data_coords.map((p: number[]) => [p[0], p[1]]);
  if (surf && surf.data_qubit_coords) {
    return Object.keys(surf.data_qubit_coords)
      .sort((a, b) => Number(a) - Number(b))
      .map((k) => surf.data_qubit_coords[k] as [number, number]);
  }
  return [];
}

function layerValues(arrays: SampleArrays, field: string, layerIdx: number): number[] | null {
  const data = arrays[field];
  if (data == null) return null;
  if (field.endsWith("_by_layer")) return Array.isArray(data[layerIdx]) ? data[layerIdx] : null;
  return Array.isArray(data) ? data : null;
}

function finiteExtent(values: (number | null)[]): [number, number] {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) {
    if (v == null || Number.isNaN(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!Number.isFinite(lo)) return [0, 1];
  return [lo, hi];
}

async function fetchJSON<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`);
  return (await res.json()) as T;
}

// ------------------------------ component --------------------------------- //
export interface CascadeTraceViewerProps {
  bundleBaseUrl: string;
  width?: number;
  height?: number;
}

export const CascadeTraceViewer: React.FC<CascadeTraceViewerProps> = ({
  bundleBaseUrl,
  width = 640,
  height = 520,
}) => {
  const base = bundleBaseUrl.replace(/\/$/, "");
  const [manifest, setManifest] = useState<ViewerManifest | null>(null);
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [webIndex, setWebIndex] = useState<WebIndex | null>(null);
  const [sampleIdx, setSampleIdx] = useState(0);
  const [layerIdx, setLayerIdx] = useState(0);
  const [panelId, setPanelId] = useState<string>("feature_activity");
  const [arrays, setArrays] = useState<SampleArrays | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Load the static bundle metadata once.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [m, g, w] = await Promise.all([
          fetchJSON<ViewerManifest>(`${base}/viewer_manifest.json`),
          fetchJSON<Geometry>(`${base}/geometry.json`),
          fetchJSON<WebIndex>(`${base}/web_index.json`),
        ]);
        if (cancelled) return;
        setManifest(m);
        setGeometry(g);
        setWebIndex(w);
        const firstAvail = m.panels.find((p) => p.available && p.domain !== "global");
        if (firstAvail) setPanelId(firstAvail.id);
      } catch (e: any) {
        if (!cancelled) setError(String(e));
      }
    })();
    return () => { cancelled = true; };
  }, [base]);

  // Load the selected sample's arrays.
  useEffect(() => {
    if (!webIndex) return;
    let cancelled = false;
    const entry = webIndex.samples[sampleIdx];
    if (!entry) return;
    fetchJSON<SampleArrays>(`${base}/${entry.json_path}`)
      .then((a) => { if (!cancelled) setArrays(a); })
      .catch((e) => { if (!cancelled) setError(String(e)); });
    return () => { cancelled = true; };
  }, [webIndex, sampleIdx, base]);

  const panel = useMemo(
    () => manifest?.panels.find((p) => p.id === panelId) ?? null,
    [manifest, panelId],
  );

  if (error) return <div style={S.error}>CascadeTraceViewer error: {error}</div>;
  if (!manifest || !geometry || !webIndex || !arrays) return <div style={S.loading}>Loading Cascade trace…</div>;

  const layers = manifest.layers;
  const layer = layers[Math.min(layerIdx, layers.length - 1)];
  const isData = panel?.domain === "data_qubit";
  const coords = isData ? dataCoords(geometry) : nodeCoords(geometry);
  const values = panel && panel.domain !== "global" ? layerValues(arrays, panel.field, layer.index) : null;

  // For overlays (recovery/true_error) the field is binary, not by-layer.
  const [lo, hi] = values ? finiteExtent(values) : [0, 1];

  // Scatter scaling.
  const pad = 24;
  const xs = coords.map((c) => c[0]);
  const ys = coords.map((c) => c[1]);
  const xExtent: [number, number] = [Math.min(...xs, 0), Math.max(...xs, 1)];
  const yExtent: [number, number] = [Math.min(...ys, 0), Math.max(...ys, 1)];
  const sx = (x: number) => pad + ((x - xExtent[0]) / (xExtent[1] - xExtent[0] || 1)) * (width - 2 * pad);
  const sy = (y: number) => pad + ((y - yExtent[0]) / (yExtent[1] - yExtent[0] || 1)) * (height - 2 * pad);

  const syndrome: number[] = arrays.syndrome || [];
  const entry = webIndex.samples[sampleIdx];

  return (
    <div style={S.root}>
      <header style={S.header}>
        <div>
          <span style={S.title}>Cascade decoder trace — {manifest.code.id}</span>
          <span style={S.badge}>{manifest.code.family} · {manifest.code.layout}</span>
        </div>
        <div style={S.evidence}>Logical evidence: <b>{manifest.logical_evidence_label}</b></div>
      </header>

      <div style={S.caveat}>
        <b>Interpretation.</b> Hidden features are learned representations — not BP messages, LLRs, or
        physical error probabilities. Overlays labelled “{labelFor(manifest, "representative_recovery")}”
        are representative recoveries, not the network’s raw output.
        {manifest.semantic.warnings.length > 0 && (
          <ul style={S.warnList}>{manifest.semantic.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
        )}
      </div>

      <div style={S.controls}>
        <label style={S.ctl}>Sample{" "}
          <select value={sampleIdx} onChange={(e) => setSampleIdx(Number(e.target.value))}>
            {webIndex.samples.map((s, i) => (
              <option key={s.sample_id} value={i}>{s.sample_id}</option>
            ))}
          </select>
        </label>
        <label style={S.ctl}>Panel{" "}
          <select value={panelId} onChange={(e) => setPanelId(e.target.value)}>
            {manifest.panels.filter((p) => p.available && p.domain !== "global").map((p) => (
              <option key={p.id} value={p.id}>{p.label}</option>
            ))}
          </select>
        </label>
        <label style={S.ctl}>Layer (depth) {layer.index}{" "}
          <input
            type="range" min={0} max={layers.length - 1} value={layerIdx}
            onChange={(e) => setLayerIdx(Number(e.target.value))}
            disabled={!panel?.field.endsWith("_by_layer")}
          />
          <span style={S.layerName}>{layer.name}</span>
        </label>
      </div>

      <div style={S.body}>
        <svg width={width} height={height} style={S.svg}>
          {coords.map(([x, y], i) => {
            const v = values ? values[i] : null;
            const fill = values
              ? colorFor(panel!.color_scale, v as number, lo, hi, panel!.diverging)
              : "#2b6cff";
            const fired = !isData && syndrome.length === coords.length && syndrome[i] > 0.5;
            return (
              <circle
                key={i} cx={sx(x)} cy={sy(y)} r={isData ? 5 : 7}
                fill={fill} stroke={fired ? "#ff3b3b" : "rgba(0,0,0,0.25)"}
                strokeWidth={fired ? 2 : 0.5}
              >
                <title>{`#${i} = ${v == null ? "n/a" : Number(v).toFixed(4)}`}</title>
              </circle>
            );
          })}
        </svg>

        <aside style={S.side}>
          <div style={S.panelTitle}>{panel?.label}</div>
          <div style={S.note}>{panel?.semantic_note}</div>
          <div style={S.legend}>
            <span>{lo.toFixed(3)}</span>
            <div style={{ ...S.legendBar, background: legendGradient(panel) }} />
            <span>{hi.toFixed(3)}</span>
          </div>
          <LogicalEvidence arrays={arrays} layers={layers} activeLayer={layer.index} />
          <div style={S.meta}>
            <div>Predicted: [{(entry.final_predicted_observables || []).join(", ")}]</div>
            {entry.true_observables && <div>True: [{entry.true_observables.join(", ")}]</div>}
            {entry.final_confidence != null && <div>Confidence: {entry.final_confidence.toFixed(3)}</div>}
          </div>
        </aside>
      </div>
    </div>
  );
};

// ---------------------- logical evidence sub-chart ------------------------ //
const LogicalEvidence: React.FC<{ arrays: SampleArrays; layers: { index: number; name: string }[]; activeLayer: number }> = ({
  arrays, layers, activeLayer,
}) => {
  const probs = arrays.logical_probs_by_layer as number[][] | undefined;
  if (!probs || !probs.length) return null;
  const W = 260, H = 120, pad = 24;
  const numObs = probs[0].length;
  const xs = (i: number) => pad + (i / (layers.length - 1 || 1)) * (W - 2 * pad);
  const ys = (p: number) => H - pad - p * (H - 2 * pad);
  const palette = ["#2b6cff", "#ff7b00", "#10b981", "#e11d48", "#8b5cf6"];
  return (
    <svg width={W} height={H} style={{ background: "#fff", borderRadius: 6, marginTop: 8 }}>
      <line x1={pad} y1={ys(0.5)} x2={W - pad} y2={ys(0.5)} stroke="#bbb" strokeDasharray="3 3" />
      <line x1={xs(layers.findIndex((l) => l.index === activeLayer))} y1={pad}
            x2={xs(layers.findIndex((l) => l.index === activeLayer))} y2={H - pad}
            stroke="#999" strokeDasharray="2 2" />
      {Array.from({ length: Math.min(numObs, 5) }).map((_, o) => {
        const pts = probs.map((row, i) => `${xs(i)},${ys(row[o])}`).join(" ");
        return <polyline key={o} points={pts} fill="none" stroke={palette[o % palette.length]} strokeWidth={1.6} />;
      })}
      <text x={pad} y={12} fontSize={10} fill="#333">Logical probability vs depth</text>
    </svg>
  );
};

// ------------------------------ helpers ----------------------------------- //
function labelFor(manifest: ViewerManifest, id: string): string {
  return manifest.panels.find((p) => p.id === id)?.label ?? id;
}
function legendGradient(panel: Panel | null): string {
  if (!panel) return "#ccc";
  if (panel.diverging) return "linear-gradient(90deg, rgb(33,102,172), #f7f7f7, rgb(178,24,43))";
  const stops = [0, 0.25, 0.5, 0.75, 1].map((t) => colorFor(panel.color_scale, t, 0, 1, false));
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}

// ------------------------------- styles ----------------------------------- //
const S: Record<string, React.CSSProperties> = {
  root: { fontFamily: "system-ui, Arial, sans-serif", color: "#e8e8ec", background: "#0f1117", padding: 16, borderRadius: 12 },
  header: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 },
  title: { fontSize: 16, fontWeight: 700 },
  badge: { marginLeft: 10, fontSize: 11, background: "#23262f", padding: "2px 8px", borderRadius: 999 },
  evidence: { fontSize: 12, color: "#aab" },
  caveat: { background: "#241c00", border: "1px solid #6b5800", padding: 10, borderRadius: 8, fontSize: 12, marginBottom: 10 },
  warnList: { margin: "6px 0 0 16px" },
  controls: { display: "flex", gap: 16, flexWrap: "wrap", alignItems: "center", marginBottom: 10 },
  ctl: { fontSize: 12, display: "flex", alignItems: "center", gap: 6 },
  layerName: { fontSize: 11, color: "#889" },
  body: { display: "flex", gap: 16, alignItems: "flex-start" },
  svg: { background: "#151821", borderRadius: 8 },
  side: { flex: 1, minWidth: 220 },
  panelTitle: { fontSize: 14, fontWeight: 600 },
  note: { fontSize: 11, color: "#99a", marginTop: 4 },
  legend: { display: "flex", alignItems: "center", gap: 8, marginTop: 8, fontSize: 10 },
  legendBar: { flex: 1, height: 12, borderRadius: 3 },
  meta: { fontSize: 12, marginTop: 10, lineHeight: 1.5, color: "#ccd" },
  loading: { padding: 24, fontFamily: "system-ui", color: "#666" },
  error: { padding: 24, fontFamily: "system-ui", color: "#b00", background: "#fee", borderRadius: 8 },
};

export default CascadeTraceViewer;

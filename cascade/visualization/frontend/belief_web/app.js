/* Cascade - probe belief on the code embedding (relay-style, depth axis).
 *
 * Renders the surface-code "lattice" layout and animates the post-hoc edge-probe
 * per-qubit belief (LLR-scaled) across network depth. The per-qubit value is a
 * diagnostic readout on frozen features, not the decoder's internal belief; depth
 * is a feedforward sweep, not an iterative fixed point. See the semantics panel.
 */

const PLAY_INTERVAL_MS = 900;
const DEFAULT_DOMAIN = 4.0;

function readStoredDemoMode() {
  try {
    return localStorage.getItem("cascadeDemoMode") === "1";
  } catch (_) {
    return false;
  }
}

const state = {
  manifest: null,
  dataVersion: "",
  families: null,
  familyIdx: 0,
  pIdx: 0,
  data: null,
  expIdx: 0,
  depth: 0,
  hoverQubit: null,
  timer: null,
  domain: DEFAULT_DOMAIN,
  filter: "all",
  demoMode: readStoredDemoMode(),
  inspectTarget: null,
  selectedObs: 0,
  selectedObsZ: 0,
  logicalBasis: "", // "x" | "z" | "both"; "" defers to payload's primary basis
};

const els = {
  codeSelect: document.getElementById("codeSelect"),
  pSelect: document.getElementById("pSelect"),
  filterSelect: document.getElementById("filterSelect"),
  expSelect: document.getElementById("expSelect"),
  prevBtn: document.getElementById("prevBtn"),
  nextBtn: document.getElementById("nextBtn"),
  narration: document.getElementById("narration"),
  depthSlider: document.getElementById("depthSlider"),
  depthValue: document.getElementById("depthValue"),
  depthLabel: document.getElementById("depthLabel"),
  playBtn: document.getElementById("playBtn"),
  stepBtn: document.getElementById("stepBtn"),
  toggleTruth: document.getElementById("toggleTruth"),
  toggleSyndrome: document.getElementById("toggleSyndrome"),
  toggleDemo: document.getElementById("toggleDemo"),
  codePill: document.getElementById("codePill"),
  status: document.getElementById("status"),
  warnings: document.getElementById("warnings"),
  legend: document.getElementById("legend"),
  markers: document.getElementById("markers"),
  lattice: d3.select("#lattice"),
  tracePlot: d3.select("#tracePlot"),
  traceHint: document.getElementById("traceHint"),
  marginPlot: d3.select("#marginPlot"),
  logicalPlot: d3.select("#logicalPlot"),
  logicalHint: document.getElementById("logicalHint"),
  logicalTitle: document.getElementById("logicalTitle"),
  demoGuide: document.getElementById("demoGuide"),
  paperMap: document.getElementById("paperMap"),
  curatedExamples: document.getElementById("curatedExamples"),
  inspector: document.getElementById("inspector"),
  demoFirstFailureBtn: document.getElementById("demoFirstFailureBtn"),
  demoBestExampleBtn: document.getElementById("demoBestExampleBtn"),
  exportLatticeBtn: document.getElementById("exportLatticeBtn"),
  exportTraceBtn: document.getElementById("exportTraceBtn"),
  exportMarginBtn: document.getElementById("exportMarginBtn"),
  exportLogicalBtn: document.getElementById("exportLogicalBtn"),
  exportSummaryBtn: document.getElementById("exportSummaryBtn"),
  tooltip: d3.select("#tooltip"),
};

const color = (llr) =>
  d3.scaleDiverging(d3.interpolateRdBu).domain([-state.domain, 0, state.domain])(llr);

// ---- data access helpers --------------------------------------------------- //
function curExp() {
  return state.data.experiments[state.expIdx];
}
function curRun() {
  return curExp().decoder_runs.cascade_probe[0];
}
function curTrace() {
  return curRun().posterior_trace; // [depth][qubit]
}
function dataCoords() {
  return state.data.data_qubits.map((d) => [d.x, d.y]);
}

// Per-observable reduced logical representatives (demo mode); else the fixed
// min-weight logical-X string used by the non-demo viewer.
function observableSupports() {
  const s = state.data && state.data.observable_supports;
  return Array.isArray(s) ? s : null;
}
// X- and Z-basis reduced representatives, aligned by observable index as a
// canonical symplectic dual pair: X_i and Z_i anticommute (odd overlap) while
// X_i and Z_j (i!=j) commute (even overlap). Fall back to the single fixed
// logical strings for legacy payloads that predate the dual export.
function observableSupportsX() {
  const d = state.data || {};
  if (Array.isArray(d.observable_supports_x)) return d.observable_supports_x;
  if (Array.isArray(d.observable_supports) && d.observable_basis !== "z") return d.observable_supports;
  return Array.isArray(d.logical_x_support) ? [d.logical_x_support] : null;
}
function observableSupportsZ() {
  const d = state.data || {};
  if (Array.isArray(d.observable_supports_z)) return d.observable_supports_z;
  if (Array.isArray(d.observable_supports) && d.observable_basis === "z") return d.observable_supports;
  return Array.isArray(d.logical_z_support) ? [d.logical_z_support] : null;
}
// Only offer the X/Z basis controls when the payload genuinely carries both
// aligned bases (so the commutation structure is meaningful).
function hasDualBases() {
  const d = state.data || {};
  return Array.isArray(d.observable_supports_x) && Array.isArray(d.observable_supports_z);
}
function primaryBasis() {
  return (state.data && state.data.observable_basis) || "x";
}
function currentBasis() {
  return state.logicalBasis || primaryBasis();
}
function clampObs(i, arr) {
  if (!arr || !arr.length) return 0;
  return Math.max(0, Math.min(i | 0, arr.length - 1));
}
// Parity of |support(a) ∩ support(b)| = the GF(2) symplectic product: 1 means
// the two operators anticommute, 0 means they commute.
function symplecticParity(a, b) {
  const sb = new Set(b || []);
  let c = 0;
  for (const q of a || []) if (sb.has(q)) c++;
  return c & 1;
}
// Default highlight: the first predicted logical flip, else observable 0.
function defaultObservable() {
  const pred = (curRun().predicted_observables || []);
  const i = pred.findIndex((b) => b);
  return i >= 0 ? i : 0;
}
function drawHaloSet(layer, dc, isBB, support, kind) {
  const pts = (support || []).map((i) => dc[i]).filter(Boolean);
  if (!pts.length) return;
  const cls = kind === "z" ? "logical-halo logical-halo-z"
    : kind === "overlap" ? "logical-halo logical-halo-xz"
      : "logical-halo";
  layer.selectAll(null).data(pts).join("circle")
    .attr("class", cls)
    .attr("cx", (p) => p[0])
    .attr("cy", (p) => p[1])
    .attr("r", kind === "overlap" ? (isBB ? 0.66 : 0.56) : (isBB ? 0.5 : 0.42));
  if (!isBB && kind !== "overlap" && pts.length > 1) {
    const sorted = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    layer.append("polyline")
      .attr("class", kind === "z" ? "logical-line logical-line-z" : "logical-line")
      .attr("points", sorted.map((p) => p.join(",")).join(" "));
  }
}
function renderHalo() {
  if (!state.data) return;
  const layer = els.lattice.select("g.logical-halo-layer");
  if (layer.empty()) return;
  layer.selectAll("*").remove();
  const dc = dataCoords();
  const isBB = state.data.layout === "bb";

  // Legacy / non-demo: single fixed min-weight logical-X string.
  if (!state.demoMode || !hasDualBases()) {
    const obs = observableSupports();
    const sup = (state.demoMode && obs && obs.length)
      ? (obs[clampObs(state.selectedObs, obs)] || [])
      : (state.data.logical_x_support || []);
    drawHaloSet(layer, dc, isBB, sup, primaryBasis());
    return;
  }

  // Demo + dual bases: draw the selected observable's X and/or Z representative;
  // in "both" mode also ring the shared qubits (the overlap whose parity decides
  // commutation vs anticommutation).
  const xs = observableSupportsX();
  const zs = observableSupportsZ();
  const basis = currentBasis();
  const iX = clampObs(state.selectedObs, xs);
  const iZ = clampObs(basis === "both" ? state.selectedObsZ : state.selectedObs, zs);
  const supX = xs ? (xs[iX] || []) : [];
  const supZ = zs ? (zs[iZ] || []) : [];
  if (basis === "x") {
    drawHaloSet(layer, dc, isBB, supX, "x");
  } else if (basis === "z") {
    drawHaloSet(layer, dc, isBB, supZ, "z");
  } else {
    drawHaloSet(layer, dc, isBB, supX, "x");
    drawHaloSet(layer, dc, isBB, supZ, "z");
    const setZ = new Set(supZ);
    drawHaloSet(layer, dc, isBB, supX.filter((q) => setZ.has(q)), "overlap");
  }
}
function selectObservable(i) {
  state.selectedObs = i;
  state.selectedObsZ = i; // reset the Z comparison to the diagonal (anticommuting) pair
  renderHalo();
  updateStatus();
  drawLogical();
}
function selectObservableZ(j) {
  state.selectedObsZ = j;
  state.logicalBasis = "both"; // comparison only makes sense with both strings shown
  renderHalo();
  updateStatus();
  drawLogical();
}
function setLogicalBasis(b) {
  state.logicalBasis = b;
  if (b !== "both") state.selectedObsZ = state.selectedObs;
  renderHalo();
  updateStatus();
}

function escapeHtml(v) {
  return String(v).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

function formatList(v, empty = "none") {
  if (v == null) return empty;
  const arr = Array.isArray(v) ? v : [v];
  return arr.length ? arr.join(", ") : empty;
}

function setInspector(title, rows) {
  if (!els.inspector) return;
  els.inspector.innerHTML =
    `<strong>${escapeHtml(title)}</strong>` +
    rows.map(([k, v]) =>
      `<div class="row"><span class="k">${escapeHtml(k)}</span><span class="v">${escapeHtml(v)}</span></div>`
    ).join("");
}

function finalMarginValue(exp = curExp()) {
  const run = exp.decoder_runs.cascade_probe[0];
  const trace = run.posterior_trace || [];
  const row = trace[trace.length - 1] || [];
  const err = new Set(exp.support_bits || []);
  let se = 0, ne = 0, sc = 0, nc = 0;
  row.forEach((v, i) => {
    if (err.has(i)) { se += v; ne++; } else { sc += v; nc++; }
  });
  if (!ne || !nc) return null;
  return sc / nc - se / ne;
}

function setDemoMode(on, persist = true) {
  state.demoMode = !!on;
  document.body.classList.toggle("demo-on", state.demoMode);
  if (els.toggleDemo) els.toggleDemo.checked = state.demoMode;
  if (persist) {
    try {
      localStorage.setItem("cascadeDemoMode", state.demoMode ? "1" : "0");
    } catch (_) {}
  }
  if (state.data) {
    state.selectedObs = defaultObservable();
    state.selectedObsZ = state.selectedObs;
    state.logicalBasis = "";
    drawLogical();
    renderHalo();
    updateStatus();
    renderCuratedExamples();
    renderInspectorDefault();
    renderDemoGuide();
  }
}

function renderPaperMap() {
  if (!els.paperMap) return;
  const rows = [
    ["Paper term", "Payload field", "Viewer element"],
    ["Syndrome / detection event", "experiment.syndrome", "Highlighted stabilizer checks"],
    ["Network depth h0...hL", "posterior_trace[depth]", "Depth slider and animated colors"],
    ["Edge probe", "decoder_runs.cascade_probe", "Post-hoc per-qubit color overlay"],
    ["Logical observable flip", "predicted_observables / true_observables", "Native outcome in status panel"],
    ["Logical evidence", "logical_probs_trace", "Demo chart when present"],
    ["True error / Pauli draw", "support_bits / pauli_support", "Black or X/Y/Z rings"],
    ["BB torus and A/B bonds", "embedding_edges", "Checkerboard Tanner bonds and wrap edges"],
  ];
  els.paperMap.innerHTML = "";
  rows.forEach((row, i) => {
    row.forEach((cell) => {
      const div = document.createElement("div");
      if (i === 0) div.className = "head";
      div.textContent = cell;
      els.paperMap.appendChild(div);
    });
  });
}

function renderDemoGuide() {
  if (!els.demoGuide || !state.data) return;
  const exp = curExp();
  const run = curRun();
  const synW = (exp.syndrome || []).reduce((a, b) => a + b, 0);
  const outcome = run.success ? "logical success" : "logical error";
  const obs = observableSupports();
  let clickHint = "";
  if (obs && obs.length) {
    const w = (obs[state.selectedObs] || []).length;
    const b = state.data.observable_basis || "";
    clickHint =
      ` Click an observable circle in the status panel (or a line in the logical chart) to highlight that ` +
      `observable's reduced minimum-weight ${b}-logical string on the lattice ` +
      `(showing observable ${state.selectedObs}, weight ${w}).`;
    if (hasDualBases()) {
      clickHint +=
        ` Use the logical-basis toggle (X / Z / X\u2227Z) to show the dual representative: X${state.selectedObs} ` +
        `and Z${state.selectedObs} share an ODD number of qubits (they anticommute), while X${state.selectedObs} ` +
        `and any other Z share an EVEN number (they commute) -- the X\u2227Z strip and rings make this visible.`;
    }
  }
  els.demoGuide.textContent =
    `Educational view: sample #${state.expIdx} has error weight ${exp.weight}, syndrome weight ${synW}, ` +
    `and Cascade's native logical decision is a ${outcome}. The lattice colors remain post-hoc edge-probe ` +
    `readouts from frozen hidden features, not BP marginals or physical posteriors.` + clickHint;
}

function curatedCandidates() {
  if (!state.data) return [];
  const exps = state.data.experiments || [];
  const add = (items, key, title, idx, caption) => {
    if (idx == null || idx < 0) return;
    if (items.some((x) => x.key === key)) return;
    items.push({ key, title, idx, caption });
  };
  const items = [];
  add(items, "success", "Clean success", exps.findIndex((e) => e.outcome === "success"),
    "A sample where Cascade's native logical observable prediction matches truth.");
  add(items, "failure", "Failure case", exps.findIndex((e) => e.outcome === "logical error"),
    "A logical error: useful for seeing where diagnostic belief can be misleading.");
  const scored = exps.map((e, i) => ({ i, margin: finalMarginValue(e) })).filter((x) => x.margin != null);
  scored.sort((a, b) => a.margin - b.margin);
  if (scored.length) {
    add(items, "low-margin", "Weak separation", scored[0].i,
      `Final clean-error LLR gap is small (${scored[0].margin.toFixed(2)}).`);
    const best = scored[scored.length - 1];
    add(items, "high-margin", "Strong separation", best.i,
      `Final clean-error LLR gap is large (${best.margin.toFixed(2)}).`);
  }
  const depol = exps.findIndex((e) => e.pauli_support && ((e.pauli_support.x || []).length || (e.pauli_support.z || []).length));
  add(items, "depol", "Depolarizing components", depol,
    "Shows X/Y/Z rings and which component is invisible in this single-basis view.");
  if (state.data.layout === "bb") {
    add(items, "bb-wrap", "BB torus wrap", 0,
      "Shows A/B Tanner bonds and wrap-around edges that are local on the torus.");
  }
  return items;
}

function renderCuratedExamples() {
  if (!els.curatedExamples || !state.data) return;
  const items = curatedCandidates();
  els.curatedExamples.innerHTML = "";
  if (!items.length) {
    els.curatedExamples.textContent = "No curated examples available in this payload.";
    return;
  }
  items.forEach((item) => {
    const btn = document.createElement("button");
    btn.className = "example-card" + (item.idx === state.expIdx ? " active" : "");
    btn.innerHTML = `<strong>${escapeHtml(item.title)} · #${item.idx}</strong><span>${escapeHtml(item.caption)}</span>`;
    btn.addEventListener("click", () => selectExperiment(item.idx));
    els.curatedExamples.appendChild(btn);
  });
}

function renderInspectorDefault() {
  if (!els.inspector || !state.data) return;
  if (state.inspectTarget) return;
  const exp = curExp();
  setInspector("Current sample", [
    ["sample", `#${state.expIdx}`],
    ["outcome", curRun().success ? "logical success" : "logical error"],
    ["error weight", exp.weight],
    ["syndrome weight", (exp.syndrome || []).reduce((a, b) => a + b, 0)],
    ["depth", `${state.depth} / ${state.data.max_iter}`],
    ["basis shown", `${(state.data.syndrome_basis || "x").toUpperCase()} checks`],
  ]);
}

function stabilizersForQubit(q) {
  const xs = (state.data.x_stabilizers || []).filter((s) => (s.data_qubits || []).includes(q)).map((s) => `X${s.index}`);
  const zs = (state.data.z_stabilizers || []).filter((s) => (s.data_qubits || []).includes(q)).map((s) => `Z${s.index}`);
  return xs.concat(zs);
}

function renderDataInspector(q) {
  const d = state.data.data_qubits[q] || {};
  const row = curTrace()[state.depth] || [];
  const llr = row[q];
  const prob = llr == null ? null : 1 / (1 + Math.exp(llr));
  const exp = curExp();
  const pauli = pauliOf(q);
  const logical = []
    .concat((state.data.logical_x_support || []).includes(q) ? ["logical X rep"] : [])
    .concat((state.data.logical_z_support || []).includes(q) ? ["logical Z rep"] : []);
  setInspector(`Data qubit ${q}`, [
    ["coordinates", `(${d.x}, ${d.y})${d.block ? " block " + d.block : ""}`],
    ["probe P(target)", prob == null ? "n/a" : prob.toFixed(3)],
    ["LLR", llr == null ? "n/a" : llr.toFixed(2)],
    ["true support", (exp.support_bits || []).includes(q) ? "yes" : "no"],
    ["Pauli", pauli || "bit-flip / n/a"],
    ["logical membership", logical.length ? logical.join(", ") : "none"],
    ["adjacent checks", formatList(stabilizersForQubit(q))],
  ]);
}

function renderStabInspector(kind, stab) {
  const exp = curExp();
  const basis = state.data.syndrome_basis === "z" ? "z" : "x";
  const active = kind === basis;
  const fired = active && !!(exp.syndrome || [])[stab.index];
  const qs = stab.data_qubits || [];
  const row = curTrace()[state.depth] || [];
  const mean = qs.length ? d3.mean(qs, (q) => row[q]) : null;
  setInspector(`${kind.toUpperCase()} stabilizer ${stab.index}`, [
    ["active syndrome basis", active ? "yes" : "no"],
    ["fired in sample", active ? (fired ? "yes" : "no") : "not shown"],
    ["degree", qs.length],
    ["neighbor data qubits", formatList(qs)],
    ["mean neighbor LLR", mean == null ? "n/a" : mean.toFixed(2)],
    ["position", `(${stab.x}, ${stab.y})`],
  ]);
}

function onStabHover(ev, kind, stab) {
  state.inspectTarget = { type: "stab", kind, index: stab.index };
  renderStabInspector(kind, stab);
  els.tooltip
    .style("opacity", 1)
    .style("left", ev.clientX + 14 + "px")
    .style("top", ev.clientY + 12 + "px")
    .html(`<strong>${kind.toUpperCase()} check ${stab.index}</strong><br/>neighbors: ${formatList(stab.data_qubits)}`);
}

// ---- bootstrapping --------------------------------------------------------- //
// The manifest may register the same code family at several physical error
// rates p. Group entries by family for the code selector and expose the
// available p values as a separate noise-rate selector.
async function boot() {
  setDemoMode(state.demoMode, false);
  renderPaperMap();
  // Manifest is fetched no-store so its content version is always current; that
  // version then cache-busts the (immutable-per-build) data files via ?v=.
  const manifest = await fetch("data/manifest.json", { cache: "no-store" }).then((r) => r.json());
  state.manifest = manifest;
  state.dataVersion = manifest.version || "";
  const byFamily = new Map();
  manifest.codes.forEach((c) => {
    const key = c.family || c.id;
    if (!byFamily.has(key)) {
      byFamily.set(key, {
        family: key,
        family_label: c.family_label || c.label || key,
        layout: c.layout,
        distance: c.distance,
        entries: [],
      });
    }
    byFamily.get(key).entries.push({ p: c.p ?? null, file: c.file, id: c.id, label: c.label });
  });
  state.families = [...byFamily.values()];
  state.families.forEach((f) => f.entries.sort((a, b) => (a.p ?? 0) - (b.p ?? 0)));

  els.codeSelect.innerHTML = "";
  state.families.forEach((f, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = f.family_label;
    els.codeSelect.appendChild(opt);
  });
  await loadFamily(0);
}

// Pick the default p for a family: closest to the 0.05 training point.
function defaultPIdx(fam) {
  let best = 0;
  let bestd = Infinity;
  fam.entries.forEach((e, i) => {
    const d = Math.abs((e.p ?? 0.05) - 0.05);
    if (d < bestd) {
      bestd = d;
      best = i;
    }
  });
  return best;
}

async function loadFamily(familyIdx, pIdxPref) {
  state.familyIdx = familyIdx;
  els.codeSelect.value = familyIdx; // keep the dropdown in sync on programmatic calls
  const fam = state.families[familyIdx];
  els.pSelect.innerHTML = "";
  fam.entries.forEach((e, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = e.p != null ? e.p.toFixed(3) : "\u2014";
    els.pSelect.appendChild(opt);
  });
  let pIdx = pIdxPref;
  if (pIdx == null || pIdx < 0 || pIdx >= fam.entries.length) pIdx = defaultPIdx(fam);
  state.pIdx = pIdx;
  els.pSelect.value = pIdx;
  els.pSelect.disabled = fam.entries.length <= 1;
  await loadEntry(fam.entries[pIdx]);
}

// Back-compat alias (used by tooling/keyboard): treat idx as a family index.
async function loadCode(idx) {
  await loadFamily(idx);
}

async function loadEntry(entry) {
  const bust = state.dataVersion ? "?v=" + state.dataVersion : "";
  state.data = await fetch("data/" + entry.file + bust).then((r) => r.json());
  state.domain = state.data.color_domain || DEFAULT_DOMAIN;
  state.expIdx = 0;
  state.depth = 0;
  state.hoverQubit = null;
  state.inspectTarget = null;
  els.codePill.textContent = `${state.data.layout} | d=${state.data.distance} | p=${state.data.prior_error_rate}`;
  els.depthLabel.textContent = state.data.axis_label || "network depth";
  els.depthSlider.max = state.data.max_iter;
  els.depthSlider.value = 0;

  // experiment dropdown (respects the success/failure filter)
  populateExpSelect();
  state.selectedObs = defaultObservable();
  state.selectedObsZ = state.selectedObs;
  state.logicalBasis = "";

  renderWarnings();
  renderLegend();
  renderMarkers();
  drawLattice();
  drawTrace();
  drawMargin();
  drawLogical();
  renderCuratedExamples();
  renderInspectorDefault();
  renderDemoGuide();
  updateStatus();
}

// ---- sample filter + navigation ------------------------------------------- //
function filteredIndices() {
  const exps = state.data.experiments;
  const all = exps.map((_, i) => i);
  if (state.filter === "success") return all.filter((i) => exps[i].outcome === "success");
  if (state.filter === "fail") return all.filter((i) => exps[i].outcome === "logical error");
  return all;
}

function populateExpSelect() {
  let idxs = filteredIndices();
  if (idxs.length === 0) idxs = state.data.experiments.map((_, i) => i); // no matches -> show all
  state._filtered = idxs;
  els.expSelect.innerHTML = "";
  idxs.forEach((i) => {
    const e = state.data.experiments[i];
    const opt = document.createElement("option");
    opt.value = i;
    const tag = e.outcome === "success" ? "ok" : e.outcome === "logical error" ? "FAIL" : "?";
    opt.textContent = `#${i} - weight ${e.weight} - ${tag}`;
    els.expSelect.appendChild(opt);
  });
  if (!idxs.includes(state.expIdx)) state.expIdx = idxs[0];
  els.expSelect.value = state.expIdx;
}

function selectExperiment(i) {
  state.expIdx = i;
  state.depth = 0;
  state.hoverQubit = null;
  state.inspectTarget = null;
  state.selectedObs = defaultObservable();
  state.selectedObsZ = state.selectedObs;
  if (state.logicalBasis === "both") state.logicalBasis = ""; // drop stale comparison
  els.expSelect.value = i;
  applyDepth();
  applySyndrome();
  applyTruth();
  updateStatus();
  renderHalo();
  drawTrace();
  drawLogical();
  renderCuratedExamples();
  renderInspectorDefault();
}

function gotoSample(delta) {
  const idxs = state._filtered || filteredIndices();
  if (!idxs.length) return;
  let pos = idxs.indexOf(state.expIdx);
  if (pos < 0) pos = 0;
  pos = (pos + delta + idxs.length) % idxs.length;
  selectExperiment(idxs[pos]);
}

function renderNarration() {
  const exp = curExp();
  const run = curRun();
  const basis = (state.data.syndrome_basis || "x").toUpperCase();
  const synW = (exp.syndrome || []).reduce((a, b) => a + b, 0);
  const row = curTrace()[state.depth] || [];
  const nLit = row.filter((v) => v < 0).length;
  const lowWord = state.data.legend_low || "error-likely";
  const pred = (run.predicted_observables || []).join(",");
  const truth = (run.true_observables || []).join(",");
  const outcome = run.success
    ? '<span class="ok">logical success</span>'
    : '<span class="fail">logical error</span>';
  const ps = exp.pauli_support;
  let depolNote = "";
  if (ps) {
    const nx = (ps.x || []).length;
    const ny = (ps.y || []).length;
    const nz = (ps.z || []).length;
    // The shown single-basis syndrome detects one Pauli component; Y carries
    // both. X-checks (basis "x") see Z and are blind to X; Z-checks mirror that.
    // Keep both the letters AND the counts consistent with the basis on screen.
    const basisZ = state.data.syndrome_basis === "z";
    const decLetter = basisZ ? "X" : "Z";
    const decCount = basisZ ? nx : nz;
    const invLetter = basisZ ? "Z" : "X";
    const invCount = basisZ ? nz : nx;
    depolNote =
      ` Depolarizing draw: <strong>${decCount}</strong> ${decLetter} + <strong>${ny}</strong> Y (both bases) ` +
      `decoded here, <strong>${invCount}</strong> ${invLetter} invisible to this basis.`;
  }
  els.narration.innerHTML =
    `<strong>Sample #${state.expIdx}</strong>: weight-${exp.weight} error producing ` +
    `${synW} ${basis}-syndrome defect(s). At ${state.data.axis_label} ` +
    `${state.depth}/${state.data.max_iter}, <strong>${nLit}</strong> data qubit(s) ${lowWord} ` +
    `(belief &gt; 0.5). Native decoder predicted [${pred}] vs true [${truth}] &rarr; ${outcome}.` +
    depolNote;
}

function renderWarnings() {
  els.warnings.innerHTML = "";
  (state.data.semantic_warnings || []).forEach((w) => {
    const li = document.createElement("li");
    li.textContent = w;
    els.warnings.appendChild(li);
  });
}

function renderLegend() {
  const D = state.domain;
  const stops = d3.range(0, 1.001, 0.05)
    .map((t) => `${d3.interpolateRdBu(t)} ${Math.round(t * 100)}%`)
    .join(",");
  const low = state.data.legend_low || "error-likely";
  const high = state.data.legend_high || "clean";
  els.legend.innerHTML = `
    <div>${state.data.value_label || "belief"}</div>
    <div class="bar" style="background:linear-gradient(90deg,${stops})"></div>
    <div class="ends"><span>${low} (-${D.toFixed(1)})</span><span>${high} (+${D.toFixed(1)})</span></div>`;
}

// ---- lattice geometry ------------------------------------------------------ //
function setViewBox(svg, pts, pad) {
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const minX = Math.min(...xs) - pad, maxX = Math.max(...xs) + pad;
  const minY = Math.min(...ys) - pad, maxY = Math.max(...ys) + pad;
  svg.attr("viewBox", `${minX} ${minY} ${maxX - minX} ${maxY - minY}`);
}

function plaqPoints(stab, dc) {
  const pts = stab.data_qubits.map((i) => dc[i]).filter(Boolean);
  if (pts.length <= 2) {
    // boundary half-plaquette: triangle out to the stabilizer centre
    return [pts[0], [stab.x, stab.y], pts[1]].filter(Boolean);
  }
  return pts
    .slice()
    .sort((a, b) =>
      Math.atan2(a[1] - stab.y, a[0] - stab.x) - Math.atan2(b[1] - stab.y, b[0] - stab.x)
    );
}

function drawLattice() {
  els.lattice.classed("bb-layout", state.data.layout === "bb");
  if (state.data.layout === "bb") drawBBLattice();
  else drawSurfaceLattice();
}

// Pan + wheel-zoom for the lattice. All drawn content lives in one
// <g class="zoom-root"> that we transform; double-clicking resets the view. The
// zoom behaviour is created once and reused so it survives lattice re-draws.
function enableLatticeZoom(root) {
  const svg = els.lattice;
  state.zoomRoot = root;
  if (!state._latticeZoom) {
    state._latticeZoom = d3
      .zoom()
      .scaleExtent([0.5, 18])
      .on("zoom", (ev) => {
        if (state.zoomRoot) state.zoomRoot.attr("transform", ev.transform);
      });
    svg.on("dblclick.reset", () =>
      svg.transition().duration(250).call(state._latticeZoom.transform, d3.zoomIdentity)
    );
  }
  svg.call(state._latticeZoom).on("dblclick.zoom", null);
  svg.call(state._latticeZoom.transform, d3.zoomIdentity);
}

function drawSurfaceLattice() {
  const svg = els.lattice;
  svg.selectAll("*").remove();
  const dc = dataCoords();
  const allPts = dc
    .concat(state.data.x_stabilizers.map((s) => [s.x, s.y]))
    .concat(state.data.z_stabilizers.map((s) => [s.x, s.y]));
  setViewBox(svg, allPts, 0.9);

  const root = svg.append("g").attr("class", "zoom-root");
  const gPlaq = root.append("g");
  const gCent = root.append("g");
  const gLog = root.append("g");
  const gData = root.append("g");
  const gTruth = root.append("g");

  // plaquettes
  const drawStabs = (list, cls) =>
    gPlaq
      .selectAll(null)
      .data(list)
      .join("polygon")
      .attr("class", `plaq ${cls}`)
      .attr("data-stab", (d) => `${cls}-${d.index}`)
      .attr("points", (d) => plaqPoints(d, dc).map((p) => p.join(",")).join(" "))
      .on("mousemove", (ev, d) => onStabHover(ev, cls, d))
      .on("mouseleave", onLeave);
  drawStabs(state.data.z_stabilizers, "z");
  drawStabs(state.data.x_stabilizers, "x");

  // stabilizer centres (small dots aid reading the checkerboard)
  const centerDots = (list, cls) =>
    gCent
      .selectAll(null)
      .data(list)
      .join("circle")
      .attr("class", `stab-center ${cls}`)
      .attr("cx", (s) => s.x)
      .attr("cy", (s) => s.y)
      .attr("r", 0.07)
      .on("mousemove", (ev, d) => onStabHover(ev, cls, d))
      .on("mouseleave", onLeave);
  centerDots(state.data.z_stabilizers, "z");
  centerDots(state.data.x_stabilizers, "x");

  // logical operator representative: halos on its support (+ a guide path).
  // Demo mode highlights the selected observable's reduced min-weight rep.
  gLog.attr("class", "logical-halo-layer");
  renderHalo();

  // data qubits
  gData
    .selectAll(null)
    .data(state.data.data_qubits)
    .join("circle")
    .attr("class", "data-dot")
    .attr("data-q", (d) => d.index)
    .attr("cx", (d) => d.x)
    .attr("cy", (d) => d.y)
    .attr("r", 0.32)
    .on("mousemove", (ev, d) => onHover(ev, d.index))
    .on("mouseleave", onLeave);

  gTruth.attr("class", "truth-layer");
  applyDepth();
  applySyndrome();
  applyTruth();
  enableLatticeZoom(root);
}

// ---- BB checkerboard-torus rendering --------------------------------------- //
// Matches the qldpc-bp-dynamics BB embedding: L/R data blocks on a (2l)x(2m)
// torus, X/Z checks on interleaved sites, Tanner bonds drawn to the nearest
// periodic image (long/wrap bonds curve out as faded arrowed stubs).
const BB_STAB_HALFSIDE = 0.16;

function bbEdgePathD(e) {
  if (!e.long) return `M ${e.x1},${e.y1} L ${e.x2},${e.y2}`;
  const dx = e.x2 - e.x1, dy = e.y2 - e.y1;
  const len = Math.hypot(dx, dy) || 1;
  const bendSign = e.block === "R" ? 1 : -1;
  const bend = Math.min(0.72, 0.18 * len) * bendSign;
  const mx = (e.x1 + e.x2) / 2 - (dy / len) * bend;
  const my = (e.y1 + e.y2) / 2 + (dx / len) * bend;
  return `M ${e.x1},${e.y1} Q ${mx},${my} ${e.x2},${e.y2}`;
}

function defineBBMarkers(svg) {
  let defs = svg.select("defs.bb-defs");
  if (defs.empty()) defs = svg.append("defs").attr("class", "bb-defs");
  const markers = [
    { id: "bb-arrow-x", color: "rgba(91,140,255,0.8)" },
    { id: "bb-arrow-z", color: "rgba(255,107,107,0.8)" },
  ];
  defs.selectAll("marker.bb-arrow")
    .data(markers, (d) => d.id)
    .join("marker")
    .attr("class", "bb-arrow")
    .attr("id", (d) => d.id)
    .attr("viewBox", "0 -3 6 6")
    .attr("refX", 5.2).attr("refY", 0)
    .attr("markerWidth", 4.2).attr("markerHeight", 4.2)
    .attr("orient", "auto").attr("markerUnits", "strokeWidth")
    .selectAll("path").data((d) => [d]).join("path")
    .attr("d", "M 0,-3 L 6,0 L 0,3 Z").attr("fill", (d) => d.color);
}

function drawBBLattice() {
  const svg = els.lattice;
  svg.selectAll("*").remove();
  const dc = dataCoords();
  const edges = state.data.embedding_edges || [];
  const allPts = dc
    .concat(state.data.x_stabilizers.map((s) => [s.x, s.y]))
    .concat(state.data.z_stabilizers.map((s) => [s.x, s.y]));
  edges.forEach((e) => allPts.push([e.x1, e.y1], [e.x2, e.y2]));
  setViewBox(svg, allPts, 0.7);
  svg.attr("preserveAspectRatio", "xMidYMid meet");
  defineBBMarkers(svg);

  const root = svg.append("g").attr("class", "zoom-root");
  const gEdges = root.append("g").attr("class", "bb-edges");
  const gStab = root.append("g");
  const gLog = root.append("g");
  const gShell = root.append("g");
  const gData = root.append("g");
  const gTruth = root.append("g");

  // Tanner bonds behind everything. Per-bond opacity is graded by geometric
  // length: nearest-neighbour bonds stay solid while the far ("3+6", Manhattan-9)
  // wrap-around bonds fade out, so the local checkerboard reads clearly. Only the
  // far/long bonds curve out as arrowed stubs.
  const edgeLen = (e) => Math.hypot(e.x2 - e.x1, e.y2 - e.y1);
  const lens = edges.map(edgeLen);
  const lMin = lens.length ? Math.min(...lens) : 0;
  const lMax = lens.length ? Math.max(...lens) : 1;
  const edgeOpacity = (e) => {
    const t = lMax > lMin ? (edgeLen(e) - lMin) / (lMax - lMin) : 0;
    return 0.34 + 0.44 * Math.pow(1 - t, 1.6);
  };
  gEdges
    .selectAll("path")
    .data(edges)
    .join("path")
    .attr("class", (e) => `bb-edge ${e.kind} ${(e.poly || "").toLowerCase()}${e.long ? " long" : ""}${e.wrap ? " wrap" : ""}`)
    .attr("d", bbEdgePathD)
    .style("opacity", edgeOpacity)
    .attr("marker-end", (e) => (e.long ? `url(#bb-arrow-${e.kind})` : null));

  // X/Z check markers: small squares at the interleaved check sites.
  const drawStabs = (list, cls) =>
    gStab
      .selectAll(null)
      .data(list)
      .join("rect")
      .attr("class", `plaq ${cls}`)
      .attr("data-stab", (d) => `${cls}-${d.index}`)
      .attr("x", (d) => d.x - BB_STAB_HALFSIDE)
      .attr("y", (d) => d.y - BB_STAB_HALFSIDE)
      .attr("width", 2 * BB_STAB_HALFSIDE)
      .attr("height", 2 * BB_STAB_HALFSIDE)
      .on("mousemove", (ev, d) => onStabHover(ev, cls, d))
      .on("mouseleave", onLeave);
  drawStabs(state.data.z_stabilizers, "z");
  drawStabs(state.data.x_stabilizers, "x");

  // Min-weight logical representative: halos on its data-qubit support. Demo
  // mode highlights the selected observable's reduced min-weight rep.
  gLog.attr("class", "logical-halo-layer");
  renderHalo();

  // Data qubits: block-tinted shell ring + belief-colored core (the animated value).
  gShell
    .selectAll(null)
    .data(state.data.data_qubits)
    .join("circle")
    .attr("class", (d) => `bb-shell ${d.block === "R" ? "r" : "l"}`)
    .attr("cx", (d) => d.x)
    .attr("cy", (d) => d.y)
    .attr("r", 0.36);
  gData
    .selectAll(null)
    .data(state.data.data_qubits)
    .join("circle")
    .attr("class", "data-dot")
    .attr("data-q", (d) => d.index)
    .attr("cx", (d) => d.x)
    .attr("cy", (d) => d.y)
    .attr("r", 0.3)
    .on("mousemove", (ev, d) => onHover(ev, d.index))
    .on("mouseleave", onLeave);

  gTruth.attr("class", "truth-layer");
  applyDepth();
  applySyndrome();
  applyTruth();
  enableLatticeZoom(root);
}

// ---- per-frame updates ----------------------------------------------------- //
function applyDepth() {
  const trace = curTrace();
  const row = trace[state.depth] || trace[trace.length - 1];
  els.lattice
    .selectAll("circle.data-dot")
    .transition()
    .duration(180)
    .attr("fill", (d) => color(row[d.index]));
  els.depthValue.textContent = `${state.depth} / ${state.data.max_iter}`;
  els.depthSlider.value = state.depth;
  if (state.hoverQubit != null) drawTrace();
  drawMargin();
  drawLogical();
  if (state.inspectTarget && state.inspectTarget.type === "data") renderDataInspector(state.inspectTarget.index);
  else if (state.inspectTarget && state.inspectTarget.type === "stab") {
    const list = state.inspectTarget.kind === "z" ? state.data.z_stabilizers : state.data.x_stabilizers;
    const stab = (list || []).find((s) => s.index === state.inspectTarget.index);
    if (stab) renderStabInspector(state.inspectTarget.kind, stab);
  } else {
    renderInspectorDefault();
  }
}

function applySyndrome() {
  const on = els.toggleSyndrome.checked;
  const exp = curExp();
  const basis = state.data.syndrome_basis === "z" ? "z" : "x";
  els.lattice.selectAll(".plaq").classed("lit", false);
  if (!on) return;
  const syn = exp.syndrome || [];
  syn.forEach((v, i) => {
    if (v) els.lattice.select(`[data-stab="${basis}-${i}"]`).classed("lit", true);
  });
}

// Injected Pauli letter on a data qubit for depolarizing runs, else null.
function pauliOf(q) {
  const ps = curExp().pauli_support;
  if (!ps) return null;
  if ((ps.x || []).includes(q)) return "X";
  if ((ps.y || []).includes(q)) return "Y";
  if ((ps.z || []).includes(q)) return "Z";
  return "I";
}

function applyTruth() {
  const gTruth = els.lattice.select("g.truth-layer");
  gTruth.selectAll("*").remove();
  if (!els.toggleTruth.checked) return;
  const dc = dataCoords();
  const exp = curExp();
  const ps = exp.pauli_support;
  const ring = (idxs, cls, r) =>
    gTruth
      .selectAll(null)
      .data(idxs.filter((i) => dc[i]))
      .join("circle")
      .attr("class", "truth-ring" + (cls ? " " + cls : ""))
      .attr("cx", (i) => dc[i][0])
      .attr("cy", (i) => dc[i][1])
      .attr("r", r);
  if (ps) {
    // Depolarizing: X-only (invisible) underneath, then Z (decoded), then Y
    // (correlated across both bases) on top as the most salient marker.
    ring(ps.x || [], "pauli-x", 0.46);
    ring(ps.z || [], "pauli-z", 0.46);
    ring(ps.y || [], "pauli-y", 0.5);
  } else {
    ring(exp.support_bits || [], "", 0.46);
  }
}

// Marker legend over the lattice; swaps the single "true error" entry for the
// X/Y/Z breakdown under the depolarizing channel.
function renderMarkers() {
  const dep = state.data.noise_channel === "depolarizing";
  // BB Z-checks render red (toric layout); surface Z-checks are purple. Keep the
  // legend swatch in sync with whichever layout is shown.
  const zCls = state.data.layout === "bb" ? "z zbb" : "z";
  const checks =
    `<span><i class="sw x"></i>X-check</span><span><i class="sw ${zCls}"></i>Z-check</span>`;
  let err;
  if (dep) {
    // Which Pauli the shown single-basis syndrome can / cannot see. X-checks
    // (basis "x") detect the Z-component: Z decoded, X invisible; Z-checks are
    // the mirror. Y carries both components, so it is seen in both bases. The
    // swatch colour follows the Pauli letter, matching the lattice rings.
    const basisZ = state.data.syndrome_basis === "z";
    const dec = basisZ ? "X" : "Z";
    const inv = basisZ ? "Z" : "X";
    const shown = basisZ ? "Z-checks" : "X-checks";
    const conj = basisZ ? "X-checks" : "Z-checks";
    const tDec = `${dec} error: flips the ${shown} shown here, so this single-basis pass detects and corrects it.`;
    const tY = "Y = X\u00b7Z: carries both an X- and a Z-component, so it is detected in this basis and in the conjugate one.";
    const tInv = `${inv} error: commutes with the ${shown} shown, so it produces NO syndrome in this basis. The error is still there \u2014 it is invisible to this pass and is handled by the conjugate ${conj} decoder.`;
    err =
      `<span title="${tDec}"><i class="sw p${dec.toLowerCase()}"></i>${dec} (decoded)</span>` +
      `<span title="${tY}"><i class="sw py"></i>Y (both bases)</span>` +
      `<span title="${tInv}"><i class="sw p${inv.toLowerCase()}"></i>${inv} (invisible here)</span>`;
  } else {
    err = '<span title="The actual injected error on this data qubit."><i class="sw ring"></i>true error</span>';
  }
  els.markers.innerHTML =
    checks + err +
    '<span title="A minimum-weight representative of the logical operator the decoder must protect."><i class="sw log"></i>logical rep.</span>';
}

// ---- trace plot ------------------------------------------------------------ //
function drawTrace() {
  const svg = els.tracePlot;
  svg.selectAll("*").remove();
  const node = svg.node();
  const W = node.clientWidth || 280;
  const H = node.clientHeight || 170;
  svg.attr("viewBox", `0 0 ${W} ${H}`);
  const m = { t: 10, r: 10, b: 22, l: 30 };
  const maxIter = state.data.max_iter;
  const D = state.domain;
  const x = d3.scaleLinear().domain([0, maxIter]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([-D, D]).range([H - m.b, m.t]);

  const g = svg.append("g");
  g.append("line")
    .attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0)).attr("y2", y(0))
    .attr("stroke", "#2a3350");
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`)
    .call(d3.axisBottom(x).ticks(Math.min(maxIter + 1, 8)).tickFormat(d3.format("d")));
  g.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5));

  if (state.hoverQubit == null) {
    els.traceHint.style.display = "block";
    return;
  }
  els.traceHint.style.display = "none";
  const q = state.hoverQubit;
  const trace = curTrace();
  const series = trace.map((row, d) => [d, row[q]]);
  const line = d3.line().x((p) => x(p[0])).y((p) => y(p[1]));
  g.append("path")
    .attr("d", line(series))
    .attr("fill", "none")
    .attr("stroke", "#5b8cff")
    .attr("stroke-width", 2);
  g.selectAll(null).data(series).join("circle")
    .attr("cx", (p) => x(p[0])).attr("cy", (p) => y(p[1])).attr("r", 2.6)
    .attr("fill", (p) => color(p[1]));
  // current-depth marker
  g.append("line")
    .attr("x1", x(state.depth)).attr("x2", x(state.depth))
    .attr("y1", m.t).attr("y2", H - m.b)
    .attr("stroke", "#fbbf24").attr("stroke-dasharray", "3 3");
  document.getElementById("traceTitle").textContent = `Belief vs depth - data qubit ${q}`;
}

// ---- belief-separation trajectory ------------------------------------------ //
// Honest, threshold-free diagnostic: at each depth, the mean probe LLR on the
// true-CLEAN qubits minus the mean on the true-ERROR qubits. Since LLR is high
// for clean and low/negative for error-likely, a larger gap means the probe
// localizes the error more sharply; it tends to grow with depth. A near-zero or
// negative gap (the probe cannot separate error from clean) frequently coincides
// with a logical error. It is a property of the frozen probe, not the decoder.
function marginSeries() {
  const trace = curTrace();
  const err = new Set(curExp().support_bits || []);
  const n = trace[0] ? trace[0].length : 0;
  return trace.map((row) => {
    let se = 0, ne = 0, sc = 0, nc = 0;
    for (let i = 0; i < n; i++) {
      if (err.has(i)) { se += row[i]; ne++; } else { sc += row[i]; nc++; }
    }
    if (!ne || !nc) return 0; // no detectable error this shot -> undefined gap
    return sc / nc - se / ne;
  });
}

function drawMargin() {
  const svg = els.marginPlot;
  svg.selectAll("*").remove();
  const node = svg.node();
  const W = node.clientWidth || 280;
  const H = node.clientHeight || 150;
  svg.attr("viewBox", `0 0 ${W} ${H}`);
  const m = { t: 10, r: 10, b: 22, l: 30 };
  const maxIter = state.data.max_iter;
  const series = marginSeries().map((v, d) => [d, v]);
  const dMax = d3.max(series, (p) => p[1]);
  const dMin = d3.min(series, (p) => p[1]);
  const yHi = Math.max(1, dMax);
  const yLo = Math.min(0, dMin);
  const x = d3.scaleLinear().domain([0, maxIter]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([yLo, yHi]).range([H - m.b, m.t]).nice();

  const g = svg.append("g");
  // zero reference (no separation)
  g.append("line")
    .attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0)).attr("y2", y(0))
    .attr("stroke", "#2a3350");
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`)
    .call(d3.axisBottom(x).ticks(Math.min(maxIter + 1, 8)).tickFormat(d3.format("d")));
  g.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5));

  const line = d3.line().x((p) => x(p[0])).y((p) => y(p[1]));
  g.append("path")
    .attr("d", line(series))
    .attr("fill", "none")
    .attr("stroke", "#5b8cff")
    .attr("stroke-width", 2);
  g.selectAll(null).data(series).join("circle")
    .attr("cx", (p) => x(p[0])).attr("cy", (p) => y(p[1])).attr("r", 2.6)
    .attr("fill", (p) => (p[1] > 0 ? "#34d399" : "#f87171"));
  // current-depth marker
  g.append("line")
    .attr("x1", x(state.depth)).attr("x2", x(state.depth))
    .attr("y1", m.t).attr("y2", H - m.b)
    .attr("stroke", "#fbbf24").attr("stroke-dasharray", "3 3");

  const cur = series[state.depth] ? series[state.depth][1] : series[series.length - 1][1];
  document.getElementById("marginTitle").textContent =
    `Belief separation vs depth - ${cur.toFixed(2)} LLR now`;
}

function drawLogical() {
  if (!els.logicalPlot || !els.logicalPlot.node()) return;
  const svg = els.logicalPlot;
  svg.selectAll("*").remove();
  const trace = curRun().logical_probs_trace;
  if (!trace || !trace.length) {
    if (els.logicalTitle) els.logicalTitle.textContent = "Logical probability vs depth";
    if (els.logicalHint) {
      els.logicalHint.textContent =
        "This payload does not include per-depth logical evidence yet. Rebuild data with the updated belief-site exporter to populate this demo chart.";
    }
    return;
  }
  const node = svg.node();
  const W = node.clientWidth || 320;
  const H = node.clientHeight || 190;
  svg.attr("viewBox", `0 0 ${W} ${H}`);
  const m = { t: 12, r: 16, b: 24, l: 34 };
  const maxIter = trace.length - 1;
  const nObs = trace[0].length;
  const x = d3.scaleLinear().domain([0, maxIter]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([0, 1]).range([H - m.b, m.t]);
  const palette = d3.schemeTableau10;
  const g = svg.append("g");
  g.append("line")
    .attr("x1", m.l).attr("x2", W - m.r).attr("y1", y(0.5)).attr("y2", y(0.5))
    .attr("stroke", "#2a3350").attr("stroke-dasharray", "4 3");
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${H - m.b})`)
    .call(d3.axisBottom(x).ticks(Math.min(maxIter + 1, 8)).tickFormat(d3.format("d")));
  g.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5));
  const line = d3.line().x((p) => x(p[0])).y((p) => y(p[1]));
  // In demo mode, emphasize the selected observable's line and let clicking a
  // line select it (highlighting its logical string on the lattice).
  const emphasize = state.demoMode && !!observableSupports();
  const sel = state.selectedObs | 0;
  for (let o = 0; o < nObs; o++) {
    const series = trace.map((row, d) => [d, row[o]]);
    const isSel = emphasize && o === sel;
    const faded = emphasize && o !== sel;
    const col = palette[o % palette.length];
    g.append("path")
      .attr("d", line(series))
      .attr("fill", "none")
      .attr("stroke", col)
      .attr("stroke-width", isSel ? 3.5 : 2)
      .attr("opacity", faded ? 0.28 : 1)
      .style("cursor", emphasize ? "pointer" : null)
      .on("click", emphasize ? () => selectObservable(o) : null);
    g.selectAll(null).data(series).join("circle")
      .attr("cx", (p) => x(p[0])).attr("cy", (p) => y(p[1])).attr("r", isSel ? 3 : 2.4)
      .attr("fill", col)
      .attr("opacity", faded ? 0.28 : 1);
    g.append("text")
      .attr("x", W - m.r - 4)
      .attr("y", y(series[series.length - 1][1]) - 3)
      .attr("text-anchor", "end")
      .attr("fill", col)
      .attr("font-size", isSel ? 11 : 9)
      .attr("font-weight", isSel ? 700 : 400)
      .attr("opacity", faded ? 0.4 : 1)
      .text(`obs ${o}`);
  }
  g.append("line")
    .attr("x1", x(state.depth)).attr("x2", x(state.depth))
    .attr("y1", m.t).attr("y2", H - m.b)
    .attr("stroke", "#fbbf24").attr("stroke-dasharray", "3 3");
  const row = trace[Math.min(state.depth, maxIter)] || trace[maxIter];
  const pred = (curRun().predicted_observables || []).join(",");
  const truth = (curRun().true_observables || []).join(",");
  if (els.logicalTitle) {
    els.logicalTitle.textContent =
      `Logical probability vs depth - [${row.map((v) => v.toFixed(2)).join(", ")}] now`;
  }
  if (els.logicalHint) {
    els.logicalHint.textContent =
      `${state.data.logical_evidence_label || "Logical evidence"}; final predicted [${pred}] vs true [${truth}].`;
  }
}

function downloadText(filename, text, type) {
  const blob = new Blob([text], { type });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(a.href);
}

function downloadSvg(svgNode, filename) {
  if (!svgNode) return;
  const clone = svgNode.cloneNode(true);
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  const text = new XMLSerializer().serializeToString(clone);
  downloadText(filename, text, "image/svg+xml;charset=utf-8");
}

function sampleFilename(prefix, ext) {
  const code = (state.data.code || "cascade").replace(/[^a-z0-9_-]+/gi, "_");
  return `${prefix}_${code}_sample${state.expIdx}_depth${state.depth}.${ext}`;
}

function exportSummary() {
  const exp = curExp();
  const run = curRun();
  const row = curTrace()[state.depth] || [];
  const summary = {
    code: state.data.code,
    layout: state.data.layout,
    prior_error_rate: state.data.prior_error_rate,
    sample: state.expIdx,
    depth: state.depth,
    outcome: exp.outcome,
    predicted_observables: run.predicted_observables,
    true_observables: run.true_observables,
    error_weight: exp.weight,
    syndrome_weight: (exp.syndrome || []).reduce((a, b) => a + b, 0),
    support_bits: exp.support_bits,
    pauli_support: exp.pauli_support,
    logical_probs_at_depth: run.logical_probs_trace ? run.logical_probs_trace[state.depth] : null,
    mean_llr_at_depth: row.length ? d3.mean(row) : null,
    final_belief_separation: finalMarginValue(exp),
    semantic_note: "Per-qubit values are post-hoc diagnostic edge-probe readouts, not Cascade's native belief.",
  };
  downloadText(sampleFilename("summary", "json"), JSON.stringify(summary, null, 2), "application/json;charset=utf-8");
}

// ---- interaction ----------------------------------------------------------- //
function onHover(ev, q) {
  state.hoverQubit = q;
  state.inspectTarget = { type: "data", index: q };
  els.lattice.selectAll("circle.data-dot").classed("hover", (d) => d.index === q);
  drawTrace();
  renderDataInspector(q);
  const row = curTrace()[state.depth];
  const llr = row[q];
  const prob = 1 / (1 + Math.exp(llr)); // P(error) from LLR=log((1-q)/q)
  const isErr = (curExp().support_bits || []).includes(q);
  const pauli = pauliOf(q);
  let errLine;
  if (pauli == null) {
    errLine = `true error here: ${isErr ? "yes" : "no"}`;
  } else if (pauli === "I") {
    errLine = "injected Pauli: none (I)";
  } else {
    const decoded = isErr ? "decoded by this basis" : "invisible to this basis";
    errLine = `injected Pauli: ${pauli} \u2014 ${decoded}`;
  }
  els.tooltip
    .style("opacity", 1)
    .style("left", ev.clientX + 14 + "px")
    .style("top", ev.clientY + 12 + "px")
    .html(
      `<strong>data qubit ${q}</strong><br/>` +
        `probe belief P(error) = ${prob.toFixed(3)}<br/>` +
        `LLR = ${llr.toFixed(2)}<br/>` +
        errLine
    );
}

function onLeave() {
  state.hoverQubit = null;
  state.inspectTarget = null;
  els.lattice.selectAll("circle.data-dot").classed("hover", false);
  els.tooltip.style("opacity", 0);
  document.getElementById("traceTitle").textContent = "Per-qubit belief vs depth";
  renderInspectorDefault();
  drawTrace();
}

function updateStatus() {
  const exp = curExp();
  const run = curRun();
  const ok = run.success;
  const predArr = run.predicted_observables || [];
  const trueArr = run.true_observables || [];
  const obs = observableSupports();
  const useChips = state.demoMode && obs && obs.length;

  // In demo mode each observable bit becomes a clickable circle: filled = flip,
  // red ring = predicted/true mismatch, blue ring = the one highlighted on the
  // lattice. Clicking selects that observable's reduced logical representative.
  const obsRow = (label, arr, other) => {
    if (useChips && arr.length) {
      const chips = arr
        .map((b, i) => {
          const mism = other && other[i] != null && other[i] !== b;
          const cls = ["obs-chip"];
          if (b) cls.push("on");
          if (i === state.selectedObs) cls.push("sel");
          if (mism) cls.push("err");
          const title = `observable ${i} = ${b}${mism ? " (predicted/true mismatch)" : ""} - click to highlight its logical string`;
          return `<button type="button" class="${cls.join(" ")}" data-obs="${i}" title="${title}">${i}</button>`;
        })
        .join("");
      return `<div class="row obs-row"><span class="k">${label}</span><span class="v obs-chips">${chips}</span></div>`;
    }
    return `<div class="row"><span class="k">${label}</span><span class="v">[${arr.join(",")}]</span></div>`;
  };
  // Dual-basis controls: a basis picker (X / Z / both) plus, in "both" mode, a
  // commutation strip showing the GF(2) overlap parity of the selected X-logical
  // with every Z-logical -- odd only on the diagonal (same observable), so it
  // makes the "anticommute with self, commute with others" structure visible.
  const dual = state.demoMode && hasDualBases();
  const xs = dual ? observableSupportsX() : null;
  const zs = dual ? observableSupportsZ() : null;
  const basis = currentBasis();
  const iX = dual ? clampObs(state.selectedObs, xs) : 0;
  const iZ = dual ? clampObs(state.selectedObsZ, zs) : 0;

  let hint = "";
  if (dual) {
    let txt;
    if (basis === "x") txt = `observable ${iX}: weight-${(xs[iX] || []).length} X-logical string`;
    else if (basis === "z") txt = `observable ${iX}: weight-${(zs[iX] || []).length} Z-logical string`;
    else txt = `X${iX} (weight ${(xs[iX] || []).length}) and Z${iZ} (weight ${(zs[iZ] || []).length})`;
    hint = `<div class="row obs-hint"><span class="k">highlighted</span><span class="v">${txt}</span></div>`;
  } else if (useChips) {
    const selW = (obs[state.selectedObs] || []).length;
    hint = `<div class="row obs-hint"><span class="k">highlighted</span><span class="v">observable ${state.selectedObs}: weight-${selW} ${state.data.observable_basis || ""}-logical string</span></div>`;
  }

  let basisSel = "";
  if (dual) {
    const btn = (b, lab, title) =>
      `<button type="button" class="basis-btn${basis === b ? " sel" : ""}" data-basis="${b}" title="${title}">${lab}</button>`;
    basisSel =
      `<div class="row obs-row"><span class="k">logical basis</span><span class="v basis-sel">` +
      btn("x", "X", "show this observable's X-logical string") +
      btn("z", "Z", "show this observable's Z-logical string") +
      btn("both", "X\u2227Z", "show both strings and ring their shared qubits") +
      `</span></div>`;
  }

  let commRow = "";
  if (dual && basis === "both") {
    const w = symplecticParity(xs[iX] || [], zs[iZ] || []);
    let strip = "";
    if (zs.length > 1) {
      const cells = zs
        .map((_, j) => {
          const par = symplecticParity(xs[iX] || [], zs[j] || []);
          const cls = ["comm-cell"];
          if (par) cls.push("anti");
          if (j === iZ) cls.push("sel");
          const t = `X${iX} \u00b7 Z${j} = ${par} (${par ? "anticommute" : "commute"}) - click to overlay`;
          return `<button type="button" class="${cls.join(" ")}" data-cz="${j}" title="${t}">${j}</button>`;
        })
        .join("");
      strip = `<div class="row obs-row"><span class="k">X${iX} \u00b7 Z<sub>j</sub></span><span class="v comm-strip">${cells}</span></div>`;
    }
    commRow = strip +
      `<div class="row obs-hint"><span class="k">overlap parity</span><span class="v">X${iX} \u2229 Z${iZ} is ${w ? "odd \u21d2 anticommute" : "even \u21d2 commute"}</span></div>`;
  }

  els.status.innerHTML = `
    <div class="row"><span class="k">native outcome</span>
      <span class="badge ${ok ? "good" : "bad"}">${ok ? "logical success" : "logical error"}</span></div>
    ${obsRow("predicted observables", predArr, trueArr)}
    ${obsRow("true observables", trueArr, predArr)}
    ${hint}
    ${basisSel}
    ${commRow}
    <div class="row"><span class="k">injected error weight</span><span class="v">${exp.weight}</span></div>
    <div class="row"><span class="k">syndrome weight</span><span class="v">${(exp.syndrome || []).reduce((a, b) => a + b, 0)}</span></div>
    <div class="row"><span class="k">${state.data.axis_label}</span><span class="v">${state.depth} / ${state.data.max_iter}</span></div>`;

  if (useChips) {
    els.status.querySelectorAll(".obs-chip").forEach((el) => {
      el.addEventListener("click", () => selectObservable(+el.dataset.obs));
    });
  }
  if (dual) {
    els.status.querySelectorAll(".basis-btn").forEach((el) => {
      el.addEventListener("click", () => setLogicalBasis(el.dataset.basis));
    });
    els.status.querySelectorAll(".comm-cell").forEach((el) => {
      el.addEventListener("click", () => selectObservableZ(+el.dataset.cz));
    });
  }
  renderNarration();
  renderDemoGuide();
}

function setDepth(d) {
  state.depth = Math.max(0, Math.min(state.data.max_iter, d));
  applyDepth();
  updateStatus();
}

function togglePlay() {
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
    els.playBtn.textContent = "Play";
    return;
  }
  els.playBtn.textContent = "Pause";
  state.timer = setInterval(() => {
    let next = state.depth + 1;
    if (next > state.data.max_iter) next = 0;
    setDepth(next);
  }, PLAY_INTERVAL_MS);
}

function jumpToFirstFailure() {
  if (!state.data) return;
  const idx = state.data.experiments.findIndex((e) => e.outcome === "logical error");
  if (idx >= 0) selectExperiment(idx);
}

function jumpToBestCurated() {
  const items = curatedCandidates();
  const item = items.find((x) => x.key === "failure") || items.find((x) => x.key === "low-margin") || items[0];
  if (item) selectExperiment(item.idx);
}

// ---- wiring ---------------------------------------------------------------- //
els.codeSelect.addEventListener("change", (e) => loadFamily(+e.target.value));
els.pSelect.addEventListener("change", (e) => loadFamily(state.familyIdx, +e.target.value));
els.filterSelect.addEventListener("change", (e) => {
  state.filter = e.target.value;
  populateExpSelect();
  selectExperiment(state.expIdx);
});
els.expSelect.addEventListener("change", (e) => selectExperiment(+e.target.value));
els.prevBtn.addEventListener("click", () => gotoSample(-1));
els.nextBtn.addEventListener("click", () => gotoSample(1));
els.depthSlider.addEventListener("input", (e) => setDepth(+e.target.value));
els.playBtn.addEventListener("click", togglePlay);
els.stepBtn.addEventListener("click", () =>
  setDepth(state.depth >= state.data.max_iter ? 0 : state.depth + 1)
);
els.toggleTruth.addEventListener("change", applyTruth);
els.toggleSyndrome.addEventListener("change", applySyndrome);
if (els.toggleDemo) els.toggleDemo.addEventListener("change", (e) => setDemoMode(e.target.checked));
if (els.demoFirstFailureBtn) els.demoFirstFailureBtn.addEventListener("click", jumpToFirstFailure);
if (els.demoBestExampleBtn) els.demoBestExampleBtn.addEventListener("click", jumpToBestCurated);
if (els.exportLatticeBtn) els.exportLatticeBtn.addEventListener("click", () => downloadSvg(els.lattice.node(), sampleFilename("lattice", "svg")));
if (els.exportTraceBtn) els.exportTraceBtn.addEventListener("click", () => downloadSvg(els.tracePlot.node(), sampleFilename("trace", "svg")));
if (els.exportMarginBtn) els.exportMarginBtn.addEventListener("click", () => downloadSvg(els.marginPlot.node(), sampleFilename("separation", "svg")));
if (els.exportLogicalBtn) els.exportLogicalBtn.addEventListener("click", () => downloadSvg(els.logicalPlot.node(), sampleFilename("logical", "svg")));
if (els.exportSummaryBtn) els.exportSummaryBtn.addEventListener("click", exportSummary);
window.addEventListener("resize", () => {
  drawTrace();
  drawMargin();
  drawLogical();
});
window.addEventListener("keydown", (e) => {
  const tag = document.activeElement && document.activeElement.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.key === "ArrowRight") setDepth(state.depth >= state.data.max_iter ? 0 : state.depth + 1);
  else if (e.key === "ArrowLeft") setDepth(state.depth <= 0 ? state.data.max_iter : state.depth - 1);
  else if (e.key === "ArrowDown") gotoSample(1);
  else if (e.key === "ArrowUp") gotoSample(-1);
  else return;
  e.preventDefault();
});

boot().catch((err) => {
  document.getElementById("status").innerHTML =
    `<span class="badge bad">failed to load</span><br/><small>${err}</small>`;
  console.error(err);
});

/* Cascade - probe belief on the code embedding (relay-style, depth axis).
 *
 * Renders the surface-code "lattice" layout and animates the post-hoc edge-probe
 * per-qubit belief (LLR-scaled) across network depth. The per-qubit value is a
 * diagnostic readout on frozen features, not the decoder's internal belief; depth
 * is a feedforward sweep, not an iterative fixed point. See the semantics panel.
 */

const PLAY_INTERVAL_MS = 900;
const DEFAULT_DOMAIN = 4.0;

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
  codePill: document.getElementById("codePill"),
  status: document.getElementById("status"),
  warnings: document.getElementById("warnings"),
  legend: document.getElementById("legend"),
  markers: document.getElementById("markers"),
  lattice: d3.select("#lattice"),
  tracePlot: d3.select("#tracePlot"),
  traceHint: document.getElementById("traceHint"),
  marginPlot: d3.select("#marginPlot"),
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

// ---- bootstrapping --------------------------------------------------------- //
// The manifest may register the same code family at several physical error
// rates p. Group entries by family for the code selector and expose the
// available p values as a separate noise-rate selector.
async function boot() {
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
  els.codePill.textContent = `${state.data.layout} | d=${state.data.distance} | p=${state.data.prior_error_rate}`;
  els.depthLabel.textContent = state.data.axis_label || "network depth";
  els.depthSlider.max = state.data.max_iter;
  els.depthSlider.value = 0;

  // experiment dropdown (respects the success/failure filter)
  populateExpSelect();

  renderWarnings();
  renderLegend();
  renderMarkers();
  drawLattice();
  drawTrace();
  drawMargin();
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
  els.expSelect.value = i;
  applyDepth();
  applySyndrome();
  applyTruth();
  updateStatus();
  drawTrace();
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
      .attr("points", (d) => plaqPoints(d, dc).map((p) => p.join(",")).join(" "));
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
      .attr("r", 0.07);
  centerDots(state.data.z_stabilizers, "z");
  centerDots(state.data.x_stabilizers, "x");

  // logical operator representative: halos on its support + a guide path.
  const lpts = (state.data.logical_x_support || []).map((i) => dc[i]).filter(Boolean);
  if (lpts.length) {
    gLog
      .selectAll("circle.logical-halo")
      .data(lpts)
      .join("circle")
      .attr("class", "logical-halo")
      .attr("cx", (p) => p[0])
      .attr("cy", (p) => p[1])
      .attr("r", 0.42);
    if (lpts.length > 1) {
      const sorted = lpts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      gLog
        .append("polyline")
        .attr("class", "logical-line")
        .attr("points", sorted.map((p) => p.join(",")).join(" "));
    }
  }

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
      .attr("height", 2 * BB_STAB_HALFSIDE);
  drawStabs(state.data.z_stabilizers, "z");
  drawStabs(state.data.x_stabilizers, "x");

  // Min-weight logical representative: halos on its data-qubit support.
  const lpts = (state.data.logical_x_support || []).map((i) => dc[i]).filter(Boolean);
  gLog
    .selectAll("circle.logical-halo")
    .data(lpts)
    .join("circle")
    .attr("class", "logical-halo")
    .attr("cx", (p) => p[0])
    .attr("cy", (p) => p[1])
    .attr("r", 0.5);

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

// ---- interaction ----------------------------------------------------------- //
function onHover(ev, q) {
  state.hoverQubit = q;
  els.lattice.selectAll("circle.data-dot").classed("hover", (d) => d.index === q);
  drawTrace();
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
  els.lattice.selectAll("circle.data-dot").classed("hover", false);
  els.tooltip.style("opacity", 0);
  document.getElementById("traceTitle").textContent = "Per-qubit belief vs depth";
  drawTrace();
}

function updateStatus() {
  const exp = curExp();
  const run = curRun();
  const ok = run.success;
  const pred = (run.predicted_observables || []).join(",");
  const truth = (run.true_observables || []).join(",");
  els.status.innerHTML = `
    <div class="row"><span class="k">native outcome</span>
      <span class="badge ${ok ? "good" : "bad"}">${ok ? "logical success" : "logical error"}</span></div>
    <div class="row"><span class="k">predicted observables</span><span class="v">[${pred}]</span></div>
    <div class="row"><span class="k">true observables</span><span class="v">[${truth}]</span></div>
    <div class="row"><span class="k">injected error weight</span><span class="v">${exp.weight}</span></div>
    <div class="row"><span class="k">syndrome weight</span><span class="v">${(exp.syndrome || []).reduce((a, b) => a + b, 0)}</span></div>
    <div class="row"><span class="k">${state.data.axis_label}</span><span class="v">${state.depth} / ${state.data.max_iter}</span></div>`;
  renderNarration();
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
window.addEventListener("resize", () => {
  drawTrace();
  drawMargin();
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

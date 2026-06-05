"""Build a relay-style "belief on the embedding" web data file from a trained
Cascade checkpoint + a frozen diagnostic edge probe.

The output JSON mirrors ``relay/docs/data/*.json`` so a ported D3 viewer renders
it unchanged. Instead of relay's per-*iteration* BP posterior LLR, we animate the
post-hoc edge-probe per-qubit error belief across network **depth** (depth plays
the role BP's iteration plays in relay).

HONEST SEMANTICS (enforced by labels in the payload):
- The per-qubit value is a POST-HOC diagnostic probe readout on frozen features,
  NOT the decoder's internal belief.
- The animation axis is network depth -- a feedforward sweep, NOT an iterative
  fixed point; values need not converge monotonically.
- The native Cascade output is predicted logical observable flips; the per-qubit
  field is only a representative diagnostic.

No Cascade weights are trained or modified here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from .config import VisualizationConfig
from .trace import CascadeTraceExtractor

LLR_CLAMP = 15.0

SEMANTIC_WARNINGS = [
    "Per-qubit values are a POST-HOC diagnostic probe readout on frozen Cascade "
    "features, not the decoder's internal belief.",
    "The animation axis is NETWORK DEPTH (a single feedforward sweep), not an "
    "iterative fixed point; values need not converge monotonically with depth.",
    "The native Cascade output is the predicted logical observable flips; the "
    "per-qubit field is a representative diagnostic explanation only.",
]

# Top-level keys the ported relay frontend relies on; used by schema checks.
RELAY_REQUIRED_KEYS = (
    "code", "label", "layout", "distance", "n_data", "data_qubits",
    "x_stabilizers", "z_stabilizers", "logical_x_support", "logical_z_support",
    "decoders", "decoder_labels", "max_iter", "experiments",
)


def belief_to_llr(q: np.ndarray, clamp: float = LLR_CLAMP) -> np.ndarray:
    """Map a probe error-belief ``q = P(error)`` to a relay-style LLR.

    ``LLR = log((1 - q) / q)`` so error-likely qubits (``q > 0.5``) get a
    negative LLR (red in relay's diverging colormap) and clean qubits get a
    positive LLR (blue), matching relay's sign convention exactly.
    """
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.clip(np.log((1.0 - q) / q), -clamp, clamp)


def belief_labels(edge_target: str) -> dict:
    """Honest, target-aware display labels for the belief field.

    ``representative_recovery`` reads as "belief about the decoder's correction
    support"; ``true_error`` reads as "belief about the actually injected error".
    Both are post-hoc diagnostic readouts, never the decoder's internal belief.
    """
    if edge_target == "representative_recovery":
        legend_low, legend_high = "correction-likely", "clean"
        noun = "the decoder's correction"
        note = (
            "This probe targets the REPRESENTATIVE RECOVERY (a canonical correction "
            "consistent with the syndrome): 'belief' = P(qubit in the decoder's "
            "correction support), which may differ from the injected error by a "
            "stabilizer (code degeneracy). The black rings mark the actual injected error."
        )
    else:
        legend_low, legend_high = "error-likely", "clean"
        noun = "the actual error"
        note = (
            "This probe targets the TRUE ERROR: 'belief' = P(qubit in the actually "
            "injected error). Syndrome degeneracy can keep this soft (below 0.5) even "
            "for genuine error qubits."
        )
    return {
        "value_label": (
            f"post-hoc probe belief P(data qubit in {noun}), "
            f"LLR-scaled (red = {legend_low}, blue = {legend_high})"
        ),
        "legend_low": legend_low,
        "legend_high": legend_high,
        "target_note": note,
    }


def _logical_support(mat) -> list:
    """Data-qubit indices in a (possibly multi-row) logical operator matrix.

    Surface ``canonical_lx``/``canonical_lz`` are shaped ``(1, n_data)``; we take
    the union over rows so the result is the data-qubit support, never row ids.
    """
    a = np.asarray(mat)
    flat = a.reshape(-1) if a.ndim == 1 else (a.reshape(a.shape[0], -1).sum(axis=0) > 0)
    return [int(j) for j in np.nonzero(np.asarray(flat).reshape(-1))[0]]


def _one_logical_support(mat) -> list:
    """Data-qubit support of ONE representative (min-weight) logical operator.

    Surface logicals are ``(1, n)`` (returned as-is). BB ``logicals.logical_x`` is
    ``(k, n)``; we pick the minimum-weight nonzero row so the viewer draws a
    single clean representative string, not the union over all k logicals.
    """
    a = np.asarray(mat, dtype=np.uint8) & 1
    if a.ndim == 1:
        return [int(j) for j in np.nonzero(a)[0]]
    if a.shape[0] == 0:
        return []
    weights = a.sum(axis=1)
    nz = np.nonzero(weights)[0]
    if nz.size == 0:
        return []
    row = int(nz[int(np.argmin(weights[nz]))])
    return [int(j) for j in np.nonzero(a[row])[0]]


def _bb_embed_shifts(hx, hz, ell, m):
    """Per-sublattice integer cell-shifts ``(aL, aR, aZ)`` that make a BB code's
    Tanner bonds maximally local on the ``(2l) x (2m)`` checkerboard torus.

    The X-check plane is the gauge origin (``aX = (0, 0)``). For each shift we
    place ``L(i, j)`` at ``(2((i+aLx)%l), 2((j+aLy)%m))`` and ``R(i, j)`` at the
    odd/odd image, then count how many of the weight-6 check's bonds land at
    nearest-neighbour distance (length 1). Each BB stabiliser polynomial has the
    form ``(adjacent pair) + (one far term)``, so at most 2 of its 3 bonds per
    data block can be NN -- a ceiling of 4 NN + 2 far per check. We greedily lock
    the X-check optimum (it is symmetric in L/R), then shift the Z-check plane to
    recover its own 4 NN. For the gross-code family this yields the relay layout
    (4 unit bonds + 2 long wrap-arounds per check) exactly.
    """
    hm = ell * m
    PXh, PYh = float(ell), float(m)  # half-periods (period = 2*ell, 2*m)

    def cell(q):
        return divmod(int(q) % hm, m)

    def members(hrow):
        idx = np.nonzero(hrow)[0]
        return ([cell(q) for q in idx if q < hm], [cell(q) for q in idx if q >= hm])

    LX, RX = members(hx[0])  # X-check row 0 -> algebraic cell (0, 0)
    LZ, RZ = members(hz[0])  # Z-check row 0 -> algebraic cell (0, 0)

    def is_nn(gx, gy, cx, cy):
        dx = (gx - cx + PXh) % (2 * PXh) - PXh
        dy = (gy - cy + PYh) % (2 * PYh) - PYh
        return dx * dx + dy * dy <= 1.0001

    def posL(c, a):
        return (2 * ((c[0] + a[0]) % ell), 2 * ((c[1] + a[1]) % m))

    def posR(c, a):
        return (2 * ((c[0] + a[0]) % ell) + 1, 2 * ((c[1] + a[1]) % m) + 1)

    cells = [(dx, dy) for dx in range(ell) for dy in range(m)]
    nnXL = {a: sum(is_nn(*posL(c, a), 0, 1) for c in LX) for a in cells}
    nnXR = {a: sum(is_nn(*posR(c, a), 0, 1) for c in RX) for a in cells}
    maxL, maxR = max(nnXL.values()), max(nnXR.values())
    candL = [a for a in cells if nnXL[a] == maxL]
    candR = [a for a in cells if nnXR[a] == maxR]

    best = None
    for aL in candL:
        for aR in candR:
            for aZ in cells:
                zcx, zcy = 2 * (aZ[0] % ell) + 1, 2 * (aZ[1] % m)
                nz = (sum(is_nn(*posL(c, aL), zcx, zcy) for c in LZ)
                      + sum(is_nn(*posR(c, aR), zcx, zcy) for c in RZ))
                score = maxL + maxR + nz
                if best is None or score > best[0]:
                    best = (score, aL, aR, aZ)
    return best[1], best[2], best[3]


def _bb_relay_geometry(geometry) -> dict:
    """qldpc-bp-dynamics-style BB embedding: a ``(2l) x (2m)`` checkerboard torus.

    Cascade's BB codes ARE the standard gross-code family (``A = x^3+y+y^2``,
    ``B = y^3+x+x^2`` on the same ``(l, m)`` as the relay bb72/gross instances --
    i.e. the *same code*, not merely an isomorphic one). The only freedom is the
    2D placement, so we choose per-sublattice shifts (:func:`_bb_embed_shifts`)
    that make 4 of each weight-6 check's bonds nearest-neighbour and the other 2
    the long wrap-arounds, reproducing the relay layout. Qubit/check INDICES and
    the Tanner membership are taken verbatim from this checkpoint's ``H_X``/``H_Z``
    and are unchanged -- only the drawn positions move, so beliefs stay attached
    to the right qubits. Edges are drawn to the nearest torus image; ``long`` flags
    the (non-NN) wrap-around bonds the viewer fades.
    """
    spec = geometry.spec
    ell, m = int(spec.ell), int(spec.m)
    n = int(spec.n)
    hm = ell * m
    hx = np.asarray(geometry.hx, dtype=np.uint8) & 1
    hz = np.asarray(geometry.hz, dtype=np.uint8) & 1
    period_x, period_y = 2 * ell, 2 * m
    aL, aR, aZ = _bb_embed_shifts(hx, hz, ell, m)

    def _cell(q):
        half, rem = divmod(int(q), hm)
        x, y = divmod(rem, m)
        return half, x, y

    def _data_xy(q):
        half, x, y = _cell(q)
        if half == 0:
            return (2 * ((x + aL[0]) % ell), 2 * ((y + aL[1]) % m))
        return (2 * ((x + aR[0]) % ell) + 1, 2 * ((y + aR[1]) % m) + 1)

    def _wrap(cx, cy, tx, ty):
        ex, ey, wx, wy = tx, ty, 0, 0
        while ex - cx > ell:
            ex -= period_x
            wx -= 1
        while ex - cx < -ell:
            ex += period_x
            wx += 1
        while ey - cy > m:
            ey -= period_y
            wy += 1
        while ey - cy < -m:
            ey += period_y
            wy -= 1
        is_long = (ex - cx) ** 2 + (ey - cy) ** 2 > 2.25
        return ex, ey, wx, wy, bool(is_long)

    data_qubits = []
    for q in range(n):
        half, x, y = _cell(q)
        qx, qy = _data_xy(q)
        data_qubits.append({
            "index": q, "x": float(qx), "y": float(qy),
            "block": "L" if half == 0 else "R", "cell_i": qx // 2, "cell_j": qy // 2,
        })

    x_stabilizers, z_stabilizers, edges = [], [], []
    for r in range(hm):
        x, y = divmod(r, m)
        cx, cy = 2 * x, 2 * y + 1
        members = [int(j) for j in np.nonzero(hx[r])[0]]
        x_stabilizers.append({"index": r, "x": float(cx), "y": float(cy), "data_qubits": members})
        for q in members:
            qx, qy = _data_xy(q)
            ex, ey, wx, wy, lg = _wrap(cx, cy, qx, qy)
            blk = "L" if q < hm else "R"
            edges.append({"kind": "x", "stab": r, "qubit": q, "block": blk,
                          "poly": "A" if blk == "L" else "B",
                          "x1": float(cx), "y1": float(cy), "x2": float(ex), "y2": float(ey),
                          "wrap_x": wx, "wrap_y": wy, "wrap": bool(wx or wy), "long": lg})
    for r in range(hm):
        x, y = divmod(r, m)
        cx, cy = 2 * ((x + aZ[0]) % ell) + 1, 2 * ((y + aZ[1]) % m)
        members = [int(j) for j in np.nonzero(hz[r])[0]]
        z_stabilizers.append({"index": r, "x": float(cx), "y": float(cy), "data_qubits": members})
        for q in members:
            qx, qy = _data_xy(q)
            ex, ey, wx, wy, lg = _wrap(cx, cy, qx, qy)
            blk = "L" if q < hm else "R"
            edges.append({"kind": "z", "stab": r, "qubit": q, "block": blk,
                          "poly": "B" if blk == "L" else "A",
                          "x1": float(cx), "y1": float(cy), "x2": float(ex), "y2": float(ey),
                          "wrap_x": wx, "wrap_y": wy, "wrap": bool(wx or wy), "long": lg})

    return {
        "layout": "bb",
        "distance": int(spec.expected_d or 0),
        "n_data": n,
        "n_x_stab": hm,
        "n_z_stab": hm,
        "data_qubits": data_qubits,
        "x_stabilizers": x_stabilizers,
        "z_stabilizers": z_stabilizers,
        "logical_x_support": _one_logical_support(geometry.logicals.logical_x),
        "logical_z_support": _one_logical_support(geometry.logicals.logical_z),
        "lattice_l": ell,
        "lattice_m": m,
        "embedding_edges": edges,
    }


def _surface_relay_geometry(code) -> dict:
    """Relay-schema geometry from a ``RotatedSurfaceCode`` (exact membership)."""
    data = np.asarray(code.data_coords, dtype=float)
    xs = np.asarray(code.x_stab_coords, dtype=float)
    zs = np.asarray(code.z_stab_coords, dtype=float)
    hx = (np.asarray(code.hx, dtype=np.uint8) & 1)
    hz = (np.asarray(code.hz, dtype=np.uint8) & 1)
    data_qubits = [
        {"index": int(i), "x": float(data[i, 0]), "y": float(data[i, 1])}
        for i in range(data.shape[0])
    ]
    x_stabilizers = [
        {"index": int(i), "x": float(xs[i, 0]), "y": float(xs[i, 1]),
         "data_qubits": [int(j) for j in np.nonzero(hx[i])[0]]}
        for i in range(xs.shape[0])
    ]
    z_stabilizers = [
        {"index": int(i), "x": float(zs[i, 0]), "y": float(zs[i, 1]),
         "data_qubits": [int(j) for j in np.nonzero(hz[i])[0]]}
        for i in range(zs.shape[0])
    ]
    return {
        "layout": "lattice",
        "distance": int(code.distance),
        "n_data": int(data.shape[0]),
        "n_x_stab": int(xs.shape[0]),
        "n_z_stab": int(zs.shape[0]),
        "data_qubits": data_qubits,
        "x_stabilizers": x_stabilizers,
        "z_stabilizers": z_stabilizers,
        "logical_x_support": _logical_support(code.canonical_lx),
        "logical_z_support": _logical_support(code.canonical_lz),
    }


def _syndrome_basis(task, code) -> str:
    """Which stabilizer family the detector syndrome indexes ('x' or 'z')."""
    cm = (np.asarray(task.check_matrix, dtype=np.uint8) & 1)
    for name, h in (("z", code.hz), ("x", code.hx)):
        h = np.asarray(h, dtype=np.uint8) & 1
        if cm.shape == h.shape and np.array_equal(cm, h):
            return name
    return "active"


def _experiment_from_trace(idx: int, trace, n_layers: int) -> dict:
    s = trace.sample
    syndrome = np.asarray(s["syndrome"], dtype=np.uint8)
    true_err = s.get("true_error")
    beliefs = [np.asarray(layer.edge_probe_prob, dtype=float) for layer in trace.layers]
    posterior = np.stack([belief_to_llr(b) for b in beliefs], axis=0)  # [n_layers, n_data]
    final_q = beliefs[-1]
    final_dec = (final_q > 0.5).astype(int)
    obs_pred = np.asarray(s["observables_pred"], dtype=np.uint8)
    obs_true = None if s.get("observables_true") is None else np.asarray(s["observables_true"], dtype=np.uint8)
    success = None if obs_true is None else bool(np.array_equal(obs_pred, obs_true))
    support = [] if true_err is None else [int(j) for j in np.nonzero(np.asarray(true_err))[0]]

    # Depolarizing overlay: partition the injected Pauli error by type so the
    # viewer can mark X-only (basis-invisible), Y (correlated across both bases),
    # and Z-only (basis-visible) qubits. None for the native bit-flip channel.
    pauli = s.get("pauli_types")
    if pauli is None:
        pauli_support = None
    else:
        pauli = np.asarray(pauli)
        pauli_support = {
            "x": [int(j) for j in np.nonzero(pauli == 1)[0]],
            "y": [int(j) for j in np.nonzero(pauli == 2)[0]],
            "z": [int(j) for j in np.nonzero(pauli == 3)[0]],
        }

    run = {
        "decoder_kind": "cascade_probe",
        "coeff_seed": 0,
        "coeff_seed_offset": 0,
        "memory_strengths": None,
        "posterior_trace": np.round(posterior, 4).tolist(),
        "final_decoding": [int(v) for v in final_dec],
        "final_belief": [round(float(v), 4) for v in final_q],
        "final_correction_weight": int(final_dec.sum()),
        "heavier_than_original_error": bool(true_err is not None and int(final_dec.sum()) > len(support)),
        "logical_success": success,
        "success": bool(success) if success is not None else False,
        "iterations": int(n_layers - 1),
        "predicted_observables": [int(v) for v in obs_pred],
        "true_observables": None if obs_true is None else [int(v) for v in obs_true],
    }
    return {
        "mode": "sampled",
        "core_seed": int(idx),
        "hx_row": None,
        "weight": len(support),
        "support_bits": support,
        "flipped_bits": support,
        "pauli_support": pauli_support,
        "syndrome": [int(v) for v in syndrome],
        "outcome": ("success" if success else "logical error") if success is not None else "unknown",
        "decoder_runs": {"cascade_probe": [run]},
    }


def build_belief_data(
    checkpoint_path: str,
    code_id: str,
    edge_probe_path: str,
    *,
    code_family: str = "surface",
    p: Optional[float] = None,
    num_samples: int = 8,
    seed: int = 0,
    device: str = "auto",
    use_ema: bool = True,
    noise_channel: str = "bitflip",
) -> dict:
    """Run a checkpoint + frozen edge probe and return a relay-schema payload."""
    if code_family not in ("surface", "bb"):
        raise NotImplementedError(
            f"belief_site supports code_family in {{'surface','bb'}}, got {code_family!r}"
        )
    if noise_channel not in ("bitflip", "depolarizing"):
        raise ValueError(f"noise_channel must be 'bitflip' or 'depolarizing', got {noise_channel!r}")
    if noise_channel == "depolarizing" and code_family != "bb":
        raise NotImplementedError("depolarizing belief_site builds are implemented for BB codes only")
    viz = VisualizationConfig(
        checkpoint_path=checkpoint_path,
        code_id=code_id,
        code_family=code_family,
        output_dir="(belief_site)",  # unused: extract() returns in-memory traces
        sample_source="dataset",
        p=p,
        num_samples=num_samples,
        seed=seed,
        noise_channel=noise_channel,
        layer_selection="blocks",
        save_node_energy=False,
        save_node_delta_energy=False,
        save_node_pca3=False,
        save_directional_flow=False,
        save_topk_messages=0,
        logical_evidence_mode="final_only",
        save_representative_recovery=False,
        base_recovery_backend="none",
        edge_probe_path=edge_probe_path,
        save_edge_probe=True,
        save_soft_residual_defects=False,
        save_attribution=False,
        attribution_method="none",
        render_static_png=False,
        render_html=False,
        device=device,
        use_ema=use_ema,
    )
    extractor = CascadeTraceExtractor(viz)
    traces = extractor.extract()
    if not traces or not traces[0].layers or traces[0].layers[0].edge_probe_prob is None:
        raise RuntimeError("edge-probe beliefs missing; check edge_probe_path matches the checkpoint")

    if code_family == "bb":
        geom = _bb_relay_geometry(extractor.source.geometry)
        _task_basis = getattr(extractor.source.task, "basis", extractor.config.model.task_basis)
        syndrome_basis = "x" if _task_basis == "z" else "z"
    else:
        code = extractor.source.task.code
        geom = _surface_relay_geometry(code)
        syndrome_basis = _syndrome_basis(extractor.source.task, code)
    n_layers = len(traces[0].layers)
    p_eff = float(viz.p) if viz.p is not None else float(extractor.config.noise.p)

    experiments = [_experiment_from_trace(i, tr, n_layers) for i, tr in enumerate(traces)]
    # Curate like relay: surface one success and one logical-error case first.
    succ = [e for e in experiments if e["outcome"] == "success"]
    fail = [e for e in experiments if e["outcome"] == "logical error"]
    rest = [e for e in experiments if e["outcome"] not in ("success", "logical error")]
    ordered = ([succ[0]] if succ else []) + ([fail[0]] if fail else [])
    seen = {id(e) for e in ordered}
    ordered += [e for e in (succ + fail + rest) if id(e) not in seen]

    # Adaptive diverging color domain: probe LLRs span a smaller range than BP's,
    # so a fixed domain would wash out the (genuine) error/clean separation. Use a
    # symmetric high-percentile of |LLR| across all frames, floored for stability.
    all_llr = np.concatenate([
        np.asarray(e["decoder_runs"]["cascade_probe"][0]["posterior_trace"], dtype=float).reshape(-1)
        for e in experiments
    ]) if experiments else np.array([1.0])
    color_domain = float(np.clip(np.percentile(np.abs(all_llr), 96.0), 2.0, LLR_CLAMP))

    probe_meta = getattr(extractor.edge_probe, "meta", {}) or {}
    edge_target = str(probe_meta.get("edge_target") or "true_error")
    labels = belief_labels(edge_target)
    value_label = labels["value_label"]
    legend_low, legend_high = labels["legend_low"], labels["legend_high"]
    target_note = labels["target_note"]

    # Depolarizing (XYZ-correlated) framing: which Pauli letters the active basis
    # actually detects, and an honest note that the decoder homes in on that
    # single-basis component while the conjugate component is handled elsewhere.
    extra_warnings: list = []
    detectable_paulis = None
    if noise_channel == "depolarizing":
        _basis = getattr(extractor.source.task, "basis", "z")
        # basis 'z' decodes the Z-component (Y or Z); basis 'x' decodes X or Y.
        detectable_paulis = ["y", "z"] if _basis == "z" else ["x", "y"]
        invisible = "X" if _basis == "z" else "Z"
        q = round(2.0 * p_eff / 3.0, 4)
        extra_warnings.append(
            "DEPOLARIZING channel: each qubit is I, or X/Y/Z each w.p. p/3. This "
            f"single-basis decoder detects only the {'Z' if _basis == 'z' else 'X'}-component "
            f"(Y or {'Z' if _basis == 'z' else 'X'} errors), an effective bit-flip rate of "
            f"2p/3 \u2248 {q}. {invisible}-only errors are invisible to this basis (handled by the "
            "conjugate decoder); Y errors are correlated across both bases."
        )
    label = f"Cascade {code_id}: post-hoc probe belief over network depth"
    if noise_channel == "depolarizing":
        label = f"Cascade {code_id} (depolarizing): post-hoc probe belief over network depth"
    payload = {
        "code": f"{code_id}_cascade",
        "label": label,
        "noise_channel": noise_channel,
        "detectable_paulis": detectable_paulis,
        **geom,
        "decoders": ["cascade_probe"],
        "decoder_labels": {"cascade_probe": "Cascade (post-hoc probe belief)"},
        "decoder_coeff_seed_offsets": {"cascade_probe": [0]},
        "prior_error_rate": p_eff,
        "max_iter": int(n_layers - 1),
        "alpha": None,
        "core_seeds": [e["core_seed"] for e in ordered],
        # Honest framing consumed by the viewer:
        "axis_label": "network depth",
        "value_label": value_label,
        "legend_low": legend_low,
        "legend_high": legend_high,
        "edge_target": edge_target,
        "color_domain": color_domain,
        "is_cascade": True,
        "syndrome_basis": syndrome_basis,
        "checkpoint_path": str(checkpoint_path),
        "edge_probe_path": str(edge_probe_path),
        "edge_probe_val_metrics": probe_meta.get("val_metrics"),
        "semantic_warnings": list(SEMANTIC_WARNINGS) + [target_note] + extra_warnings,
        "experiments": ordered,
    }
    return payload


def check_relay_schema(payload: dict) -> None:
    """Raise if the payload is missing keys the relay frontend requires."""
    missing = [k for k in RELAY_REQUIRED_KEYS if k not in payload]
    if missing:
        raise ValueError(f"belief payload missing relay-required keys: {missing}")
    for stab in payload["x_stabilizers"] + payload["z_stabilizers"]:
        if not stab.get("data_qubits"):
            raise ValueError(f"stabilizer {stab.get('index')} has empty data_qubits membership")
    run = payload["experiments"][0]["decoder_runs"]["cascade_probe"][0]
    trace = np.asarray(run["posterior_trace"], dtype=float)
    if trace.shape != (payload["max_iter"] + 1, payload["n_data"]):
        raise ValueError(
            f"posterior_trace shape {trace.shape} != (max_iter+1, n_data)="
            f"{(payload['max_iter'] + 1, payload['n_data'])}"
        )


def write_belief_data(payload: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    return out_path

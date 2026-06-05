"""Tests for the relay-style "belief on the embedding" builder (belief_site).

Covers the pure helpers (LLR conversion, logical-support extraction, honest
target-aware labels), the BB checkerboard-torus geometry export, the depolarizing
(XYZ) Pauli partition, the multi-p/noise manifest grouping, and an end-to-end
build on a tiny surface-d3 checkpoint + frozen edge probe (relay-schema parity).
"""

import json
import types

import numpy as np

from qldpc_bench.decoders.cascade.bb import BBCodeGeometry
from qldpc_bench.decoders.cascade.config import (
    CascadeExperimentConfig,
    CascadeModelConfig,
    NoiseConfig,
)
from qldpc_bench.decoders.cascade.train import train
from qldpc_bench.decoders.cascade_visualization.belief_site import (
    LLR_CLAMP,
    RELAY_REQUIRED_KEYS,
    belief_labels,
    belief_to_llr,
    build_belief_data,
    check_relay_schema,
    _bb_relay_geometry,
    _experiment_from_trace,
    _logical_support,
)
from qldpc_bench.decoders.cascade_visualization.cli import _assemble_belief_site
from qldpc_bench.decoders.cascade_visualization.config import ProbeTrainingConfig
from qldpc_bench.decoders.cascade_visualization.edge_probe import fit_edge_probes


# --------------------------------------------------------------------------- #
# Pure-helper unit tests (no training)
# --------------------------------------------------------------------------- #
def test_belief_to_llr_sign_clamp_and_symmetry():
    # q = P(error): high q -> error-likely -> negative LLR (red); low q -> blue.
    assert belief_to_llr(0.99) < 0
    assert belief_to_llr(0.01) > 0
    assert abs(belief_to_llr(0.5)) < 1e-9
    # antisymmetric about q=0.5
    assert np.isclose(belief_to_llr(0.2), -belief_to_llr(0.8))
    # extremes are eps-clipped (q in [1e-6, 1-1e-6]) and bounded by the clamp.
    eps_llr = np.log((1.0 - 1e-6) / 1e-6)  # ~13.82, below LLR_CLAMP
    assert np.isclose(belief_to_llr(0.0), eps_llr)
    assert np.isclose(belief_to_llr(1.0), -eps_llr)
    arr = belief_to_llr(np.array([0.0, 0.5, 1.0]))
    assert arr.shape == (3,)
    assert np.all(np.abs(arr) <= LLR_CLAMP)
    assert arr[0] > 0 and arr[2] < 0


def test_logical_support_returns_data_qubit_indices_not_row_ids():
    # A (1, n_data) logical operator: nonzero must be COLUMN (data qubit) ids.
    n_data = 9
    lx = np.zeros((1, n_data), dtype=np.uint8)
    lx[0, [0, 3, 6]] = 1
    assert _logical_support(lx) == [0, 3, 6]
    # 1-D input behaves identically.
    assert _logical_support(lx.reshape(-1)) == [0, 3, 6]
    # multi-row operator -> union over rows, still column ids.
    multi = np.zeros((2, n_data), dtype=np.uint8)
    multi[0, 1] = 1
    multi[1, 4] = 1
    assert _logical_support(multi) == [1, 4]


def test_belief_labels_are_target_aware_and_honest():
    err = belief_labels("true_error")
    rec = belief_labels("representative_recovery")
    assert err["legend_low"] == "error-likely"
    assert "actual error" in err["value_label"]
    assert "TRUE ERROR" in err["target_note"]
    assert rec["legend_low"] == "correction-likely"
    assert "decoder's correction" in rec["value_label"]
    assert "REPRESENTATIVE RECOVERY" in rec["target_note"]
    # both stay explicitly post-hoc / diagnostic
    for lab in (err, rec):
        assert lab["value_label"].startswith("post-hoc probe belief")
        assert lab["legend_high"] == "clean"


# --------------------------------------------------------------------------- #
# End-to-end build on a tiny checkpoint
# --------------------------------------------------------------------------- #
def _train_tiny(tmp_path, depth=2):
    cfg = CascadeExperimentConfig(
        model=CascadeModelConfig(
            code_family="surface",
            distance=3,
            rounds=1,
            hidden_dim=8,
            depth=depth,
            task_basis="z",
            data_mode="surface_code_capacity",
            conv_kernel_time=1,
        ),
        noise=NoiseConfig(model="data_depolarizing", p=0.1),
    )
    cfg.train.total_steps = 3
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    cfg.train.use_adamw_fallback = True
    cfg.train.warmup_steps = 1
    cfg.train.checkpoint_every = 1000
    cfg.train.output_dir = str(tmp_path / "train")
    return train(cfg)


def _fit_probe(tmp_path, ckpt, target="true_error"):
    out = tmp_path / f"edge_{target}.pt"
    cfg = ProbeTrainingConfig(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        output_path=str(out),
        probe_type="edge",
        num_train_samples=256,
        num_val_samples=64,
        batch_size=64,
        p=0.1,
        selected_layers="blocks",
        max_steps=40,
        device="cpu",
        edge_target=target,
    )
    fit_edge_probes(cfg)
    return str(out)


def test_build_belief_data_schema_shapes_and_labels(tmp_path):
    depth = 2
    ckpt = _train_tiny(tmp_path, depth=depth)
    probe = _fit_probe(tmp_path, ckpt, target="true_error")

    payload = build_belief_data(
        checkpoint_path=ckpt,
        code_id="surface_rotated_d3",
        edge_probe_path=probe,
        code_family="surface",
        p=0.1,
        num_samples=6,
        device="cpu",
    )
    # schema parity (raises on failure)
    check_relay_schema(payload)
    for key in RELAY_REQUIRED_KEYS:
        assert key in payload, f"missing relay key {key}"

    n_data = payload["n_data"]
    assert n_data == 9  # rotated surface d3
    assert payload["layout"] == "lattice"
    assert payload["max_iter"] == depth  # frames = depth+1 (input + blocks)

    # logical supports are data-qubit indices within range, non-empty.
    for key in ("logical_x_support", "logical_z_support"):
        sup = payload[key]
        assert sup, f"{key} empty"
        assert all(0 <= j < n_data for j in sup)

    # stabilizer membership is populated and in range.
    for stab in payload["x_stabilizers"] + payload["z_stabilizers"]:
        assert stab["data_qubits"], "empty stabilizer membership"
        assert all(0 <= q < n_data for q in stab["data_qubits"])

    # syndrome length matches the active stabilizer family.
    basis = payload["syndrome_basis"]
    n_active = payload["n_x_stab"] if basis == "x" else payload["n_z_stab"]
    # depth/qubit trace shape + value ranges per experiment.
    for exp in payload["experiments"]:
        assert len(exp["syndrome"]) == n_active
        run = exp["decoder_runs"]["cascade_probe"][0]
        trace = np.asarray(run["posterior_trace"], dtype=float)
        assert trace.shape == (depth + 1, n_data)
        assert np.all(np.abs(trace) <= LLR_CLAMP + 1e-6)
        belief = np.asarray(run["final_belief"], dtype=float)
        assert np.all((belief >= 0.0) & (belief <= 1.0))
        assert all(0 <= b < n_data for b in exp["support_bits"])

    # adaptive color domain stays in the sane band.
    assert 2.0 <= payload["color_domain"] <= LLR_CLAMP

    # target-aware honest labels propagate from the probe meta.
    assert payload["edge_target"] == "true_error"
    assert payload["legend_low"] == "error-likely"
    assert "actual error" in payload["value_label"]
    assert any("POST-HOC" in w for w in payload["semantic_warnings"])
    assert any("TRUE ERROR" in w for w in payload["semantic_warnings"])


# --------------------------------------------------------------------------- #
# BB checkerboard-torus geometry export (no training)
# --------------------------------------------------------------------------- #
def test_bb_relay_geometry_matches_parity_and_torus():
    g = BBCodeGeometry.from_spec("bb72")
    geo = _bb_relay_geometry(g)
    assert geo["layout"] == "bb"
    assert geo["n_data"] == 72
    assert geo["n_x_stab"] == geo["n_z_stab"] == 36
    assert geo["lattice_l"] == 6 and geo["lattice_m"] == 6

    # data qubits split into the two BB blocks and live on the (2l)x(2m) torus.
    assert {d["block"] for d in geo["data_qubits"]} == {"L", "R"}
    for d in geo["data_qubits"]:
        assert 0 <= d["x"] < 12 and 0 <= d["y"] < 12

    # stabilizer membership is EXACTLY the H_X / H_Z rows of the decoded code.
    hx = np.asarray(g.hx, dtype=np.uint8) & 1
    hz = np.asarray(g.hz, dtype=np.uint8) & 1
    for s in geo["x_stabilizers"]:
        assert s["data_qubits"] == [int(j) for j in np.nonzero(hx[s["index"]])[0]]
    for s in geo["z_stabilizers"]:
        assert s["data_qubits"] == [int(j) for j in np.nonzero(hz[s["index"]])[0]]

    # every Tanner edge connects a stabilizer to one of its own member qubits.
    xmem = {s["index"]: set(s["data_qubits"]) for s in geo["x_stabilizers"]}
    zmem = {s["index"]: set(s["data_qubits"]) for s in geo["z_stabilizers"]}
    for e in geo["embedding_edges"]:
        mem = xmem if e["kind"] == "x" else zmem
        assert e["qubit"] in mem[e["stab"]]
    # a torus embedding must have wrap-around edges.
    assert any(e["wrap"] for e in geo["embedding_edges"])

    # logical-operator representatives are valid data-qubit indices.
    for key in ("logical_x_support", "logical_z_support"):
        assert geo[key]
        assert all(0 <= j < 72 for j in geo[key])


# --------------------------------------------------------------------------- #
# Depolarizing (XYZ) Pauli partition + decoded-support invariant (no training)
# --------------------------------------------------------------------------- #
def _fake_trace(pauli_types, n_layers=3):
    """A minimal trace stub exposing only what _experiment_from_trace reads.

    The decoded ``true_error`` is the basis-detectable component: the Y/Z bits of
    the depolarizing draw, or (for bit-flip, ``pauli_types=None``) an explicit
    error on the same qubits {2, 3, 4}.
    """
    n_data = 6
    layers = [
        types.SimpleNamespace(edge_probe_prob=np.full(n_data, 0.1, dtype=float))
        for _ in range(n_layers)
    ]
    true_error = np.zeros(n_data, dtype=np.uint8)
    if pauli_types is None:
        true_error[[2, 3, 4]] = 1
    else:
        true_error = np.isin(pauli_types, (2, 3)).astype(np.uint8)  # Y or Z = Z-component
    sample = {
        "syndrome": np.array([1, 0, 1], dtype=np.uint8),
        "true_error": true_error,
        "observables_pred": np.array([0], dtype=np.uint8),
        "observables_true": np.array([0], dtype=np.uint8),
        "pauli_types": pauli_types,
    }
    return types.SimpleNamespace(sample=sample, layers=layers)


def test_experiment_pauli_partition_and_decoded_support():
    # pauli: 0=I, 1=X, 2=Y, 3=Z on 6 data qubits.
    pauli = np.array([0, 1, 2, 3, 2, 0], dtype=np.uint8)
    exp = _experiment_from_trace(0, _fake_trace(pauli), n_layers=3)

    ps = exp["pauli_support"]
    assert ps["x"] == [1]  # X-only (invisible to a basis-z decoder)
    assert ps["y"] == [2, 4]  # Y (correlated across both bases)
    assert ps["z"] == [3]  # Z-only (decoded)
    # The decoded support is exactly the Z-component (Y union Z).
    assert exp["support_bits"] == [2, 3, 4]
    assert exp["weight"] == 3


def test_experiment_bitflip_has_no_pauli_support():
    # No pauli_types -> native bit-flip channel: pauli_support omitted (None),
    # but the decoded support still reflects the true error.
    exp = _experiment_from_trace(0, _fake_trace(None), n_layers=3)
    assert exp["pauli_support"] is None
    assert exp["support_bits"] == [2, 3, 4]


# --------------------------------------------------------------------------- #
# Multi-p / multi-noise manifest grouping (no training)
# --------------------------------------------------------------------------- #
def test_manifest_groups_by_family_and_noise(tmp_path):
    site = tmp_path / "site"

    def _build(p, noise):
        payload = {
            "code": "bb72_cascade",
            "label": "Cascade bb72" + (" (depolarizing)" if noise == "depolarizing" else ""),
            # Real bit-flip payloads carry noise_channel=None (key present), which
            # must normalize to the "bitflip" family, not "None".
            "noise_channel": None if noise == "bitflip" else noise,
            "layout": "bb",
            "distance": 6,
            "n_data": 72,
            "prior_error_rate": p,
        }
        jp = tmp_path / f"bb72_{noise}_{int(round(p * 1000)):03d}.json"
        jp.write_text(json.dumps(payload))
        _assemble_belief_site(site, jp, payload)

    _build(0.03, "bitflip")
    _build(0.05, "bitflip")
    _build(0.05, "depolarizing")
    _build(0.08, "depolarizing")
    _build(0.05, "bitflip")  # rebuild: must replace, not duplicate

    codes = json.loads((site / "data" / "manifest.json").read_text())["codes"]
    assert len(codes) == 4  # de-dup by (family, p)

    fams: dict = {}
    for c in codes:
        fams.setdefault(c["family"], []).append(c["p"])
    assert set(fams) == {"bb72_cascade::bitflip", "bb72_cascade::depolarizing"}
    assert sorted(fams["bb72_cascade::bitflip"]) == [0.03, 0.05]
    assert sorted(fams["bb72_cascade::depolarizing"]) == [0.05, 0.08]

    labels = {c["family"]: c["family_label"] for c in codes}
    assert labels["bb72_cascade::bitflip"] == "BB [[72,12,6]]"
    assert labels["bb72_cascade::depolarizing"] == "BB [[72,12,6]] \u00b7 depolarizing"
    assert all("noise_channel" in c for c in codes)

    # bit-flip entries are ordered before depolarizing ones.
    first_depol = next(i for i, c in enumerate(codes) if c["noise_channel"] == "depolarizing")
    assert all(codes[i]["noise_channel"] == "bitflip" for i in range(first_depol))

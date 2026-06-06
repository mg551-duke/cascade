#!/usr/bin/env python3
"""Add per-observable reduced logical representatives to existing belief-site JSONs.

The viewer's demo mode highlights the logical string of a *clicked* observable
and can toggle its basis (X / Z / both). We export, per observable i, both a
reduced X-logical (``observable_supports_x[i]``) and a reduced Z-logical
(``observable_supports_z[i]``) aligned as a canonical symplectic dual pair, plus
the primary ``observable_supports`` / ``observable_basis`` (the task's basis) for
backward compatibility. All are geometry-derived (the code's logical operators +
the task basis), so we can patch existing payloads in place without retraining.

Mapping (all shipped BB data is ``syndrome_basis="x"`` <=> task basis "z"):
  syndrome_basis "x"  ->  observable i = error . logical_x[i]  (primary basis X)
  syndrome_basis "z"  ->  observable i = error . logical_z[i]  (primary basis Z)
The conjugate basis is realigned (``_symplectic_dual``) so X_i and Z_i anticommute
and X_i, Z_j (i!=j) commute. Surface memory has a single logical observable; its
X and Z canonical representatives anticommute by construction.

Usage:
  python scripts/patch_belief_observable_supports.py            # dry-run (verify)
  python scripts/patch_belief_observable_supports.py --apply    # rewrite JSONs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cascade.bb import BBCodeGeometry
from cascade.visualization.belief_site import (
    _min_weight_logical_supports,
    _one_logical_support,
    _symplectic_dual,
    stamp_site_assets,
)

DATA_DIR = Path("runs/viz/belief/data")
SPEC_BY_LATTICE = {(6, 6): "bb72", (12, 6): "bb144_gross", (12, 12): "bb288_double_gross"}


def _parity_matrix(supports_x, supports_z):
    """k x k GF(2) overlap-parity (symplectic product) matrix of the two bases."""
    k = len(supports_x)
    M = np.zeros((k, k), dtype=np.uint8)
    for i, sx in enumerate(supports_x):
        sx_set = set(sx)
        for j, sz in enumerate(supports_z):
            M[i, j] = len(sx_set.intersection(sz)) & 1
    return M


def _bb_observable_supports(spec: str, syndrome_basis: str):
    """Reduced X & Z supports (canonical dual pair) + primary basis for one BB spec."""
    g = BBCodeGeometry.from_spec(spec)
    hx = np.asarray(g.hx, np.uint8) & 1
    hz = np.asarray(g.hz, np.uint8) & 1
    lx = np.asarray(g.logicals.logical_x, np.uint8) & 1
    lz = np.asarray(g.logicals.logical_z, np.uint8) & 1
    lz_dual = _symplectic_dual(lx, lz)  # Z aligned so lx @ lz_dual.T == I
    supports_x = _min_weight_logical_supports(lx, hz, lz, hx)
    supports_z = _min_weight_logical_supports(lz_dual, hx, lx, hz)
    # primary basis: syndrome_basis "x" <=> task basis "z" <=> observable read in X
    basis = "x" if syndrome_basis == "x" else "z"
    check = _one_logical_support(lx if basis == "x" else lz)
    return supports_x, supports_z, basis, check


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="rewrite the JSONs in place")
    args = ap.parse_args()

    files = sorted(p for p in DATA_DIR.glob("*.json") if p.name != "manifest.json")
    if not files:
        print(f"no belief JSONs under {DATA_DIR}")
        return 1

    bb_cache: dict[tuple[str, str], tuple] = {}
    ok = True
    for path in files:
        payload = json.loads(path.read_text())
        layout = payload.get("layout")
        syndrome_basis = payload.get("syndrome_basis", "x")

        if layout == "bb":
            lattice = (int(payload["lattice_l"]), int(payload["lattice_m"]))
            spec = SPEC_BY_LATTICE.get(lattice)
            if spec is None:
                print(f"SKIP {path.name}: unknown lattice {lattice}")
                ok = False
                continue
            key = (spec, syndrome_basis)
            if key not in bb_cache:
                bb_cache[key] = _bb_observable_supports(spec, syndrome_basis)
            supports_x, supports_z, basis, check = bb_cache[key]
            supports = supports_x if basis == "x" else supports_z
            # Index-alignment guard: the JSON's stored single representative must
            # match this geometry's, else the indices reference different qubits.
            stored = payload.get("logical_x_support") if basis == "x" else payload.get("logical_z_support")
            aligned = sorted(stored or []) == sorted(check)
            # Dual-basis guard: X_i . Z_j must be the identity (anticommute iff i==j).
            dual_ok = np.array_equal(_parity_matrix(supports_x, supports_z),
                                     np.eye(len(supports_x), dtype=np.uint8))
            status = "OK" if (aligned and dual_ok) else "MISMATCH"
            if not (aligned and dual_ok):
                ok = False
            wx = sorted(len(s) for s in supports_x)
            wz = sorted(len(s) for s in supports_z)
            print(f"[{status}] {path.name}: spec={spec} basis={basis} k={len(supports_x)} "
                  f"X_weights={wx} Z_weights={wz} dual={'I' if dual_ok else 'NOT-I'}")
            if args.apply and aligned and dual_ok:
                payload["observable_supports"] = supports
                payload["observable_supports_x"] = supports_x
                payload["observable_supports_z"] = supports_z
                payload["observable_basis"] = basis
                path.write_text(json.dumps(payload, separators=(",", ":")))
        else:
            # Surface memory: single logical observable; X and Z canonical reps
            # anticommute by construction.
            supports_x = [list(payload.get("logical_x_support", []))]
            supports_z = [list(payload.get("logical_z_support", []))]
            par = _parity_matrix(supports_x, supports_z)[0, 0] if supports_z[0] else 0
            print(f"[OK] {path.name}: surface basis=x k=1 X_weight={len(supports_x[0])} "
                  f"Z_weight={len(supports_z[0])} XZ_parity={int(par)}")
            if args.apply:
                payload["observable_supports"] = supports_x
                payload["observable_supports_x"] = supports_x
                payload["observable_supports_z"] = supports_z
                payload["observable_basis"] = "x"
                path.write_text(json.dumps(payload, separators=(",", ":")))

    if args.apply and ok:
        stamp_site_assets(DATA_DIR.parent)
        print(f"\nPatched observable_supports into {len(files)} JSONs; refreshed cache-bust version.")
    elif not args.apply:
        print("\nDry-run only. Re-run with --apply to rewrite.")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

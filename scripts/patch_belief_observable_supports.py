#!/usr/bin/env python3
"""Add per-observable reduced logical representatives to existing belief-site JSONs.

The viewer's demo mode highlights the logical string of a *clicked* observable
(``observable_supports[i]``) instead of a single fixed row, and labels it with
``observable_basis``. These are purely geometry-derived (the code's logical
operators + the task basis), so we can patch existing payloads in place without
retraining -- mirroring ``patch_belief_bb_geometry.py``.

Mapping (all shipped BB data is ``syndrome_basis="x"`` <=> task basis "z"):
  syndrome_basis "x"  ->  observable i = error . logical_x[i]  (reduce mod row(hx))
  syndrome_basis "z"  ->  observable i = error . logical_z[i]  (reduce mod row(hz))
Surface memory has a single logical observable; we reuse its representative.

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
    stamp_site_assets,
)

DATA_DIR = Path("runs/viz/belief/data")
SPEC_BY_LATTICE = {(6, 6): "bb72", (12, 6): "bb144_gross", (12, 12): "bb288_double_gross"}


def _bb_observable_supports(spec: str, syndrome_basis: str):
    """Reduced supports + basis for one BB spec, keyed by syndrome basis."""
    g = BBCodeGeometry.from_spec(spec)
    hx = np.asarray(g.hx, np.uint8) & 1
    hz = np.asarray(g.hz, np.uint8) & 1
    lx = np.asarray(g.logicals.logical_x, np.uint8) & 1
    lz = np.asarray(g.logicals.logical_z, np.uint8) & 1
    if syndrome_basis == "x":  # task basis "z": observable i <-> logical_x[i]
        supports = _min_weight_logical_supports(lx, hz, lz, hx)
        basis = "x"
        check = _one_logical_support(lx)
    else:  # task basis "x": observable i <-> logical_z[i]
        supports = _min_weight_logical_supports(lz, hx, lx, hz)
        basis = "z"
        check = _one_logical_support(lz)
    return supports, basis, check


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
            supports, basis, check = bb_cache[key]
            # Index-alignment guard: the JSON's stored single representative must
            # match this geometry's, else the indices reference different qubits.
            stored = payload.get("logical_x_support") if basis == "x" else payload.get("logical_z_support")
            aligned = sorted(stored or []) == sorted(check)
            k = payload.get("distance")  # informational only
            status = "OK" if aligned else "MISMATCH"
            if not aligned:
                ok = False
            weights = sorted(len(s) for s in supports)
            print(f"[{status}] {path.name}: spec={spec} basis={basis} "
                  f"k={len(supports)} reduced_weights={weights}")
            if args.apply and aligned:
                payload["observable_supports"] = supports
                payload["observable_basis"] = basis
                path.write_text(json.dumps(payload, separators=(",", ":")))
        else:
            # Surface memory: single logical observable; reuse its representative.
            supports = [list(payload.get("logical_x_support", []))]
            print(f"[OK] {path.name}: surface basis=x k=1 weight={len(supports[0])}")
            if args.apply:
                payload["observable_supports"] = supports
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

#!/usr/bin/env python3
"""Re-emit the BB geometry block of existing belief-site JSONs with the canonical
gross-code embedding (4 nearest-neighbour bonds + 2 long wrap-arounds per check).

Cascade's BB codes ARE the gross-code family, so this only re-places the 2D
coordinates: qubit/check INDICES and Tanner membership are recomputed from
``BBCodeGeometry.from_spec`` and asserted identical to what each JSON already
stores, guaranteeing the (unchanged) per-qubit beliefs stay attached to the right
qubits. Belief values, experiments, colour domain, labels, etc. are untouched.

Usage:
  python scripts/patch_belief_bb_geometry.py            # dry-run (verify only)
  python scripts/patch_belief_bb_geometry.py --apply    # rewrite the JSONs
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from cascade.bb import BBCodeGeometry
from cascade.visualization.belief_site import _bb_relay_geometry

DATA_DIR = Path("runs/viz/belief/data")
GEOM_KEYS = (
    "layout", "distance", "n_data", "n_x_stab", "n_z_stab",
    "data_qubits", "x_stabilizers", "z_stabilizers",
    "logical_x_support", "logical_z_support",
    "lattice_l", "lattice_m", "embedding_edges",
)
SPEC_BY_LATTICE = {(6, 6): "bb72", (12, 6): "bb144_gross", (12, 12): "bb288_double_gross"}


def _membership(stabs):
    return [sorted(int(q) for q in s["data_qubits"]) for s in stabs]


def _histogram(geom):
    hist = collections.Counter()
    for e in geom["embedding_edges"]:
        d = round(math.hypot(e["x2"] - e["x1"], e["y2"] - e["y1"]), 2)
        hist[d] += 1
    return dict(sorted(hist.items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="rewrite the JSONs in place")
    args = ap.parse_args()

    geom_cache: dict[str, dict] = {}
    files = sorted(p for p in DATA_DIR.glob("bb*.json"))
    if not files:
        print(f"no BB JSONs under {DATA_DIR}")
        return 1

    ok = True
    for path in files:
        payload = json.loads(path.read_text())
        lattice = (int(payload["lattice_l"]), int(payload["lattice_m"]))
        spec = SPEC_BY_LATTICE.get(lattice)
        if spec is None:
            print(f"SKIP {path.name}: unknown lattice {lattice}")
            ok = False
            continue
        if spec not in geom_cache:
            geom_cache[spec] = _bb_relay_geometry(BBCodeGeometry.from_spec(spec, rounds=1))
        geom = geom_cache[spec]

        # Hard guarantee: indices + Tanner membership are byte-for-byte unchanged.
        same_x = _membership(geom["x_stabilizers"]) == _membership(payload["x_stabilizers"])
        same_z = _membership(geom["z_stabilizers"]) == _membership(payload["z_stabilizers"])
        same_lx = sorted(geom["logical_x_support"]) == sorted(payload["logical_x_support"])
        same_lz = sorted(geom["logical_z_support"]) == sorted(payload["logical_z_support"])
        same_n = int(payload["n_data"]) == geom["n_data"]
        hist = _histogram(geom)
        nn = hist.get(1.0, 0)
        n_edges = sum(hist.values())
        long_bonds = n_edges - nn

        status = "OK" if (same_x and same_z and same_lx and same_lz and same_n) else "MISMATCH"
        if status != "OK":
            ok = False
        print(
            f"[{status}] {path.name}: spec={spec} membership(x={same_x},z={same_z}) "
            f"logicals(x={same_lx},z={same_lz}) NN={nn} long={long_bonds} hist={hist}"
        )

        if args.apply and status == "OK":
            for k in GEOM_KEYS:
                payload[k] = geom[k]
            path.write_text(json.dumps(payload, separators=(",", ":")))

    if args.apply and ok:
        from cascade.visualization.belief_site import stamp_site_assets

        stamp_site_assets(DATA_DIR.parent)
        print(f"\nApplied clean embedding to {len(files)} BB JSONs; refreshed cache-bust version.")
    elif not args.apply:
        print("\nDry-run only. Re-run with --apply to rewrite.")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

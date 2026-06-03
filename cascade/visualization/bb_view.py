"""BB / Gross-code geometry export and torus-plane rendering.

BB codes live on a torus, not a planar image. Geometry export records both the
wrapped torus coordinates and unwrapped plotting coordinates; views are
"unwrapped torus planes" and must be labelled as such (never "planar").
"""

from __future__ import annotations

import numpy as np

from ..bb import bb_check_to_check_offsets, bb_check_to_data_edges

_PANEL_GAP = 1.0


def _data_qubit_coords(spec) -> list:
    """(half, x, y) per data qubit ``q = half*(ell*m) + x*m + y``."""
    ell, m = spec.ell, spec.m
    coords = []
    for q in range(spec.n):
        half = q // (ell * m)
        rem = q % (ell * m)
        coords.append((int(half), int(rem // m), int(rem % m)))
    return coords


def _node_plot_xy(sites, m) -> list:
    """Unwrapped plotting coords: check planes laid side by side.

    ``plane`` 0 (H_Z) at left panel, ``plane`` 1 (H_X) shifted right by ``m+gap``.
    """
    out = []
    for s in sites:
        _t, plane, x, y = int(s[0]), int(s[1]), int(s[2]), int(s[3])
        out.append((float(y + plane * (m + _PANEL_GAP)), float(x)))
    return out


def _data_plot_xy(spec) -> list:
    """Unwrapped data coords below the checks: half 0 left, half 1 right."""
    ell, m = spec.ell, spec.m
    out = []
    for half, x, y in _data_qubit_coords(spec):
        out.append((float(y + half * (m + _PANEL_GAP)), float(x + ell + _PANEL_GAP)))
    return out


def bb_geometry_dict(geometry) -> dict:
    """Build the ``geometry.json`` payload for a ``BBCodeGeometry``.

    BB codes live on a torus; coordinates are emitted as *unwrapped torus planes*
    (two ``ell x m`` check panels, two data half-panels) plus seam-wrap metadata so
    the viewer can render wrap-around connections honestly (never as "planar").
    """
    spec = geometry.spec
    valid = geometry.valid_mask  # [T, 2, ell, m]
    coords = np.asarray(geometry.detector_coords, dtype=float)  # [D, 4] = (t, plane, x, y)
    node_count = int(coords.shape[0])
    sites = coords.astype(int) if coords.size else np.zeros((0, 4), dtype=int)

    check_to_data = [
        {"check_plane": int(cp), "data_half": int(dh), "dx": int(dx), "dy": int(dy)}
        for cp, dh, dx, dy in bb_check_to_data_edges(spec)
    ]
    check_to_check = [
        {"plane_out": int(po), "plane_in": int(pi), "dx": int(sx), "dy": int(sy)}
        for po, pi, sx, sy in bb_check_to_check_offsets(spec)
    ]

    bb_metadata = {
        "spec": spec.name,
        "ell": int(spec.ell),
        "m": int(spec.m),
        "n": int(spec.n),
        "num_checks": int(spec.num_checks),
        "rounds": int(geometry.rounds),
        "grid_shape": [int(s) for s in valid.shape],
        "valid_grid": valid.astype(int).tolist(),
        "hx_shape": [int(s) for s in geometry.hx.shape],
        "hz_shape": [int(s) for s in geometry.hz.shape],
        "logical_x_supports": np.asarray(geometry.logicals.logical_x, dtype=int).tolist(),
        "logical_z_supports": np.asarray(geometry.logicals.logical_z, dtype=int).tolist(),
        "torus": True,
        "layout": "unwrapped_torus_planes",
        "plane_names": ["H_Z", "H_X"],
        "seam_wrap": {"ell": int(spec.ell), "m": int(spec.m), "wrap_x": True, "wrap_y": True},
        "data_grid_shape": [2, int(spec.ell), int(spec.m)],
        "data_qubit_coords": _data_qubit_coords(spec),
        "data_plot_xy": _data_plot_xy(spec),
        "check_to_data_edges": check_to_data,
        "check_to_check_offsets": check_to_check,
    }

    return {
        "node_count": node_count,
        "detector_coords": coords.tolist(),
        "node_plot_xy": _node_plot_xy(sites, spec.m) if sites.size else [],
        "node_types": [int(p) for p in sites[:, 1].tolist()] if sites.size else [],
        "node_round": [int(t) for t in sites[:, 0].tolist()] if sites.size else [],
        "valid_mask": [1] * node_count,
        "edges": [],
        "edge_types": [],
        "logical_representatives": {
            "logical_x_supports": np.asarray(geometry.logicals.logical_x, dtype=int).tolist(),
            "logical_z_supports": np.asarray(geometry.logicals.logical_z, dtype=int).tolist(),
        },
        "surface_metadata": None,
        "bb_metadata": bb_metadata,
        "detector_sites": sites.tolist(),
        "geometry_hash": getattr(geometry, "strong_id", ""),
    }

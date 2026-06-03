"""Surface-code geometry export and static rendering.

Geometry export (``surface_geometry_dict``) is used by the trace bundle; static
rendering (``render_surface_sample``) produces matplotlib PNG frames. Colours
live only in the rendering layer, never in the exported data.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def surface_geometry_dict(geometry, source=None) -> dict:
    """Build the ``geometry.json`` payload for a surface ``SurfaceDetectorGeometry``."""
    coords = np.asarray(geometry.detector_coords, dtype=float)  # [D, 3] = (t, x, y)
    sites = np.asarray(geometry.detector_sites, dtype=int)  # [D, 3]
    node_count = int(geometry.num_detectors)
    t_axis, x_axis, y_axis = geometry.coord_axes

    logical_reps = {
        "observable_data_qubits": [list(map(int, q)) for q in geometry.observable_data_qubits],
        "logical_data_supports": np.asarray(geometry.logical_data_supports, dtype=int).tolist(),
    }

    surface_metadata = {
        "coord_axes": {
            "t": [float(v) for v in np.asarray(t_axis).tolist()],
            "x": [float(v) for v in np.asarray(x_axis).tolist()],
            "y": [float(v) for v in np.asarray(y_axis).tolist()],
        },
        "grid_shape": [int(s) for s in geometry.valid_mask.shape],
        "valid_grid": geometry.valid_mask.astype(int).tolist(),
        "num_observables": int(geometry.num_observables),
        "data_qubit_coords": {
            str(int(k)): [float(v[0]), float(v[1])] for k, v in geometry.data_qubit_coords.items()
        },
        "check_data_neighbors": {
            str(int(k)): list(map(int, v)) for k, v in geometry.check_data_neighbors.items()
        },
        "rounds": int(geometry.valid_mask.shape[0]),
    }

    # Planar code-capacity metadata (nicer planar embedding when available).
    code = getattr(getattr(source, "task", None), "code", None)
    if code is not None:
        surface_metadata["data_coords"] = np.asarray(code.data_coords, dtype=float).tolist()
        surface_metadata["x_stab_coords"] = np.asarray(code.x_stab_coords, dtype=float).tolist()
        surface_metadata["z_stab_coords"] = np.asarray(code.z_stab_coords, dtype=float).tolist()
        surface_metadata["distance"] = int(code.distance)
        surface_metadata["canonical_logical_x"] = np.asarray(code.canonical_lx, dtype=int).tolist()
        surface_metadata["canonical_logical_z"] = np.asarray(code.canonical_lz, dtype=int).tolist()
        surface_metadata["layout"] = "planar"
    else:
        surface_metadata["layout"] = "spacetime"

    return {
        "node_count": node_count,
        "detector_coords": coords.tolist(),
        "node_types": [int(s) for s in sites[:, 0].tolist()] if sites.size else [],
        "node_round": [int(s) for s in sites[:, 0].tolist()] if sites.size else [],
        "valid_mask": [1] * node_count,
        "edges": [],
        "edge_types": [],
        "logical_representatives": logical_reps,
        "surface_metadata": surface_metadata,
        "bb_metadata": None,
        "detector_sites": sites.tolist(),
        "geometry_hash": getattr(geometry, "strong_id", ""),
    }

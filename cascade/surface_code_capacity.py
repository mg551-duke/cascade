"""Single-shot rotated surface-code *code-capacity* task for Cascade.

The repo's surface support is otherwise circuit-level (Stim). This module adds a
planar, single-shot code-capacity task whose geometry is emitted as a
``SurfaceDetectorGeometry`` with one time slice (``T == 1``) so the existing
``CascadeNet`` / ``SurfaceLogicalReadout`` run unchanged.

Conventions mirror the BB code-capacity task (``cascade.bb.BBCodeCapacityTask``)
so the shared-shots baseline harness stays consistent:

* ``basis == "z"`` -> checks = ``H_X``, logical observable = ``L_X``.
* ``basis == "x"`` -> checks = ``H_Z``, logical observable = ``L_Z``.

An iid ``Bernoulli(p)`` single-type error ``e`` over the ``n`` data qubits gives
syndrome ``s = H e`` and label ``lambda = L e`` (mod 2).

The rotated surface-code constructor (``RotatedSurfaceCode``) is ported from the
``relay`` docs builder so the planar embedding matches the Relay-BP viewer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from .config import NoiseConfig
from .geometry import as_gf2, css_logical_operators, gf2_vector_matmul, stable_array_hash
from .surface import SurfaceDetectorGeometry, SurfaceTensorizer
from .tensorize import TensorBatch, ensure_bool_array

MemoryBasis = Literal["x", "z"]


# --------------------------------------------------------------------------- #
# Rotated surface code (code-capacity Hx, Hz, canonical Lx, Lz + planar coords)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RotatedSurfaceCode:
    """Canonical rotated surface code with code-capacity matrices and a planar
    embedding.

    Data qubits live on a ``d x d`` grid at ``(col, row)`` indexed
    ``i = row * d + col``. Plaquette centres sit at ``(col + 0.5, row + 0.5)``.
    Top/bottom boundaries are X-rough (weight-2 X-stabilisers); left/right are
    Z-rough. ``canonical_lx`` is a vertical X-string (column 0); ``canonical_lz``
    a horizontal Z-string (row 0).
    """

    distance: int
    hx: np.ndarray = field(repr=False)
    hz: np.ndarray = field(repr=False)
    canonical_lx: np.ndarray = field(repr=False)
    canonical_lz: np.ndarray = field(repr=False)
    data_coords: np.ndarray = field(repr=False)
    x_stab_coords: np.ndarray = field(repr=False)
    z_stab_coords: np.ndarray = field(repr=False)
    x_stab_supports: tuple[tuple[int, ...], ...] = field(repr=False)
    z_stab_supports: tuple[tuple[int, ...], ...] = field(repr=False)

    @property
    def num_data(self) -> int:
        return int(self.distance * self.distance)

    @classmethod
    def build(cls, distance: int) -> "RotatedSurfaceCode":
        d = int(distance)
        if d < 3 or d % 2 == 0:
            raise ValueError(f"rotated surface code requires odd distance >= 3, got {distance!r}")
        n_data = d * d

        data_coords = np.zeros((n_data, 2), dtype=np.float64)
        for row in range(d):
            for col in range(d):
                data_coords[row * d + col] = (float(col), float(row))

        def data_index(col: int, row: int) -> Optional[int]:
            if 0 <= col < d and 0 <= row < d:
                return row * d + col
            return None

        x_supports: list[list[int]] = []
        x_centers: list[tuple[float, float]] = []
        z_supports: list[list[int]] = []
        z_centers: list[tuple[float, float]] = []

        for row in range(-1, d):
            for col in range(-1, d):
                center = (col + 0.5, row + 0.5)
                corners = [
                    data_index(col, row),
                    data_index(col + 1, row),
                    data_index(col, row + 1),
                    data_index(col + 1, row + 1),
                ]
                support = [i for i in corners if i is not None]

                is_bulk = all(c is not None for c in corners)
                is_top = row == -1 and len(support) == 2
                is_bottom = row == d - 1 and len(support) == 2
                is_left = col == -1 and len(support) == 2
                is_right = col == d - 1 and len(support) == 2
                if not (is_bulk or is_top or is_bottom or is_left or is_right):
                    continue

                is_z_type = (col + row) % 2 == 0
                if is_top or is_bottom:
                    if is_z_type:
                        continue
                elif is_left or is_right:
                    if not is_z_type:
                        continue

                if is_z_type:
                    z_supports.append(support)
                    z_centers.append(center)
                else:
                    x_supports.append(support)
                    x_centers.append(center)

        expected = (d * d - 1) // 2
        if len(x_supports) != expected or len(z_supports) != expected:
            raise ValueError(
                f"rotated surface d={d}: got {len(x_supports)} X / {len(z_supports)} Z stabilisers, "
                f"expected {expected} each"
            )

        hx = np.zeros((len(x_supports), n_data), dtype=np.uint8)
        for r, support in enumerate(x_supports):
            hx[r, support] = 1
        hz = np.zeros((len(z_supports), n_data), dtype=np.uint8)
        for r, support in enumerate(z_supports):
            hz[r, support] = 1

        lx = np.zeros((1, n_data), dtype=np.uint8)
        for row in range(d):
            lx[0, row * d + 0] = 1
        lz = np.zeros((1, n_data), dtype=np.uint8)
        for col in range(d):
            lz[0, 0 * d + col] = 1

        # CSS invariants (match the relay constructor + repo geometry checks).
        if int(((hz @ lx.T) % 2).sum()) != 0:
            raise ValueError("canonical L_X must commute with H_Z")
        if int(((hx @ lz.T) % 2).sum()) != 0:
            raise ValueError("canonical L_Z must commute with H_X")
        if int(((lx @ lz.T) % 2)[0, 0]) != 1:
            raise ValueError("canonical L_X and L_Z must anticommute")
        # Validate logical dimension via the shared CSS helper.
        logicals = css_logical_operators(hx, hz)
        if logicals.k != 1:
            raise ValueError(f"rotated surface d={d} expected k=1, got k={logicals.k}")

        return cls(
            distance=d,
            hx=hx,
            hz=hz,
            canonical_lx=lx,
            canonical_lz=lz,
            data_coords=data_coords,
            x_stab_coords=np.asarray(x_centers, dtype=np.float64),
            z_stab_coords=np.asarray(z_centers, dtype=np.float64),
            x_stab_supports=tuple(tuple(s) for s in x_supports),
            z_stab_supports=tuple(tuple(s) for s in z_supports),
        )

    def check_matrix(self, basis: MemoryBasis) -> np.ndarray:
        return self.hx if basis == "z" else self.hz

    def observables_matrix(self, basis: MemoryBasis) -> np.ndarray:
        return self.canonical_lx if basis == "z" else self.canonical_lz

    def stab_coords(self, basis: MemoryBasis) -> np.ndarray:
        return self.x_stab_coords if basis == "z" else self.z_stab_coords


# --------------------------------------------------------------------------- #
# Geometry (emitted as a T=1 SurfaceDetectorGeometry)
# --------------------------------------------------------------------------- #


def surface_code_capacity_geometry(
    code: RotatedSurfaceCode, basis: MemoryBasis
) -> SurfaceDetectorGeometry:
    """Build a single-slice ``SurfaceDetectorGeometry`` for the chosen basis."""
    if basis not in ("x", "z"):
        raise ValueError(f"Unsupported surface code-capacity basis {basis!r}")
    check_matrix = as_gf2(code.check_matrix(basis))
    observables = as_gf2(code.observables_matrix(basis))
    stab_coords = code.stab_coords(basis)
    num_checks, num_data = check_matrix.shape
    num_obs = int(observables.shape[0])

    raw = np.zeros((num_checks, 3), dtype=np.float64)
    raw[:, 1] = stab_coords[:, 0]
    raw[:, 2] = stab_coords[:, 1]
    t_axis = np.array([0.0], dtype=np.float64)
    x_axis = np.array(sorted(set(stab_coords[:, 0].tolist())), dtype=np.float64)
    y_axis = np.array(sorted(set(stab_coords[:, 1].tolist())), dtype=np.float64)
    x_lookup = {float(v): i for i, v in enumerate(x_axis.tolist())}
    y_lookup = {float(v): i for i, v in enumerate(y_axis.tolist())}

    sites = np.zeros((num_checks, 3), dtype=np.int64)
    valid_mask = np.zeros((1, len(x_axis), len(y_axis)), dtype=np.bool_)
    for c in range(num_checks):
        xi = x_lookup[float(stab_coords[c, 0])]
        yi = y_lookup[float(stab_coords[c, 1])]
        sites[c] = (0, xi, yi)
        valid_mask[0, xi, yi] = True

    data_qubit_coords = {int(q): (float(code.data_coords[q, 0]), float(code.data_coords[q, 1])) for q in range(num_data)}
    check_data_neighbors = {int(c): tuple(int(q) for q in np.flatnonzero(check_matrix[c])) for c in range(num_checks)}
    detector_record_qubits = tuple(check_data_neighbors[c] for c in range(num_checks))
    final_data_qubits = tuple(range(num_data))
    observable_data_qubits = tuple(tuple(int(q) for q in np.flatnonzero(observables[o])) for o in range(num_obs))
    logical_data_supports = observables.astype(np.bool_)

    data_scatter_weights = np.zeros((num_data, 1, len(x_axis), len(y_axis)), dtype=np.float32)
    for q in range(num_data):
        checks = np.flatnonzero(check_matrix[:, q])
        if checks.size:
            value = 1.0 / float(checks.size)
            for c in checks:
                data_scatter_weights[q, 0, sites[c, 1], sites[c, 2]] += value
            continue
        qx, qy = code.data_coords[q]
        dist = np.abs(stab_coords[:, 0] - qx) + np.abs(stab_coords[:, 1] - qy)
        best = np.flatnonzero(dist == dist.min())
        value = 1.0 / float(best.size)
        for c in best:
            data_scatter_weights[q, 0, sites[c, 1], sites[c, 2]] = value

    support_mask = np.zeros((max(1, num_obs), 1, len(x_axis), len(y_axis)), dtype=np.bool_)
    for o in range(num_obs):
        for q in np.flatnonzero(observables[o]):
            for c in np.flatnonzero(check_matrix[:, q]):
                support_mask[o, 0, sites[c, 1], sites[c, 2]] = True
        if not support_mask[o].any():
            support_mask[o] = valid_mask[0]

    strong_id = stable_array_hash(
        check_matrix, observables, prefix=f"surface_cc:d{code.distance}:{basis}:"
    )

    return SurfaceDetectorGeometry(
        detector_coords=raw,
        detector_sites=sites,
        valid_mask=valid_mask,
        logical_support_mask=support_mask,
        data_scatter_weights=data_scatter_weights,
        logical_data_supports=logical_data_supports,
        final_data_qubits=final_data_qubits,
        observable_data_qubits=observable_data_qubits,
        detector_record_qubits=detector_record_qubits,
        check_data_neighbors=check_data_neighbors,
        data_qubit_coords=data_qubit_coords,
        coord_axes=(t_axis, x_axis, y_axis),
        num_detectors=int(num_checks),
        num_observables=int(num_obs),
        strong_id=strong_id,
    )


# --------------------------------------------------------------------------- #
# Task
# --------------------------------------------------------------------------- #


@dataclass
class SurfaceCodeCapacityTask:
    distance: int
    memory_basis: MemoryBasis
    noise: NoiseConfig
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        self.code = RotatedSurfaceCode.build(self.distance)
        self.rng = np.random.default_rng(self.seed)
        self._geometry = surface_code_capacity_geometry(self.code, self.memory_basis)
        self._tensorizer = SurfaceTensorizer(self._geometry)
        self._check_matrix = as_gf2(self.code.check_matrix(self.memory_basis))
        self._observables = as_gf2(self.code.observables_matrix(self.memory_basis))

    @property
    def geometry(self) -> SurfaceDetectorGeometry:
        return self._geometry

    @property
    def num_data(self) -> int:
        return self.code.num_data

    @property
    def check_matrix(self) -> np.ndarray:
        return self._check_matrix

    @property
    def observables_matrix(self) -> np.ndarray:
        return self._observables

    def make_tensorizer(self, p: Optional[float] = None) -> SurfaceTensorizer:
        return self._tensorizer

    def sample(self, batch_size: int, p: Optional[float] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rate = self.noise.p if p is None else float(p)
        errors = (self.rng.random((batch_size, self.num_data)) < rate).astype(np.uint8)
        syndrome = gf2_vector_matmul(errors, self._check_matrix)
        labels = gf2_vector_matmul(errors, self._observables)
        return ensure_bool_array(syndrome), ensure_bool_array(labels), ensure_bool_array(errors)

    def sample_tensor_batch(self, batch_size: int, p: Optional[float] = None) -> TensorBatch:
        syndrome, labels, _ = self.sample(batch_size, p)
        return TensorBatch(
            inputs=self._tensorizer.tensorize(syndrome),
            observables=labels.astype(np.float32),
        )

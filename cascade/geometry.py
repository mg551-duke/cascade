from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable, Optional

import numpy as np


def as_gf2(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=np.uint8) & 1


def gf2_rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return reduced row-echelon form over GF(2) and its pivot columns."""
    mat = as_gf2(matrix).copy()
    if mat.ndim != 2:
        raise ValueError("gf2_rref expects a 2D matrix")
    rows, cols = mat.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        pivot_candidates = np.flatnonzero(mat[r:, c])
        if pivot_candidates.size == 0:
            continue
        pivot = int(pivot_candidates[0] + r)
        if pivot != r:
            mat[[r, pivot]] = mat[[pivot, r]]
        for rr in range(rows):
            if rr != r and mat[rr, c]:
                mat[rr] ^= mat[r]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return mat, pivots


def gf2_rank(matrix: np.ndarray) -> int:
    return len(gf2_rref(matrix)[1])


def gf2_row_basis(matrix: np.ndarray) -> np.ndarray:
    rref, pivots = gf2_rref(matrix)
    if not pivots:
        return np.zeros((0, matrix.shape[1]), dtype=np.uint8)
    rows = rref[: len(pivots)]
    keep = rows.any(axis=1)
    return rows[keep].astype(np.uint8, copy=False)


def gf2_nullspace(matrix: np.ndarray) -> np.ndarray:
    mat = as_gf2(matrix)
    rows, cols = mat.shape
    rref, pivots = gf2_rref(mat)
    pivot_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    if not free_cols:
        return np.zeros((0, cols), dtype=np.uint8)
    basis = []
    for free in free_cols:
        vec = np.zeros(cols, dtype=np.uint8)
        vec[free] = 1
        for r, pivot in enumerate(pivots):
            if rref[r, free]:
                vec[pivot] = 1
        basis.append(vec)
    return np.stack(basis, axis=0)


@dataclass
class GF2Basis:
    width: int
    rows: list[np.ndarray]
    pivots: list[int]

    @classmethod
    def from_rows(cls, rows: np.ndarray, width: Optional[int] = None) -> "GF2Basis":
        if width is None:
            width = int(rows.shape[1]) if rows.ndim == 2 else 0
        basis = cls(width=width, rows=[], pivots=[])
        for row in np.asarray(rows, dtype=np.uint8):
            basis.add(row)
        return basis

    def reduce(self, vector: np.ndarray) -> np.ndarray:
        out = as_gf2(vector).reshape(-1).copy()
        for pivot, row in zip(self.pivots, self.rows):
            if out[pivot]:
                out ^= row
        return out

    def add(self, vector: np.ndarray) -> bool:
        reduced = self.reduce(vector)
        nz = np.flatnonzero(reduced)
        if nz.size == 0:
            return False
        pivot = int(nz[0])
        for i, (old_pivot, old_row) in enumerate(zip(self.pivots, self.rows)):
            if old_row[pivot]:
                self.rows[i] = old_row ^ reduced
        insert_at = 0
        while insert_at < len(self.pivots) and self.pivots[insert_at] < pivot:
            insert_at += 1
        self.pivots.insert(insert_at, pivot)
        self.rows.insert(insert_at, reduced)
        return True

    def as_array(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, self.width), dtype=np.uint8)
        return np.stack(self.rows, axis=0).astype(np.uint8, copy=False)


def gf2_quotient_basis(nullspace: np.ndarray, gauge_rows: np.ndarray, expected_dim: Optional[int] = None) -> np.ndarray:
    """Select representatives for nullspace/gauge_rows over GF(2)."""
    width = int(nullspace.shape[1])
    span = GF2Basis.from_rows(gauge_rows, width=width)
    logicals: list[np.ndarray] = []
    for candidate in as_gf2(nullspace):
        reduced = span.reduce(candidate)
        if reduced.any():
            added = span.add(reduced)
            if added:
                logicals.append(reduced)
                if expected_dim is not None and len(logicals) >= expected_dim:
                    break
    if expected_dim is not None and len(logicals) != expected_dim:
        raise ValueError(f"Expected {expected_dim} quotient basis vectors, found {len(logicals)}")
    if not logicals:
        return np.zeros((0, width), dtype=np.uint8)
    return np.stack(logicals, axis=0).astype(np.uint8, copy=False)


@dataclass(frozen=True)
class CSSLogicalOperators:
    logical_x: np.ndarray
    logical_z: np.ndarray
    k: int


def css_logical_operators(hx: np.ndarray, hz: np.ndarray) -> CSSLogicalOperators:
    hx = as_gf2(hx)
    hz = as_gf2(hz)
    if hx.shape[1] != hz.shape[1]:
        raise ValueError("H_X and H_Z must have the same number of columns")
    overlap = (hx @ hz.T) & 1
    if np.any(overlap):
        raise ValueError("CSS matrices do not commute: H_X H_Z^T != 0 mod 2")
    n = hx.shape[1]
    rank_x = gf2_rank(hx)
    rank_z = gf2_rank(hz)
    k = n - rank_x - rank_z
    logical_x = gf2_quotient_basis(gf2_nullspace(hz), gf2_row_basis(hx), expected_dim=k)
    logical_z = gf2_quotient_basis(gf2_nullspace(hx), gf2_row_basis(hz), expected_dim=k)
    return CSSLogicalOperators(logical_x=logical_x, logical_z=logical_z, k=k)


def gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (as_gf2(a) @ as_gf2(b)) & 1


def gf2_vector_matmul(vectors: np.ndarray, matrix_t: np.ndarray) -> np.ndarray:
    return (as_gf2(vectors) @ as_gf2(matrix_t).T) & 1


def stable_array_hash(*arrays: np.ndarray, prefix: str = "") -> str:
    digest = sha256(prefix.encode("utf-8"))
    for array in arrays:
        arr = as_gf2(array)
        digest.update(str(arr.shape).encode("ascii"))
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def support_mask_from_logicals(logicals: np.ndarray, ell: int, m: int) -> np.ndarray:
    logicals = as_gf2(logicals)
    masks = logicals.reshape(logicals.shape[0], 2, ell, m)
    return masks.astype(bool, copy=False)


def sorted_unique(values: Iterable[float]) -> list[float]:
    return sorted({float(v) for v in values})


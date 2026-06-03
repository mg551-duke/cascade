"""Representative recovery for Cascade trace visualization.

The Cascade decoder predicts *logical observable flips*, not a physical
correction chain. To draw a correction overlay honestly we display a
**representative recovery** consistent with both the observed syndrome and the
decoder's predicted logical class:

    r_vis(s) = r_base(s) XOR L_flip(lambda_hat)

where ``r_base(s)`` is any base recovery satisfying ``H r_base = s`` and
``L_flip`` is a logical operator basis with ``H L_flip^T = 0`` and
``L_obs L_flip^T = I`` (so XOR-ing it changes the predicted observable without
changing the syndrome). This is explicitly *a* representative recovery, never
"the correction produced by the CNN".

Base-recovery backends:

* ``pymatching``        -- MWPM fault estimate (graphlike codes, e.g. surface).
* ``canonical_solver``  -- deterministic GF(2) particular solution (any code).
* ``repo_baseline``     -- MWPM for surface, BP-OSD for BB.
* ``none``              -- no recovery overlay.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# GF(2) linear algebra
# --------------------------------------------------------------------------- #


def gf2_solve(check_matrix: np.ndarray, syndrome: np.ndarray) -> Optional[np.ndarray]:
    """Return a particular GF(2) solution ``x`` to ``H x = s`` (free vars = 0)."""
    h = (np.asarray(check_matrix, dtype=np.uint8) & 1).copy()
    m, n = h.shape
    aug = np.concatenate([h, (np.asarray(syndrome, dtype=np.uint8) & 1).reshape(-1, 1)], axis=1)
    pivot_cols = []
    row = 0
    for col in range(n):
        pivots = np.nonzero(aug[row:, col])[0]
        if pivots.size == 0:
            continue
        pr = row + int(pivots[0])
        aug[[row, pr]] = aug[[pr, row]]
        others = np.nonzero(aug[:, col])[0]
        others = others[others != row]
        aug[others] ^= aug[row]
        pivot_cols.append(col)
        row += 1
        if row == m:
            break
    for i in range(row, m):
        if aug[i, n] == 1 and not aug[i, :n].any():
            return None  # inconsistent (should not happen for s = H e)
    x = np.zeros(n, dtype=np.uint8)
    for i, col in enumerate(pivot_cols):
        x[col] = aug[i, n]
    return x


def gf2_inverse(mat: np.ndarray) -> Optional[np.ndarray]:
    """Invert a square GF(2) matrix, or return ``None`` if singular."""
    a = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    k = a.shape[0]
    if a.shape[0] != a.shape[1]:
        return None
    inv = np.eye(k, dtype=np.uint8)
    for col in range(k):
        pivots = np.nonzero(a[col:, col])[0]
        if pivots.size == 0:
            return None
        pr = col + int(pivots[0])
        a[[col, pr]] = a[[pr, col]]
        inv[[col, pr]] = inv[[pr, col]]
        rows = np.nonzero(a[:, col])[0]
        rows = rows[rows != col]
        a[rows] ^= a[col]
        inv[rows] ^= inv[col]
    return inv


# --------------------------------------------------------------------------- #
# Representative recovery
# --------------------------------------------------------------------------- #


class RepresentativeRecovery:
    def __init__(
        self,
        check_matrix: np.ndarray,
        obs_matrix: np.ndarray,
        dual_logicals: np.ndarray,
        p: float,
        backend: str,
        code_family: str,
    ):
        self.H = np.asarray(check_matrix, dtype=np.uint8) & 1
        self.L_obs = np.asarray(obs_matrix, dtype=np.uint8) & 1
        self.p = float(p)
        self.backend = backend
        self.code_family = code_family
        self.num_data = int(self.H.shape[1])
        self.L_flip = self._canonical_flip(self.L_obs, np.asarray(dual_logicals, dtype=np.uint8) & 1)
        self._matching = None
        self._bposd = None
        self.available = backend != "none" and self.L_flip is not None

    def _canonical_flip(self, l_obs: np.ndarray, dual: np.ndarray) -> Optional[np.ndarray]:
        """Build ``L_flip`` with ``H L_flip^T = 0`` and ``L_obs L_flip^T = I``."""
        if l_obs.shape[0] == 0 or dual.shape[0] == 0:
            return None
        b = (l_obs @ dual.T) % 2  # [k, k]
        b_inv = gf2_inverse(b)
        if b_inv is None:
            return None
        return (b_inv.T @ dual) % 2  # [k, n]

    # -- base-recovery backends ------------------------------------------- #
    def _resolved_backend(self) -> str:
        if self.backend == "repo_baseline":
            return "pymatching" if self.code_family == "surface" else "bposd"
        return self.backend

    def _ensure_matching(self):
        if self._matching is not None:
            return self._matching
        import pymatching
        from scipy.sparse import csc_matrix, identity

        rate = float(np.clip(self.p, 1e-9, 1 - 1e-9))
        weight = np.log((1 - rate) / rate)
        weights = np.full(self.num_data, weight, dtype=np.float64)
        self._matching = pymatching.Matching.from_check_matrix(
            csc_matrix(self.H),
            weights=weights,
            faults_matrix=identity(self.num_data, dtype=np.uint8, format="csc"),
        )
        return self._matching

    def _ensure_bposd(self):
        if self._bposd is not None:
            return self._bposd
        from ldpc import BpOsdDecoder as _LdpcBpOsd
        from scipy.sparse import csc_matrix

        rate = float(np.clip(self.p, 1e-9, 1 - 1e-9))
        self._bposd = _LdpcBpOsd(
            csc_matrix(self.H),
            error_channel=[rate] * self.num_data,
            max_iter=50,
            bp_method="product_sum",
            osd_method="osd_cs",
            osd_order=7,
        )
        return self._bposd

    def base_recovery_batch(self, syndromes: np.ndarray) -> np.ndarray:
        syndromes = np.asarray(syndromes, dtype=np.uint8) & 1
        backend = self._resolved_backend()
        if backend == "pymatching":
            matching = self._ensure_matching()
            return np.asarray(matching.decode_batch(syndromes), dtype=np.uint8) & 1
        if backend == "bposd":
            decoder = self._ensure_bposd()
            out = np.zeros((syndromes.shape[0], self.num_data), dtype=np.uint8)
            for i in range(syndromes.shape[0]):
                out[i] = np.asarray(decoder.decode(np.ascontiguousarray(syndromes[i])), dtype=np.uint8) & 1
            return out
        # canonical_solver (default / fallback)
        out = np.zeros((syndromes.shape[0], self.num_data), dtype=np.uint8)
        for i in range(syndromes.shape[0]):
            sol = gf2_solve(self.H, syndromes[i])
            if sol is not None:
                out[i] = sol
        return out

    def logical_representative(self, lambda_hat: np.ndarray) -> np.ndarray:
        """Data-qubit support of a *pure* logical operator for class ``lambda_hat``.

        Satisfies ``H @ rep = 0`` and ``L_obs @ rep = lambda_hat`` -> ``[N, n]``.
        """
        lam = np.asarray(lambda_hat, dtype=np.uint8) & 1
        if lam.ndim == 1:
            lam = lam.reshape(1, -1)
        return (lam @ self.L_flip) % 2

    def base_class(self, base: np.ndarray) -> np.ndarray:
        """Logical class carried by a base recovery -> ``[N, k]``."""
        return (np.asarray(base, dtype=np.uint8) @ self.L_obs.T) % 2

    def recovery_for_class(self, base: np.ndarray, base_class: np.ndarray, target_class: np.ndarray) -> np.ndarray:
        """Adjust ``base`` so its logical class becomes ``target_class`` (syndrome unchanged)."""
        target = np.asarray(target_class, dtype=np.uint8) & 1
        if target.ndim == 1:
            target = target.reshape(1, -1)
        delta = (target ^ (np.asarray(base_class, dtype=np.uint8) & 1)) % 2
        return (np.asarray(base, dtype=np.uint8) ^ ((delta @ self.L_flip) % 2))

    def representative_batch(self, syndromes: np.ndarray, lambda_hat: np.ndarray):
        """Return (representative_recovery, base_recovery, logical_representative, base_class).

        ``representative_recovery`` satisfies ``H r = s`` and ``L_obs r = lambda_hat``
        by correcting for the base recovery's own logical class.
        """
        base = self.base_recovery_batch(syndromes)
        b_class = self.base_class(base)
        r_vis = self.recovery_for_class(base, b_class, lambda_hat)
        logical_rep = self.logical_representative(lambda_hat)
        return r_vis, base, logical_rep, b_class

    def validate(self, syndromes: np.ndarray, lambda_hat: np.ndarray, recovery: np.ndarray) -> bool:
        rec = np.asarray(recovery, dtype=np.uint8) & 1
        syndrome_ok = np.array_equal((rec @ self.H.T) % 2, np.asarray(syndromes, dtype=np.uint8) & 1)
        logical_ok = np.array_equal((rec @ self.L_obs.T) % 2, np.asarray(lambda_hat, dtype=np.uint8) & 1)
        return bool(syndrome_ok and logical_ok)


def build_representative_recovery(source, config, p: float, backend: str) -> Optional[RepresentativeRecovery]:
    """Construct a :class:`RepresentativeRecovery` from a Cascade data source."""
    if backend == "none":
        return None
    task = getattr(source, "task", None)
    basis = config.model.task_basis
    if config.model.code_family == "surface" and getattr(task, "code", None) is not None:
        code = task.code
        check = task.check_matrix
        obs = task.observables_matrix
        dual = code.canonical_lz if basis == "z" else code.canonical_lx
        return RepresentativeRecovery(check, obs, dual, p, backend, "surface")
    if config.model.code_family == "bb":
        geometry = source.geometry
        logicals = geometry.logicals
        if basis == "z":
            check, obs, dual = geometry.hx, logicals.logical_x, logicals.logical_z
        else:
            check, obs, dual = geometry.hz, logicals.logical_z, logicals.logical_x
        return RepresentativeRecovery(check, obs, dual, p, backend, "bb")
    return None

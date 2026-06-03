import numpy as np
import pytest

from qldpc_bench.decoders.cascade.surface_code_capacity import RotatedSurfaceCode
from qldpc_bench.decoders.cascade_visualization.representative_recovery import (
    RepresentativeRecovery,
    gf2_inverse,
    gf2_solve,
)


def test_gf2_solve_and_inverse():
    rng = np.random.default_rng(0)
    code = RotatedSurfaceCode.build(5)
    H = code.check_matrix("z")
    e = (rng.random(code.num_data) < 0.15).astype(np.uint8)
    s = (H @ e) % 2
    x = gf2_solve(H, s)
    assert x is not None
    assert np.array_equal((H @ x) % 2, s)

    a = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8)
    a_inv = gf2_inverse(a)
    assert np.array_equal((a @ a_inv) % 2, np.eye(3, dtype=np.uint8))
    assert gf2_inverse(np.array([[1, 1], [1, 1]], dtype=np.uint8)) is None  # singular


def _recovery(distance=5, backend="canonical_solver"):
    code = RotatedSurfaceCode.build(distance)
    return code, RepresentativeRecovery(
        code.check_matrix("z"),
        code.observables_matrix("z"),
        code.canonical_lz,
        p=0.1,
        backend=backend,
        code_family="surface",
    )


def test_representative_recovery_satisfies_both_constraints():
    rng = np.random.default_rng(1)
    code, rec = _recovery()
    H, L = code.check_matrix("z"), code.observables_matrix("z")
    errors = (rng.random((32, code.num_data)) < 0.12).astype(np.uint8)
    syndromes = (errors @ H.T) % 2
    # Arbitrary predicted logical classes (independent of the true error class).
    lambda_hat = rng.integers(0, 2, size=(32, 1)).astype(np.uint8)

    r_vis, base, logical_rep, base_class = rec.representative_batch(syndromes, lambda_hat)
    # r_vis reproduces the syndrome and the predicted logical class.
    assert np.array_equal((r_vis @ H.T) % 2, syndromes)
    assert np.array_equal((r_vis @ L.T) % 2, lambda_hat)
    # base recovery reproduces the syndrome.
    assert np.array_equal((base @ H.T) % 2, syndromes)
    # logical_representative is a *pure* logical operator (zero syndrome).
    assert np.array_equal((logical_rep @ H.T) % 2, np.zeros_like(syndromes))
    assert np.array_equal((logical_rep @ L.T) % 2, lambda_hat)
    assert rec.validate(syndromes, lambda_hat, r_vis)


def test_recovery_for_class_handles_nonzero_base_class():
    rng = np.random.default_rng(2)
    code, rec = _recovery()
    H, L = code.check_matrix("z"), code.observables_matrix("z")
    errors = (rng.random((16, code.num_data)) < 0.2).astype(np.uint8)
    syndromes = (errors @ H.T) % 2
    base = rec.base_recovery_batch(syndromes)
    base_class = rec.base_class(base)
    # Force both target classes and confirm correctness regardless of base class.
    for target in (np.zeros((16, 1), np.uint8), np.ones((16, 1), np.uint8)):
        r = rec.recovery_for_class(base, base_class, target)
        assert np.array_equal((r @ H.T) % 2, syndromes)
        assert np.array_equal((r @ L.T) % 2, target)


def test_pymatching_backend_recovery():
    pytest.importorskip("pymatching")
    rng = np.random.default_rng(3)
    code, rec = _recovery(backend="pymatching")
    H, L = code.check_matrix("z"), code.observables_matrix("z")
    errors = (rng.random((16, code.num_data)) < 0.08).astype(np.uint8)
    syndromes = (errors @ H.T) % 2
    lambda_hat = rng.integers(0, 2, size=(16, 1)).astype(np.uint8)
    r_vis, base, _, _ = rec.representative_batch(syndromes, lambda_hat)
    assert np.array_equal((r_vis @ H.T) % 2, syndromes)
    assert np.array_equal((r_vis @ L.T) % 2, lambda_hat)
    assert np.array_equal((base @ H.T) % 2, syndromes)

import numpy as np

from qldpc_bench.decoders.cascade.bb import BBCodeGeometry, BUILTIN_BB_SPECS, bb_css_matrices, bb_expected_k


def test_bb_specs_commute_and_have_expected_n_k():
    for name, spec in BUILTIN_BB_SPECS.items():
        hx, hz = bb_css_matrices(spec)
        assert spec.n == spec.expected_n
        assert hx.shape == (spec.ell * spec.m, spec.n)
        assert hz.shape == (spec.ell * spec.m, spec.n)
        assert not np.any((hx @ hz.T) & 1), name
        assert bb_expected_k(spec) == spec.expected_k


def test_bb_geometry_logical_supports_shape():
    geom = BBCodeGeometry.from_spec("bb72", rounds=1)
    supports = geom.logical_supports("x")
    assert supports.shape == (geom.num_observables, 2, geom.spec.ell, geom.spec.m)
    assert supports.any(axis=(1, 2, 3)).all()


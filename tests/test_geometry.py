import numpy as np
import pytest

from robustcov.geometry import (
    affine_invariant_distance,
    det_normalize,
    log_euclidean_distance,
    spd_exp,
    spd_geodesic,
    spd_log,
    spd_power,
    trace_normalize,
    tyler_fixed_point_residual,
    tyler_objective,
)


def _spd():
    A = np.array([[2.0, 0.4], [0.4, 1.0]])
    return A


def test_trace_and_det_normalization():
    S = _spd()

    T = trace_normalize(S)
    assert np.allclose(np.trace(T), S.shape[0])

    D = det_normalize(S)
    assert np.allclose(np.linalg.det(D), 1.0)


def test_spd_log_exp_and_power():
    S = _spd()

    L = spd_log(S)
    S2 = spd_exp(L)
    assert np.allclose(S, S2)

    R = spd_power(S, 0.5)
    assert np.allclose(R @ R, S)

    I = spd_power(S, 0.0)
    assert np.allclose(I, np.eye(S.shape[0]))


def test_spd_distances_are_symmetric_and_zero_on_self():
    A = _spd()
    B = np.array([[1.4, -0.2], [-0.2, 2.5]])

    assert affine_invariant_distance(A, A) == pytest.approx(0.0, abs=1e-12)
    assert log_euclidean_distance(A, A) == pytest.approx(0.0, abs=1e-12)

    assert affine_invariant_distance(A, B) == pytest.approx(
        affine_invariant_distance(B, A)
    )
    assert log_euclidean_distance(A, B) == pytest.approx(log_euclidean_distance(B, A))


def test_spd_geodesic_endpoints():
    A = _spd()
    B = np.array([[1.4, -0.2], [-0.2, 2.5]])

    assert np.allclose(spd_geodesic(A, B, 0.0), A)
    assert np.allclose(spd_geodesic(A, B, 1.0), B)


def test_tyler_fixed_point_residual_zero_for_spherical_design():
    X = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ]
    )
    S = np.eye(2)

    resid = tyler_fixed_point_residual(S, X)
    assert resid == pytest.approx(0.0, abs=1e-12)


def test_tyler_objective_is_scale_invariant():
    X = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ]
    )
    S = np.array([[1.5, 0.2], [0.2, 0.8]])

    obj1 = tyler_objective(S, X, normalize=None)
    obj2 = tyler_objective(4.0 * S, X, normalize=None)

    assert obj1 == pytest.approx(obj2)


@pytest.mark.parametrize("bad", [
    np.diag([3., -1., -1.]), np.diag([1., 1., 0.]), -np.eye(3),
    np.zeros((3, 3)), np.empty((0, 0)), np.ones((2, 3)),
    np.array([[1., .8], [.1, 1.]]), np.diag([1., np.nan]),
    np.diag([1., np.inf]),
])
@pytest.mark.parametrize("fn", [trace_normalize, det_normalize, spd_log,
                                  lambda s: spd_power(s, .5)])
def test_spd_rejects_outside_domain(bad, fn):
    with pytest.raises(ValueError):
        fn(bad)


@pytest.mark.parametrize("normalize", [None, "trace", "det"])
@pytest.mark.parametrize("fn", [tyler_objective, tyler_fixed_point_residual])
def test_tyler_rejects_indefinite_even_with_positive_observed_forms(normalize, fn):
    S = np.diag([3., -1., -1.])
    X = np.array([[1., 0., 0.], [-1., 0., 0.], [2., .1, .1], [-2., -.1, -.1]])
    with pytest.raises(ValueError):
        fn(S, X, normalize=normalize)


@pytest.mark.parametrize("target", [0, -1, 2.5, np.nan, np.inf, True, [2]])
def test_trace_target_validation(target):
    with pytest.raises(ValueError):
        trace_normalize(_spd(), target)


@pytest.mark.parametrize("scale", [1e-250, 1e-100, 1e100, 1e250])
def test_scaled_spd_domain_and_shape(scale):
    A = _spd()
    S = scale*A
    np.testing.assert_allclose(trace_normalize(S), trace_normalize(A), rtol=1e-12)
    np.testing.assert_allclose(det_normalize(S), det_normalize(A), rtol=1e-12)
    root = spd_power(S, .5)
    np.testing.assert_allclose((root @ root)/scale, A, rtol=1e-12)
    X = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
    assert tyler_objective(S, X, normalize=None) == pytest.approx(tyler_objective(A, X, normalize=None), abs=1e-12)
    assert tyler_fixed_point_residual(S, X, normalize=None) == pytest.approx(tyler_fixed_point_residual(A, X, normalize=None))
    assert tyler_fixed_point_residual(S, X, normalize=None, relative=False)/scale == pytest.approx(tyler_fixed_point_residual(A, X, normalize=None, relative=False))


def test_rank_deficient_tyler_update_is_allowed_for_trace_and_none():
    X = np.array([[1., 1.], [-1., -1.]])
    assert tyler_fixed_point_residual(np.eye(2), X, normalize="trace") == pytest.approx(1.0)
    assert tyler_fixed_point_residual(np.eye(2), X, normalize=None) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="full-rank"):
        tyler_fixed_point_residual(np.eye(2), X, normalize="det")


@pytest.mark.parametrize("fn", [tyler_objective, tyler_fixed_point_residual])
def test_tyler_data_and_center_domain(fn):
    for X, loc in [(np.empty((0,2)), None), (np.empty((2,0)), None),
                   (np.eye(2), [np.inf,0]), (np.eye(2), [1.,0.]),
                   (np.eye(2), [1.])]:
        with pytest.raises(ValueError):
            fn(np.eye(2), X, location=loc)


def test_symmetry_tolerance_is_relative_not_absolute():
    A = _spd()
    A[0,1] += 1e-14
    np.testing.assert_allclose(trace_normalize(A), trace_normalize(.5*(A+A.T)))
    with pytest.raises(ValueError, match="symmetric"):
        trace_normalize(1e-200*np.array([[1., .2], [0., 1.]]))


def test_extreme_trace_normalization():
    np.testing.assert_allclose(trace_normalize(np.eye(2)*1e308), np.eye(2))
    np.testing.assert_allclose(trace_normalize(np.eye(2)*1e-310), np.eye(2))


def test_spd_rejects_complex_input_without_discarding_imaginary_part():
    with pytest.raises(ValueError, match="real"):
        trace_normalize(np.eye(2, dtype=complex) + 1j*np.eye(2))


def test_spd_rejects_nonrepresentable_normalized_result():
    # Normalization to trace one underflows the smallest diagonal to zero.
    S = np.diag([np.nextafter(0., 1.), 1., 1.])
    with pytest.raises(ValueError, match="positive definite"):
        trace_normalize(S, 1)


def test_tyler_det_residual_rank_screen_uses_directions_not_radii():
    X = np.array([[1e-100, 0.], [0., 1e100]])
    assert tyler_fixed_point_residual(np.eye(2), X, normalize="det") == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("a_dim,b_dim", [(1, 2), (2, 1), (2, 3)])
@pytest.mark.parametrize("operation", [affine_invariant_distance, log_euclidean_distance,
                                      lambda a, b: spd_geodesic(a, b, .5)])
def test_pairwise_spd_operations_require_matching_dimensions(a_dim, b_dim, operation):
    with pytest.raises(ValueError, match="same shape"):
        operation(np.eye(a_dim), np.eye(b_dim))


def test_deprecated_log_distance_retains_warning_and_dimension_validation():
    from robustcov.geometry import logeuclidean_distance
    with pytest.warns(DeprecationWarning, match="log_euclidean_distance"):
        with pytest.raises(ValueError, match="same shape"):
            logeuclidean_distance(np.eye(1), np.eye(2))
    A, B = _spd(), 2 * _spd()
    with pytest.warns(DeprecationWarning):
        assert logeuclidean_distance(A, B) == log_euclidean_distance(A, B)

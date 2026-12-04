# Copyright 2026 Shohruh Miryusupov
# SPDX-License-Identifier: Apache-2.0
"""LS002 numerical-domain follow-up: fixed float64 range regressions."""

import numpy as np
import pytest

from robustcov.geometry import (
    affine_invariant_distance,
    spd_exp,
    spd_geodesic,
    spd_log,
    spd_power,
    trace_normalize,
)


@pytest.mark.parametrize("scale,power,expected", [
    (1e-308, -1, 1e308),
    (1e308, 1, 1e308),
    (1e-250, .5, 1e-125),
    (np.nextafter(0., 1.), 1, np.nextafter(0., 1.)),
])
def test_power_representable_extreme_scale(scale, power, expected):
    result = spd_power(scale * np.eye(2), power)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result / expected, np.eye(2), rtol=2e-13, atol=0.)
    np.linalg.cholesky(result / expected)


@pytest.mark.parametrize("scale,power", [(1e-200, 2), (1e200, 2), (1e-320, -1)])
def test_power_unrepresentable_extreme_scale(scale, power):
    with pytest.raises(ValueError, match="representable"):
        spd_power(scale * np.eye(2), power)


@pytest.mark.parametrize("power", [np.nan, np.inf, -np.inf, [1.], np.array([1.]),
                                    1+0j, np.array(1+1j), True, np.array(True), "1"])
def test_power_requires_finite_real_scalar(power):
    with pytest.raises(ValueError, match="finite real scalar"):
        spd_power(np.eye(2), power)


def test_power_accepts_zero_dimensional_numeric_scalar():
    np.testing.assert_array_equal(spd_power(4*np.eye(2), np.array(.5)), 2*np.eye(2))


@pytest.mark.parametrize("target", [np.bool_(True), np.array(True), np.array(False),
                                      np.array(True, dtype=object), np.array(2+0j)])
def test_trace_rejects_nonreal_or_boolean_scalar_array(target):
    with pytest.raises(ValueError, match="positive finite integer"):
        trace_normalize(np.eye(2), target)


def test_trace_accepts_numeric_scalar_array():
    np.testing.assert_array_equal(trace_normalize(np.eye(2), np.array(4)), 2*np.eye(2))


def test_finite_input_with_spectral_value_above_float64_max():
    # Eigenvalues of A / 1e308 are 2.1 and 0.3. The root and log of A
    # are representable even though its leading eigenvalue is not.
    A0 = np.array([[1.2, .9], [.9, 1.2]])
    A = 1e308 * A0
    root = spd_power(A, .5) / 1e154
    np.testing.assert_allclose(root @ root, A0, rtol=3e-13)
    V = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    expected_log = (V * (np.log([2.1, .3]) + np.log(1e308))) @ V.T
    np.testing.assert_allclose(spd_log(A), expected_log, rtol=1e-12, atol=2e-13)


def test_power_and_exp_with_nonrepresentable_spectral_weight_but_finite_entries():
    # Both transformed matrices have eigenvalue > max but finite entries.
    V = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    weights = np.array([2.1, .3])
    expected = (V * weights) @ V.T
    A = (V * np.sqrt(weights)) @ V.T * 1e154
    np.testing.assert_allclose(spd_power(A, 2.) / 1e308, expected, rtol=3e-13)
    logA = (V * (np.log(weights) + np.log(1e308))) @ V.T
    np.testing.assert_allclose(spd_exp(logA) / 1e308, expected, rtol=4e-13)


@pytest.mark.parametrize("log_scale,expected", [(np.log(1e308), 1e308),
                                                  (np.log(1e-308), 1e-308)])
def test_exponential_representable_scale(log_scale, expected):
    result = spd_exp(log_scale*np.eye(2))
    np.testing.assert_allclose(result / expected, np.eye(2), rtol=2e-13, atol=0.)


@pytest.mark.parametrize("log_scale", [1000., -1000.])
def test_exponential_unrepresentable_scale(log_scale):
    with pytest.raises(ValueError, match="representable"):
        spd_exp(log_scale*np.eye(2))


@pytest.mark.parametrize("scale", [1e-308, 1e308])
def test_geodesic_equal_extreme_endpoints(scale):
    A = scale*np.eye(2)
    np.testing.assert_allclose(spd_geodesic(A, A, .5)/scale, np.eye(2), rtol=2e-13, atol=0.)


def test_geodesic_and_distance_at_extreme_scale_ratio():
    A, B = 1e-308*np.eye(2), 1e308*np.eye(2)
    np.testing.assert_allclose(spd_geodesic(A, B, .5), np.eye(2), rtol=2e-13, atol=0.)
    np.testing.assert_array_equal(spd_geodesic(A, B, 0), A)
    np.testing.assert_array_equal(spd_geodesic(A, B, 1), B)
    expected = np.sqrt(2.) * (np.log(1e308) - np.log(1e-308))
    assert affine_invariant_distance(A, B) == pytest.approx(expected, rel=2e-13)
    assert affine_invariant_distance(B, A) == pytest.approx(expected, rel=2e-13)


def test_geodesic_nonspherical_extreme_scale_ratio():
    A0 = np.array([[2., .4], [.4, 1.]])
    B0 = np.array([[1., -.2], [-.2, 1.5]])
    expected = spd_geodesic(A0, B0, .5)
    actual = spd_geodesic(1e-308*A0, 1e308*B0, .5)
    np.testing.assert_allclose(actual, expected, rtol=3e-13)


@pytest.mark.parametrize("t", [-1., 2.])
def test_geodesic_unrepresentable_extrapolation(t):
    with pytest.raises(ValueError, match="representable"):
        spd_geodesic(1e-308*np.eye(2), 1e308*np.eye(2), t)


@pytest.mark.parametrize("t", [np.nan, np.inf, [0.5], 0.5+0j, np.array(True)])
def test_geodesic_requires_finite_real_scalar(t):
    with pytest.raises(ValueError, match="finite real scalar"):
        spd_geodesic(np.eye(2), np.eye(2), t)


def test_large_diagonal_does_not_erase_subnormal_off_diagonal_on_symmetrization():
    # The helper is deliberately tested directly: a later spectral solve
    # need not resolve such a tiny off-diagonal entry.
    from robustcov.geometry import _as_square_matrix
    A = np.array([[1e308, np.nextafter(0., 1.)], [np.nextafter(0., 1.), 1e308]])
    np.testing.assert_array_equal(_as_square_matrix(A), A)


# LS002 re-review: the final result, not an isolated spectral power, must be
# representable. This is the exact scalar grid specified in the Codex review.
_GEODESIC_EXPONENTS = [-308, -200, -100, 0, 100, 200, 308]
_GEODESIC_PARAMETERS = [-3., -1., 0., .25, .5, 1., 2., 4.]
_GEODESIC_GRID = [(a, b, t) for a in _GEODESIC_EXPONENTS
                  for b in _GEODESIC_EXPONENTS for t in _GEODESIC_PARAMETERS
                  if -300 <= (1-t)*a + t*b <= 300]


@pytest.mark.parametrize("a,b,t", _GEODESIC_GRID)
def test_geodesic_representable_extrapolation_grid(a, b, t):
    I = np.eye(2)
    expected_scale = 10.**((1-t)*a + t*b)
    result = spd_geodesic(10.**a*I, 10.**b*I, t)
    np.testing.assert_allclose(result / expected_scale, I, rtol=2e-12, atol=0.)
    np.linalg.cholesky(result / expected_scale)


@pytest.mark.parametrize("a,b,t", [(200, 100, 4.), (-200, -100, 4.),
                                   (200, 100, -1.), (-200, -100, -1.)])
def test_geodesic_scaled_noncommuting_extrapolation_and_reversal(a, b, t):
    A0 = np.array([[2., .4], [.4, 1.]])
    B0 = np.array([[1., -.2], [-.2, 1.5]])
    # Independent reference: Cholesky congruence rather than symmetric root.
    L = np.linalg.cholesky(A0)
    Li = np.linalg.inv(L)
    C = Li @ B0 @ Li.T
    vals, U = np.linalg.eigh(C)
    V = L @ U
    expected = (V * vals**t) @ V.T
    scale = 10.**((1-t)*a + t*b)
    A, B = 10.**a*A0, 10.**b*B0
    np.testing.assert_allclose(spd_geodesic(A, B, t)/scale, expected, rtol=2e-12)
    np.testing.assert_allclose(spd_geodesic(B, A, 1-t)/scale, expected, rtol=2e-12)


@pytest.mark.parametrize("t", [1e308, -1e308, 0., 1.])
def test_geodesic_constant_endpoint_large_finite_parameter(t):
    A = np.array([[2., .4], [.4, 1.]])
    np.testing.assert_array_equal(spd_geodesic(A, A, t), A)
    np.testing.assert_array_equal(spd_geodesic(2*np.eye(2), 2*np.eye(2), t), 2*np.eye(2))


@pytest.mark.parametrize("a,b,t", [(200, 100, 6.), (-200, -100, 6.),
                                    (200, 100, -3.), (-200, -100, -3.)])
def test_geodesic_rejects_genuinely_unrepresentable_final_scale(a, b, t):
    with pytest.raises(ValueError, match="representable"):
        spd_geodesic(10.**a*np.eye(2), 10.**b*np.eye(2), t)

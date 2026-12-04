# Copyright 2026 Shohruh Miryusupov
# SPDX-License-Identifier: Apache-2.0

"""SPD-geometry utilities for robust covariance and scatter estimators.

This module provides small, dependency-light utilities for working with
symmetric positive definite (SPD) covariance and scatter matrices.  The functions
are useful for Tyler-style shape estimators, regularized scatter paths,
covariance comparison, and robust Mahalanobis geometry.

The module intentionally provides utilities and diagnostics only.  It does not
claim convergence or optimality guarantees for every estimator using these
geometric quantities.
"""

from __future__ import annotations

import warnings
from numbers import Real

import numpy as np


# Relative symmetry tolerance; no absolute tolerance tied to covariance units.
_SYMMETRY_RTOL = 1e-12


def _symmetric_average(A: np.ndarray) -> np.ndarray:
    """Average finite entries, retaining ordinary arithmetic and subnormals."""
    with np.errstate(over="ignore", under="ignore"):
        out = 0.5 * (A + A.T)
        # Only sums that overflow need the half-before-add form. Applying it
        # globally could erase otherwise representable subnormal entries.
        overflow = np.isinf(out)
        if np.any(overflow):
            out[overflow] = 0.5 * A[overflow] + 0.5 * A.T[overflow]
    return out


def _as_square_matrix(A: np.ndarray, *, name: str = "A") -> np.ndarray:
    if np.iscomplexobj(A):
        raise ValueError(f"{name} must be real")
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty square 2D array")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name} must contain only finite values")
    scale = float(np.max(np.abs(A)))
    if scale:
        scaled = A / scale
        if np.max(np.abs(scaled - scaled.T)) > _SYMMETRY_RTOL:
            raise ValueError(f"{name} must be symmetric (relative tolerance 1e-12)")
    return _symmetric_average(A)


def _require_spd(A: np.ndarray, *, name: str = "A") -> np.ndarray:
    A = _as_square_matrix(A, name=name)
    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        raise ValueError(f"{name} must be symmetric positive definite")
    # Factor at unit entry scale, avoiding an absolute eigenvalue floor.
    # Failure may reflect numerical singularity; no projection or ridge is used.
    try:
        np.linalg.cholesky(A / scale)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} must be symmetric positive definite (numerically factorizable)") from exc
    return A


def _eigh_spd(A: np.ndarray, *, name: str = "A", tol: float | None = None):
    A = _require_spd(A, name=name)
    vals, vecs = np.linalg.eigh(A)
    # A positive but small absolute scale is not a domain error. An
    # eigensolver unable to resolve a positive eigenvalue is a numerical error.
    if not np.all(np.isfinite(vals)) or np.min(vals) <= (0.0 if tol is None else tol):
        raise ValueError(f"{name} must have numerically resolvable positive eigenvalues")
    return vals, vecs


def _real_scalar(value, *, name: str):
    """Accept real numeric scalars, including zero-dimensional numeric arrays."""
    try:
        value = np.asarray(value)
        if value.ndim != 0:
            raise ValueError
        value = value.item()
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError
        if not np.isfinite(float(value)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    return value


def _target_trace(p, dim: int) -> int:
    if p is None:
        return dim
    try:
        p = _real_scalar(p, name="target trace")
        target = int(p)
        if target <= 0 or p != target:
            raise ValueError
        if not np.isfinite(float(target)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("target trace must be a positive finite integer") from exc
    return target


def _normalize_positive_trace(S: np.ndarray, target: int) -> np.ndarray:
    # Used also for the potentially rank-deficient PSD Tyler update.
    # Ordinary arithmetic is deliberately unchanged; scale only if necessary.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        tr = float(np.trace(S))
        factor = target / tr if tr > 0.0 and np.isfinite(tr) else np.inf
        if 0.0 < factor < np.inf and tr >= np.finfo(float).tiny:
            out = S * factor
        else:
            scale = float(np.max(np.abs(S)))
            if scale == 0.0:
                raise ValueError("S must have positive trace")
            scaled = S / scale
            tr_scaled = float(np.trace(scaled))
            if tr_scaled <= 0.0 or not np.isfinite(tr_scaled):
                raise ValueError("S must have positive trace")
            out = (scaled / tr_scaled) * target
    if not np.all(np.isfinite(out)):
        raise ValueError("normalized trace matrix is not representable")
    return out


def trace_normalize(S: np.ndarray, p: int | None = None) -> np.ndarray:
    """Normalize an SPD matrix to have trace ``p``.

    Parameters
    ----------
    S : array-like of shape (p, p)
        Symmetric positive definite matrix.
    p : int, optional
        Positive integer target trace. Defaults to the matrix dimension.

    Returns
    -------
    S_norm : ndarray of shape (p, p)
        Trace-normalized matrix.
    """
    S = _require_spd(S, name="S")
    out = _normalize_positive_trace(S, _target_trace(p, S.shape[0]))
    _require_spd(out, name="normalized S")
    return out


def det_normalize(S: np.ndarray) -> np.ndarray:
    """Normalize an SPD matrix to determinant one; reject non-SPD input."""
    S = _require_spd(S, name="S")
    dim = S.shape[0]
    scale = float(np.max(np.abs(S)))
    # Preserve the existing log-determinant arithmetic for ordinary scales.
    # At extreme scales use the equivalent scale-free expression instead.
    A = S if 1e-150 <= scale <= 1e150 else S / scale
    sign, logdet = np.linalg.slogdet(A)
    if sign <= 0 or not np.isfinite(logdet):
        raise ValueError("S must have a numerically resolvable positive determinant")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        out = A / np.exp(logdet / dim)
    if not np.all(np.isfinite(out)):
        raise ValueError("determinant-normalized matrix is not representable")
    _require_spd(out, name="normalized S")
    return out


def _finite_symmetric_result(A: np.ndarray, *, name: str) -> np.ndarray:
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name} is not numerically representable")
    return _symmetric_average(A)


def _spd_result(A: np.ndarray, *, name: str) -> np.ndarray:
    # Internal products need not satisfy the external symmetry tolerance
    # before averaging. A finite, numerically SPD result is still required.
    A = _finite_symmetric_result(A, name=name)
    try:
        return _require_spd(A, name=name)
    except ValueError as exc:
        raise ValueError(f"{name} is not numerically representable as SPD") from exc


def _log_eigenpairs(A: np.ndarray, *, name: str = "A"):
    try:
        vals, vecs = _eigh_spd(A, name=name)
        return np.log(vals), vecs
    except (ValueError, np.linalg.LinAlgError):
        # A finite SPD matrix can have an eigenvalue above float64's
        # maximum. Factor a scale-free matrix before taking logarithms.
        A = _require_spd(A, name=name)
        scale = float(np.max(np.abs(A)))
        vals, vecs = _eigh_spd(A / scale, name=f"scaled {name}")
        return np.log(vals) + np.log(scale), vecs


def _scale_by_log(A: np.ndarray, log_scale: float) -> np.ndarray:
    """Scale a matrix without materializing a possibly overflowing scalar."""
    if not np.isfinite(log_scale):
        raise ValueError("matrix scale is not numerically representable")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        return np.copysign(np.exp(np.log(np.abs(A)) + log_scale), A)


def _spectral_spd_result(vecs, weights, log_weights, *, name: str):
    # Keep the original spectral arithmetic whenever it is representable.
    if np.any(weights == 0.0) or not np.all(np.isfinite(log_weights)):
        raise ValueError(f"{name} is not numerically representable as SPD")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.all(np.isfinite(weights)):
            out = (vecs * weights) @ vecs.T
            if np.all(np.isfinite(out)):
                return _spd_result(out, name=name)
        # A spectral weight (or an intermediate product) may exceed float64
        # even though individual entries of the final matrix can be stored.
        shift = float(np.max(log_weights))
        scaled_weights = np.exp(log_weights - shift)
        if np.any(scaled_weights == 0.0):
            raise ValueError(f"{name} is not numerically representable as SPD")
        scaled = (vecs * scaled_weights) @ vecs.T
        out = _scale_by_log(_finite_symmetric_result(scaled, name=name), shift)
    return _spd_result(out, name=name)


def spd_power(A: np.ndarray, power: float) -> np.ndarray:
    """Matrix power for SPD input and a finite real scalar exponent.

    Raise ValueError if a numerically SPD result cannot be represented.
    """
    power = float(_real_scalar(power, name="power"))
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        try:
            vals, vecs = _eigh_spd(A, name="A")
        except (ValueError, np.linalg.LinAlgError):
            log_vals, vecs = _log_eigenpairs(A)
            log_weights = log_vals * float(power)
            weights = np.exp(log_weights)
        else:
            weights = vals**power
            log_weights = np.log(vals) * float(power)
    return _spectral_spd_result(vecs, weights, log_weights, name="SPD power result")


def spd_log(A: np.ndarray) -> np.ndarray:
    """Principal matrix logarithm of an SPD matrix."""
    log_vals, vecs = _log_eigenpairs(A)
    out = (vecs * log_vals) @ vecs.T
    return _finite_symmetric_result(out, name="SPD logarithm result")


def spd_exp(A: np.ndarray) -> np.ndarray:
    """Matrix exponential of a symmetric matrix.

    The input only needs to be symmetric; the result is SPD. Raise ValueError
    if a numerically SPD result cannot be represented.
    """
    A = _as_square_matrix(A, name="A")
    vals, vecs = np.linalg.eigh(A)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weights = np.exp(vals)
    return _spectral_spd_result(vecs, weights, vals, name="SPD exponential result")


def _congruence(A_inv_sqrt, B):
    # The validated operands define a symmetric matrix in exact arithmetic.
    # Do not impose the external symmetry tolerance on the rounded product.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        C = A_inv_sqrt @ B @ A_inv_sqrt
    return _finite_symmetric_result(C, name="A^{-1/2} B A^{-1/2}")


def _endpoint_scales(A, B):
    return float(np.max(np.abs(A))), float(np.max(np.abs(B)))


def _extreme_scale_ratio(sa, sb):
    return abs(np.log(sb) - np.log(sa)) > np.log(1e150)


def affine_invariant_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Affine-invariant Riemannian distance between two SPD matrices.

    Computes

    ``|| log(A^{-1/2} B A^{-1/2}) ||_F``.
    """
    A = _require_spd(A, name="A")
    B = _require_spd(B, name="B")
    if A.shape != B.shape:
        raise ValueError("A and B must have the same shape")
    sa, sb = _endpoint_scales(A, B)
    if _extreme_scale_ratio(sa, sb):
        # Separate the scalar ratio from the congruence: B/A may not be
        # representable although its logarithm is.
        C = _congruence(spd_power(A / sa, -0.5), B / sb)
        log_vals, _ = _log_eigenpairs(C, name="scaled congruence")
        log_vals = log_vals + (np.log(sb) - np.log(sa))
    else:
        C = _congruence(spd_power(A, -0.5), B)
        log_vals, _ = _log_eigenpairs(C, name="A^{-1/2} B A^{-1/2}")
    result = float(np.linalg.norm(log_vals))
    if not np.isfinite(result):
        raise ValueError("affine-invariant distance is not numerically representable")
    return result


def log_euclidean_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Log-Euclidean distance between two SPD matrices of the same shape."""
    LA = spd_log(A)
    LB = spd_log(B)
    if LA.shape != LB.shape:
        raise ValueError("A and B must have the same shape")
    return float(np.linalg.norm(LA - LB, ord="fro"))


def logeuclidean_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Deprecated compatibility name for :func:`log_euclidean_distance`."""
    warnings.warn(
        "logeuclidean_distance is deprecated; use log_euclidean_distance. "
        "logeuclidean_distance is planned for removal no earlier than robustcov 0.4.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    return log_euclidean_distance(A, B)


def _scaled_geodesic(A, B, t, sa, sb):
    """Evaluate the powered congruence with endpoint scale in log weights."""
    A0, B0 = A / sa, B / sb
    root = spd_power(A0, 0.5)
    C = _congruence(spd_power(A0, -0.5), B0)
    log_vals, vecs = _log_eigenpairs(C, name="scaled congruence")
    log_ratio = np.log(sb) - np.log(sa)
    if abs(log_ratio) < np.log(2.0):
        # Avoid cancellation of nearly equal logarithms of large scales.
        log_ratio = np.log1p((sb - sa) / sa)
    # G_t = V diag(exp(log(sa) + t*(log(sb/sa) + log(lambda)))) V.T,
    # with V = A0**(1/2) U. Never materialize C**t or the scalar
    # endpoint factor in isolation: either can be outside float64 range.
    V = root @ vecs
    col_scale = np.max(np.abs(V), axis=0)
    if np.any(col_scale == 0.0) or not np.all(np.isfinite(col_scale)):
        raise ValueError("SPD geodesic result is not numerically representable")
    V = V / col_scale
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if 0.0 <= t <= 1.0:
            # Keep the bounded shape term separate from the endpoint-scale
            # cancellation during interpolation (e.g. 1e-308 to 1e308).
            log_scale = (1.0 - t) * np.log(sa) + t * np.log(sb)
            log_weights = log_scale + t * log_vals
        else:
            # For extrapolation combine the ratio with each shape eigenvalue
            # before multiplication by t; the two terms can cancel.
            log_weights = np.log(sa) + t * (log_vals + log_ratio)
        log_weights = log_weights + 2.0 * np.log(col_scale)
        if not np.all(np.isfinite(log_weights)):
            raise ValueError("SPD geodesic result is not numerically representable")
        shift = float(np.max(log_weights))
        weights = np.exp(log_weights - shift)
        if np.any(weights == 0.0):
            raise ValueError("SPD geodesic result is not numerically representable as SPD")
        scaled = (V * weights) @ V.T
        out = _scale_by_log(_finite_symmetric_result(scaled, name="scaled SPD geodesic"), shift)
    return _spd_result(out, name="SPD geodesic result")


def spd_geodesic(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    """Affine-invariant geodesic between two SPD matrices.

    Parameters
    ----------
    A, B : array-like of shape (p, p)
        SPD endpoint matrices.
    t : float
        Finite real geodesic parameter. ``t=0`` returns ``A`` and ``t=1``
        returns ``B``. Extrapolation is permitted if the result is numerically
        representable as SPD.
    """
    A = _require_spd(A, name="A")
    B = _require_spd(B, name="B")
    if A.shape != B.shape:
        raise ValueError("A and B must have the same shape")
    t = float(_real_scalar(t, name="t"))
    if t == 0.0 or np.array_equal(A, B):
        # The constant geodesic needs no eigensolve (especially for large t).
        return A
    if t == 1.0:
        return B
    sa, sb = _endpoint_scales(A, B)
    if not _extreme_scale_ratio(sa, sb):
        # Keep the existing ordinary-scale path and its arithmetic. Screen
        # extrapolations before powering: even a nonzero subnormal intermediate
        # can lose accuracy that final scaling cannot recover.
        try:
            root = spd_power(A, 0.5)
            C = _congruence(spd_power(A, -0.5), B)
            safe = True
            if t < 0.0 or t > 1.0:
                log_vals, _ = _log_eigenpairs(C, name="A^{-1/2} B A^{-1/2}")
                with np.errstate(over="ignore", invalid="ignore"):
                    safe = bool(np.all(np.abs(t * log_vals) <= np.log(1e150)))
            if safe:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    out = root @ spd_power(C, t) @ root
                return _spd_result(out, name="SPD geodesic result")
        except (ValueError, np.linalg.LinAlgError):
            # External inputs have already been validated. An intermediate
            # range failure is not proof that the final result is impossible.
            pass
    return _scaled_geodesic(A, B, t, sa, sb)


def _center_data(X: np.ndarray, location: np.ndarray | None = None) -> np.ndarray:
    if np.iscomplexobj(X):
        raise ValueError("X must be real")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a nonempty 2D array")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")

    if location is None:
        return X

    if np.iscomplexobj(location):
        raise ValueError("location must be real")
    loc = np.asarray(location, dtype=float)
    if loc.shape != (X.shape[1],):
        raise ValueError("location must have shape (n_features,)")
    if not np.all(np.isfinite(loc)):
        raise ValueError("location must contain only finite values")
    with np.errstate(over="ignore", invalid="ignore"):
        Z = X - loc
    if not np.all(np.isfinite(Z)):
        raise ValueError("centered observations must be finite")
    return Z


def _normalize_shape(S: np.ndarray, normalize: str | None) -> np.ndarray:
    if normalize is None:
        return _require_spd(S, name="S")
    if normalize == "trace":
        return trace_normalize(S)
    if normalize == "det":
        return det_normalize(S)
    raise ValueError("normalize must be one of {'trace', 'det', None}")


def _working_shape(S: np.ndarray, normalize: str | None):
    S = _normalize_shape(S, normalize)
    scale = float(np.max(np.abs(S)))
    if normalize is None and not 1e-150 <= scale <= 1e150:
        return S / scale, scale
    return S, 1.0


def tyler_objective(
    S: np.ndarray,
    X: np.ndarray,
    *,
    location: np.ndarray | None = None,
    normalize: str | None = "trace",
) -> float:
    """Scale-invariant Tyler shape objective.

    For centered observations ``z_i`` and dimension ``p``, this computes

    ``log det(S) + (p / n) sum_i log(z_i.T inv(S) z_i)``.

    The objective is scale-invariant in ``S``; optional normalization is applied
    for numerical consistency and to match common shape conventions.
    """
    Z = _center_data(X, location=location)
    n_samples, n_features = Z.shape

    S, _ = _working_shape(S, normalize)
    if S.shape != (n_features, n_features):
        raise ValueError("S shape must match X feature dimension")

    sign, logdet = np.linalg.slogdet(S)
    if sign <= 0 or not np.isfinite(logdet):
        raise ValueError("S must have a numerically resolvable positive determinant")

    precision = np.linalg.inv(S)
    q = np.einsum("ij,jk,ik->i", Z, precision, Z)
    if np.any(q <= 0.0) or not np.all(np.isfinite(q)):
        raise ValueError("all centered observations must have positive quadratic form")

    return float(logdet + (n_features / n_samples) * np.sum(np.log(q)))


def tyler_fixed_point_residual(
    S: np.ndarray,
    X: np.ndarray,
    *,
    location: np.ndarray | None = None,
    normalize: str | None = "trace",
    relative: bool = True,
) -> float:
    """Fixed-point residual for the Tyler shape equation.

    The Tyler update is

    ``T(S) = (p / n) sum_i z_i z_i.T / (z_i.T inv(S) z_i)``.

    This function returns the Frobenius norm of ``T(S) - S`` after applying the
    requested shape normalization.  If ``relative=True``, the value is divided by
    ``||S||_F``. Trace or no normalization also permits a singular PSD
    update; determinant normalization requires full rank.
    """
    Z = _center_data(X, location=location)
    n_samples, n_features = Z.shape

    S, _scale = _working_shape(S, normalize)
    if S.shape != (n_features, n_features):
        raise ValueError("S shape must match X feature dimension")

    precision = np.linalg.inv(S)
    q = np.einsum("ij,jk,ik->i", Z, precision, Z)
    if np.any(q <= 0.0) or not np.all(np.isfinite(q)):
        raise ValueError("all centered observations must have positive quadratic form")

    update = (n_features / n_samples) * ((Z / q[:, None]).T @ Z)
    # The update is PSD by construction, but can be singular when Z does
    # not span the feature space. Trace and unnormalized residuals remain
    # well-defined; determinant-one normalization does not.
    update = _as_square_matrix(update, name="Tyler update")
    if normalize == "trace":
        update = _normalize_positive_trace(update, n_features)
    elif normalize == "det":
        # Screen rank on directions, not raw radii, so widely separated
        # observation magnitudes cannot alone cause a numerical rank failure.
        directions = Z / np.max(np.abs(Z), axis=1, keepdims=True)
        if np.linalg.matrix_rank(directions) < n_features:
            raise ValueError("determinant normalization requires a full-rank (numerically resolvable) Tyler update")
        update = det_normalize(update)

    residual = float(np.linalg.norm(update - S, ord="fro"))
    if relative:
        denom = float(np.linalg.norm(S, ord="fro"))
        if denom > 0.0:
            residual /= denom
    else:
        residual *= _scale
    if not np.isfinite(residual):
        raise ValueError("Tyler residual is not numerically representable")
    return residual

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

import numpy as np


# Relative symmetry tolerance; no absolute tolerance tied to covariance units.
_SYMMETRY_RTOL = 1e-12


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
    # Preserve the original arithmetic except where adding would overflow.
    if scale > np.finfo(float).max / 2:
        return 0.5 * A + 0.5 * A.T
    return 0.5 * (A + A.T)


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


def _target_trace(p, dim: int) -> int:
    if p is None:
        return dim
    try:
        if isinstance(p, (bool, np.bool_)) or np.ndim(p) != 0:
            raise ValueError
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


def spd_power(A: np.ndarray, power: float) -> np.ndarray:
    """Matrix power for a symmetric positive definite matrix."""
    vals, vecs = _eigh_spd(A, name="A")
    out = (vecs * (vals**power)) @ vecs.T
    return 0.5 * (out + out.T)


def spd_log(A: np.ndarray) -> np.ndarray:
    """Principal matrix logarithm of an SPD matrix."""
    vals, vecs = _eigh_spd(A, name="A")
    out = (vecs * np.log(vals)) @ vecs.T
    return 0.5 * (out + out.T)


def spd_exp(A: np.ndarray) -> np.ndarray:
    """Matrix exponential of a symmetric matrix.

    The input only needs to be symmetric; the result is SPD.
    """
    A = _as_square_matrix(A, name="A")
    vals, vecs = np.linalg.eigh(A)
    out = (vecs * np.exp(vals)) @ vecs.T
    return 0.5 * (out + out.T)


def affine_invariant_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Affine-invariant Riemannian distance between two SPD matrices.

    Computes

    ``|| log(A^{-1/2} B A^{-1/2}) ||_F``.
    """
    A = _as_square_matrix(A, name="A")
    B = _require_spd(B, name="B")
    A_inv_sqrt = spd_power(A, -0.5)
    C = A_inv_sqrt @ B @ A_inv_sqrt
    # Both external operands have already been validated. This congruence
    # is symmetric in exact arithmetic, but cancellation in the internal
    # products can exceed the external-input relative symmetry tolerance
    # for ill-conditioned matrices. Retain the original symmetric arithmetic
    # before checking the SPD spectrum; do not clip or regularize eigenvalues.
    C = 0.5 * (C + C.T)
    vals, _ = _eigh_spd(C, name="A^{-1/2} B A^{-1/2}")
    return float(np.linalg.norm(np.log(vals)))


def log_euclidean_distance(A: np.ndarray, B: np.ndarray) -> float:
    """Log-Euclidean distance between two SPD matrices."""
    LA = spd_log(A)
    LB = spd_log(B)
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


def spd_geodesic(A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
    """Affine-invariant geodesic between two SPD matrices.

    Parameters
    ----------
    A, B : array-like of shape (p, p)
        SPD endpoint matrices.
    t : float
        Geodesic parameter.  ``t=0`` returns ``A`` and ``t=1`` returns ``B``.
    """
    A = _as_square_matrix(A, name="A")
    B = _require_spd(B, name="B")
    t = float(t)

    A_sqrt = spd_power(A, 0.5)
    A_inv_sqrt = spd_power(A, -0.5)
    C = A_inv_sqrt @ B @ A_inv_sqrt
    # Both external operands have already been validated. This congruence
    # is symmetric in exact arithmetic, but cancellation in the internal
    # products can exceed the external-input relative symmetry tolerance
    # for ill-conditioned matrices. Retain the original symmetric arithmetic
    # before checking the SPD spectrum; do not clip or regularize eigenvalues.
    C = 0.5 * (C + C.T)
    out = A_sqrt @ spd_power(C, t) @ A_sqrt
    return 0.5 * (out + out.T)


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

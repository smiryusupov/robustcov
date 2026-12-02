# Copyright 2026 Shohruh Miryusupov
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from ._native import require_native
from ._estimator import EstimatorMixin
from ._utils import check_array, mahalanobis_squared, median_impute, radial_kurtosis, robust_radial_scale
from .parallel import thread_limit
from ._mcd_finite_sample import pison_factors


class ConvergenceWarning(UserWarning):
    pass


def _mcd_consistency_factor(retained_fraction: float, n_features: int) -> float:
    """Return the Gaussian consistency factor for a truncated covariance."""
    retained_fraction = float(retained_fraction)
    n_features = int(n_features)
    if not (0.0 < retained_fraction <= 1.0):
        raise ValueError("retained_fraction must be in (0, 1]")
    if n_features < 1:
        raise ValueError("n_features must be positive")
    if retained_fraction >= 1.0 - 1e-15:
        return 1.0
    quantile = float(chi2.ppf(retained_fraction, n_features))
    denominator = float(chi2.cdf(quantile, n_features + 2))
    if not np.isfinite(quantile) or not np.isfinite(denominator) or denominator <= 0.0:
        raise RuntimeError("failed to compute FastMCD chi-square calibration")
    return retained_fraction / denominator


def _fast_mcd_calibration(
    n_samples: int,
    n_features: int,
    h: int,
    reweight_alpha: float,
) -> tuple[float, float, float]:
    """Compute exact raw and reweighted Gaussian calibration constants."""
    raw_fraction = h / float(n_samples)
    raw_factor = _mcd_consistency_factor(raw_fraction, n_features)
    reweight_cutoff = float(chi2.ppf(reweight_alpha, n_features))
    reweight_factor = _mcd_consistency_factor(reweight_alpha, n_features)
    if not np.isfinite(reweight_cutoff) or reweight_cutoff <= 0.0:
        raise RuntimeError("failed to compute FastMCD reweighting cutoff")
    return raw_factor, reweight_cutoff, reweight_factor


@dataclass(repr=False)
class BaseRobustCovariance(EstimatorMixin):
    assume_centered: bool = False
    store_precision: bool = True
    scale_correction: str = "none"
    tail_diagnostics: bool = True
    missing_values: str = "raise"

    def mahalanobis(self, X):
        if not hasattr(self, "precision_"):
            raise RuntimeError("Estimator is not fitted")
        return mahalanobis_squared(
            X,
            self.location_,
            self.precision_,
            allow_nan=getattr(self, "missing_values", "raise") == "median",
            impute_values=getattr(self, "impute_values_", None),
        )

    def score_samples(self, X):
        return -0.5 * self.mahalanobis(X)

    def predict(self, X, alpha: float = 0.975):
        d2 = self.mahalanobis(X)
        cutoff = chi2.ppf(alpha, self.n_features_in_)
        return np.where(d2 <= cutoff, 1, -1)

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X)


class FastMCD(BaseRobustCovariance):
    """Fast minimum covariance determinant estimator backed by C++ kernels.

    The implementation uses random elemental starts, short initial C-steps, keeps the
    best determinant candidates, then fully polishes those candidates. ``quality``
    controls the speed/accuracy tradeoff while explicit ``n_init``/``n_best`` values
    remain available for benchmarking.

    The default ``search="improved"`` reproduces the patched hybrid search.
    Use ``search="legacy"`` for the historical search and calibration. The improved
    search uses a hybrid of elemental (p+1), full-h and deterministic median
    starts competing after family-specific screening, unregularized C-steps, a ceiling default
    h, and a larger polish pool. No finite random search guarantees the global
    optimum. Each random family retains up to n_best finalists (the median
    start competes in the full-h pool); the union is polished. ``search="full_h_only"`` reproduces the v008 proposal for
    diagnostics. Exact search scores the ML-denominator raw subset covariance;
    legacy and full-h-only retain the historical h-1 calibration convention.
    Improved mode uses the Pison et al. analytical finite-sample correction
    where defined, including an ML-denominator conversion; explicit
    ``reweight_calibration="asymptotic"`` disables that change. The correction
    changes the raw distance mask, not the raw subset objective. For p>=50
    the fast preset uses a trimmed hybrid budget; elemental starts retain the
    historical count. ``hybrid_full_starts`` overrides the full-h family size.
    Exact C-steps use vectorizable covariance and triangular-solve kernels.

    After fitting, ``c_step_objective_value_`` is the optimized raw subset
    log-determinant before consistency correction, ``raw_objective_value_`` is
    the corrected raw covariance log-determinant, and ``objective_value_`` is
    the log-determinant of the final exposed covariance. ``n_iter_`` and
    ``converged_`` describe the selected polished candidate only.
    """

    _QUALITY_PRESETS = {
        "fast": {"n_init": 100, "n_best": 5, "initial_c_steps": 2, "max_iter": 50},
        "balanced": {"n_init": 500, "n_best": 10, "initial_c_steps": 2, "max_iter": 100},
        "high": {"n_init": 2000, "n_best": 20, "initial_c_steps": 3, "max_iter": 150},
    }

    def __init__(
        self,
        support_fraction=None,
        contamination=None,
        n_init=None,
        max_iter=None,
        tol=1e-6,
        reweight=True,
        random_state=0,
        scale_correction="none",
        tail_diagnostics=True,
        missing_values="raise",
        quality="fast",
        n_best=None,
        initial_c_steps=None,
        reweight_alpha=0.975,
        n_jobs=None,
        search="improved",
        exact_c_steps=None,
        full_starts=None,
        ceil_h=None,
        hybrid_full_starts=None,
        reweight_calibration=None,
    ):
        super().__init__(assume_centered=False, scale_correction=scale_correction, tail_diagnostics=tail_diagnostics, missing_values=missing_values)
        if quality not in self._QUALITY_PRESETS:
            raise ValueError("quality must be one of 'fast', 'balanced', or 'high'")
        if contamination is not None and support_fraction is not None:
            raise ValueError("Specify either support_fraction or contamination, not both")
        self.support_fraction = support_fraction
        self.contamination = contamination
        self.quality = quality
        # Preserve constructor parameters exactly. Quality defaults are resolved in
        # fit(), which keeps sklearn cloning and set_params(quality=...) predictable.
        self.n_init = n_init
        self.max_iter = max_iter
        self.n_best = n_best
        self.initial_c_steps = initial_c_steps
        self.tol = tol
        self.reweight = reweight
        self.random_state = random_state
        self.missing_values = missing_values
        self.reweight_alpha = reweight_alpha
        self.n_jobs = n_jobs
        self.search = search
        self.exact_c_steps = exact_c_steps
        self.full_starts = full_starts
        self.ceil_h = ceil_h
        self.hybrid_full_starts = hybrid_full_starts
        self.reweight_calibration = reweight_calibration

    def _resolved_fit_params(self):
        if self.quality not in self._QUALITY_PRESETS:
            raise ValueError("quality must be one of 'fast', 'balanced', or 'high'")
        if self.contamination is not None:
            contamination = float(self.contamination)
            if not (0.0 <= contamination < 0.5):
                raise ValueError("contamination must be in [0, 0.5)")
            if self.support_fraction is not None:
                raise ValueError("Specify either support_fraction or contamination, not both")
        if self.support_fraction is not None:
            support_fraction = float(self.support_fraction)
            if not (0.0 < support_fraction <= 1.0):
                raise ValueError("support_fraction must be in (0, 1]")
        preset = self._QUALITY_PRESETS[self.quality]
        values = {
            "n_init": preset["n_init"] if self.n_init is None else int(self.n_init),
            "max_iter": preset["max_iter"] if self.max_iter is None else int(self.max_iter),
            "n_best": preset["n_best"] if self.n_best is None else int(self.n_best),
            "initial_c_steps": preset["initial_c_steps"] if self.initial_c_steps is None else int(self.initial_c_steps),
        }
        if values["n_init"] < 1 or values["max_iter"] < 1 or values["n_best"] < 1:
            raise ValueError("n_init, max_iter, and n_best must be positive")
        if values["initial_c_steps"] < 1:
            raise ValueError("initial_c_steps must be positive")
        if not (0.5 < float(self.reweight_alpha) < 1.0):
            raise ValueError("reweight_alpha must be between 0.5 and 1")
        return values

    def fit(self, X, y=None):
        if self.search not in {"legacy", "improved", "full_h_only"}:
            raise ValueError("search must be legacy, improved or full_h_only")
        improved = self.search != "legacy"
        hybrid = self.search == "improved" and self.full_starts is None
        exact = improved if self.exact_c_steps is None else bool(self.exact_c_steps)
        full = self.search == "full_h_only" if self.full_starts is None else bool(self.full_starts)
        ceil = improved if self.ceil_h is None else bool(self.ceil_h)
        params = self._resolved_fit_params()
        # Check before calibration and before check_array rejects zero/one rows.
        shape = np.shape(X)
        if len(shape) == 2 and shape[0] <= shape[1]:
            raise ValueError(f"insufficient rows for FastMCD: need more rows than features (n={shape[0]}, p={shape[1]})")
        X = check_array(X, allow_nan=self.missing_values == "median")
        trimmed = hybrid and X.shape[1] >= 50 and self.quality == "fast"
        if improved and not trimmed:
            if self.n_init is None:
                params["n_init"] = max(250, params["n_init"])
            if self.n_best is None:
                params["n_best"] = max(50, params["n_best"])
        extra_full_starts = 0
        if hybrid:
            floor = self._QUALITY_PRESETS[self.quality]["n_init"]
            params["n_init"] = max(floor, 100 if trimmed else 500, params["n_init"])
            extra_full_starts = (60 if trimmed else max(250, floor)) if self.hybrid_full_starts is None else int(self.hybrid_full_starts)
            if extra_full_starts < 1:
                raise ValueError("hybrid_full_starts must be positive in hybrid mode")
            if trimmed:
                if self.n_best is None: params["n_best"] = 10
                if self.initial_c_steps is None: params["initial_c_steps"] = 1
        elif self.hybrid_full_starts is not None:
            raise ValueError("hybrid_full_starts applies only to hybrid mode")
        self.effective_elemental_starts_ = 0 if full else params["n_init"]
        self.effective_full_starts_ = params["n_init"] if full else extra_full_starts
        self.effective_n_init_ = params["n_init"]
        self.effective_max_iter_ = params["max_iter"]
        self.effective_n_best_ = params["n_best"]
        self.effective_initial_c_steps_ = params["initial_c_steps"]
        if self.missing_values == "median":
            X, self.impute_values_ = median_impute(X)
        elif self.missing_values != "raise":
            raise ValueError("missing_values must be 'raise' or 'median'")
        self.n_samples_in_, self.n_features_in_ = X.shape
        if self.contamination is not None:
            sf = 1.0 - float(self.contamination)
        else:
            sf = -1.0 if self.support_fraction is None else float(self.support_fraction)
        if sf <= 0.0:
            h = (self.n_samples_in_ + self.n_features_in_ + 1 + int(ceil)) // 2
        else:
            h = int(np.floor(sf * self.n_samples_in_))
        h = max(self.n_features_in_ + 1, min(h, self.n_samples_in_))
        (
            raw_consistency_factor,
            reweight_cutoff,
            reweight_consistency_factor,
        ) = _fast_mcd_calibration(
            self.n_samples_in_,
            self.n_features_in_,
            h,
            float(self.reweight_alpha),
        )
        self.reweight_calibration_ = self.reweight_calibration
        if self.reweight_calibration_ not in (None, "asymptotic", "pison"):
            raise ValueError("reweight_calibration must be asymptotic or pison")
        eligible = (h >= (len(X)+X.shape[1]+1)//2 and h < len(X)
                    and len(X) >= 2*X.shape[1] and np.isclose(self.reweight_alpha,.975))
        if self.reweight_calibration_ is None:
            self.reweight_calibration_ = "pison" if hybrid and eligible else "asymptotic"
        self.finite_sample_factors_ = (1., 1.)
        if self.reweight_calibration_ == "pison":
            if not eligible:
                raise ValueError("Pison correction requires default reweight alpha, minimum h <= h < n and n >= 2p")
            try:
                self.finite_sample_factors_ = pison_factors(len(X), X.shape[1], h)
            except ValueError:
                if self.reweight_calibration is not None: raise
                warnings.warn("Pison analytical fit invalid; using asymptotic correction", RuntimeWarning)
                self.reweight_calibration_ = "asymptotic"
            if self.reweight_calibration_ == "pison":
                raw_consistency_factor *= self.finite_sample_factors_[0]*(h-1)/h
                reweight_consistency_factor *= self.finite_sample_factors_[1]
        cpp = require_native("FastMCD.fit")
        with thread_limit(self.n_jobs):
            result = cpp.fit_fast_mcd(
                X,
                support_fraction=sf,
                n_init=self.effective_n_init_,
                max_iter=self.effective_max_iter_,
                tol=float(self.tol),
                reweight=bool(self.reweight),
                random_state=int(self.random_state),
                n_best=self.effective_n_best_,
                initial_c_steps=self.effective_initial_c_steps_,
                raw_consistency_factor=raw_consistency_factor,
                reweight_cutoff=reweight_cutoff,
                reweight_consistency_factor=reweight_consistency_factor,
                exact=exact, full_starts=full, ceil_h=ceil, extra_full_starts=extra_full_starts,
            )
        if self.reweight_calibration_ == "pison" and result["reweighted"]:
            # Native scatter uses m-1. Pison's formula is on the ML convention.
            m = int(np.sum(result["support"]))
            k = (m-1)/m
            for key in ("covariance", "shape"):
                result[key] = result[key]*k
            for key in ("precision", "distances"):
                result[key] = result[key]/k
            result["consistency_factor"] *= k
            result["objective_value"] += X.shape[1]*np.log(k)
        self._load_result(result)
        return self

    def _load_result(self, result):
        self.location_ = result["location"]
        self.shape_ = result["shape"]
        self.covariance_ = result["covariance"]
        self.precision_ = result["precision"]
        self.distances_ = result["distances"]
        self.support_ = result["support"]
        self.raw_location_ = result["raw_location"]
        self.raw_covariance_ = result["raw_covariance"]
        self.raw_distances_ = result["raw_distances"]
        self.raw_support_ = result["raw_support"]
        self.raw_scale_ = float(result.get("raw_scale", 1.0))
        self.raw_consistency_factor_ = float(
            result.get("raw_consistency_factor", self.raw_scale_)
        )
        self.consistency_factor_ = float(
            result.get("consistency_factor", self.raw_consistency_factor_)
        )
        threshold = result.get("reweight_threshold")
        self.reweight_threshold_ = None if threshold is None else float(threshold)
        self.reweighted_ = bool(result.get("reweighted", False))
        self.h_ = int(result["h"])
        self.effective_support_fraction_ = self.h_ / float(getattr(self, "n_samples_in_", len(self.support_)))
        self.det_ = float(np.linalg.det(self.covariance_))
        self.raw_det_ = float(np.linalg.det(self.raw_covariance_))
        self.c_step_objective_value_ = float(
            result.get("c_step_objective_value", result["objective_value"])
        )
        self.raw_objective_value_ = float(
            result.get("raw_objective_value", np.linalg.slogdet(self.raw_covariance_)[1])
        )
        self.objective_value_ = float(result["objective_value"])
        self.n_iter_ = int(result["n_iter"])
        self.converged_ = bool(result["converged"])
        self.scale_ = robust_radial_scale(self.distances_, self.n_features_in_, self.scale_correction)
        if self.scale_correction not in {"none", "identity"}:
            self.covariance_ = self.scale_ * self.shape_
            self.precision_ = np.linalg.pinv(self.covariance_)
            self.distances_ = mahalanobis_squared_from_fitted(self)
        sign, logdet = np.linalg.slogdet(self.covariance_)
        self.objective_value_ = float(logdet) if sign > 0 else float("inf")
        if self.tail_diagnostics:
            self.radial_kurtosis_ = radial_kurtosis(self.distances_, self.n_features_in_)
            self.tail_index_ = self.radial_kurtosis_


MinCovDet = FastMCD


def _spatial_median(X, max_iter=500, tol=1e-8):
    """Modified Weiszfeld iteration, including exact coincident observations.

    This is Euclidean, not affine-equivariant location. Return convergence
    telemetry separately from the native Tyler fixed-point iteration.
    """
    center = np.median(X, axis=0)
    scale = max(float(np.median(np.linalg.norm(X - center, axis=1))),
                np.finfo(float).tiny)
    for iteration in range(1, max_iter + 1):
        delta = X - center
        distance = np.linalg.norm(delta, axis=1)
        nz = distance > 0
        if not np.any(nz):
            return center, True, iteration
        count = int((~nz).sum())
        residual = np.sum(delta[nz] / distance[nz, None], axis=0)
        norm = np.linalg.norm(residual)
        if count and norm <= count:
            return center, True, iteration
        # Scale the reciprocal weights to avoid unnecessary overflow.
        weight = distance[nz].min() / distance[nz]
        target = (weight @ X[nz]) / weight.sum()
        fraction = count / norm if count else 0.0
        updated = (1.0 - fraction) * target + fraction * center
        if np.linalg.norm(updated - center) <= tol * scale:
            return updated, True, iteration
        center = updated
    return center, False, max_iter


class TylerShape(BaseRobustCovariance):
    """Tyler fixed-point shape estimator.

    The returned scatter is trace-normalized by default, i.e. trace(``shape_``) = p.
    `center_method='spatial_median'` is the default Euclidean robust location;
    it is not fully affine-equivariant. Use `center_method='mean'` for the
    historical location. `assume_centered=True` takes precedence.
    Use scale_correction='radial_median', 'mean', 'trimmed', or 'winsorized' to
    convert the shape estimate into a covariance-like matrix.
    """

    def __init__(
        self,
        max_iter=500,
        tol=1e-7,
        assume_centered=False,
        scale_correction="none",
        tail_diagnostics=True,
        missing_values="raise",
        n_jobs=None,
        center_method="spatial_median",
    ):
        super().__init__(assume_centered=assume_centered, scale_correction=scale_correction, tail_diagnostics=tail_diagnostics, missing_values=missing_values)
        self.max_iter = max_iter
        self.tol = tol
        self.regularization = 0.0
        self.missing_values = missing_values
        self.n_jobs = n_jobs
        self.center_method = center_method

    def fit(self, X, y=None):
        X = check_array(X, allow_nan=self.missing_values == "median")
        if self.missing_values == "median":
            X, self.impute_values_ = median_impute(X)
        elif self.missing_values != "raise":
            raise ValueError("missing_values must be 'raise' or 'median'")
        self.n_features_in_ = X.shape[1]
        if self.center_method not in ("mean", "spatial_median"):
            raise ValueError("center_method must be 'mean' or 'spatial_median'")
        native_X, native_centered = X, self.assume_centered
        center = None
        self.center_converged_, self.center_n_iter_ = None, 0
        if not self.assume_centered and self.center_method == "spatial_median":
            center, self.center_converged_, self.center_n_iter_ = _spatial_median(X)
            if not self.center_converged_:
                raise RuntimeError("spatial median did not converge")
            native_X, native_centered = X - center, True
        if self.regularization <= 0.0:
            centered = native_X if native_centered else X - np.mean(X, axis=0)
            if np.linalg.matrix_rank(centered) < self.n_features_in_:
                raise ValueError(
                    "Unregularized Tyler requires full column rank after centering; "
                    "use RegularizedTyler for singular or collinear data"
                )
        cpp = require_native(f"{type(self).__name__}.fit")
        with thread_limit(self.n_jobs):
            result = cpp.fit_tyler(
                native_X,
                max_iter=int(self.max_iter),
                tol=float(self.tol),
                regularization=float(self.regularization),
                assume_centered=bool(native_centered),
            )
        if center is not None:
            result["location"] = center
        self._load_result(X, result)
        return self

    def _load_result(self, X, result):
        self.location_ = result["location"]
        self.shape_ = 0.5 * (result["shape"] + result["shape"].T)
        shape_values = np.linalg.eigvalsh(self.shape_)
        if not np.all(np.isfinite(shape_values)) or shape_values[-1] <= 0.0:
            raise np.linalg.LinAlgError("Tyler shape estimate is not finite and positive")
        if self.regularization <= 0.0:
            relative_floor = np.sqrt(np.finfo(float).eps) * shape_values[-1]
            if shape_values[0] <= relative_floor:
                raise ValueError(
                    "Unregularized Tyler produced a numerically singular shape; "
                    "use RegularizedTyler for concentrated or nearly collinear data"
                )
        self.scale_ = robust_radial_scale(result["distances"], self.n_features_in_, self.scale_correction)
        self.covariance_ = self.scale_ * self.shape_
        self.precision_ = np.linalg.pinv(self.covariance_)
        self.distances_ = mahalanobis_squared(X, self.location_, self.precision_)
        self.n_iter_ = int(result["n_iter"])
        self.converged_ = bool(result["converged"])
        if not self.converged_:
            warnings.warn("TylerShape did not converge", ConvergenceWarning)
        if self.tail_diagnostics:
            self.radial_kurtosis_ = radial_kurtosis(self.distances_, self.n_features_in_)
            self.tail_index_ = self.radial_kurtosis_


class RegularizedTyler(TylerShape):
    """Regularized Tyler shape estimator.

    regularization=alpha shrinks the Tyler update toward identity.
    This works in more difficult or high-dimensional regimes than unregularized Tyler.
    """

    def __init__(
        self,
        alpha=0.1,
        max_iter=500,
        tol=1e-7,
        assume_centered=False,
        scale_correction="none",
        tail_diagnostics=True,
        missing_values="raise",
        n_jobs=None,
        center_method="spatial_median",
    ):
        super().__init__(max_iter=max_iter, tol=tol, assume_centered=assume_centered,
                         scale_correction=scale_correction, tail_diagnostics=tail_diagnostics,
                         missing_values=missing_values, n_jobs=n_jobs, center_method=center_method)
        if not (0 <= alpha < 1):
            raise ValueError("alpha must be in [0, 1)")
        self.alpha = alpha
        self.regularization = float(alpha)


def mahalanobis_squared_from_fitted(est):
    centered = np.asarray(est.distances_)  # placeholder to keep helper private/simple
    # Recompute only when caller has original fitting distances unavailable. For this MVP,
    # the C++ result already contained distances before optional scale correction; scaling
    # by scale divides squared distances.
    if getattr(est, "scale_", 1.0) > 0:
        return centered / est.scale_
    return centered

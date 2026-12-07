"""Linear readout models and evaluation helpers."""

from __future__ import annotations

import numpy as np


def _feature_matrix(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must contain at least one sample and one feature")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values")
    return X


def _targets(y, n_samples):
    y = np.asarray(y, dtype=float)
    if y.ndim not in (1, 2) or y.shape[0] != n_samples:
        raise ValueError("y must have one row per sample and be 1D or 2D")
    if not np.isfinite(y).all():
        raise ValueError("y must contain only finite values")
    return y


def _ridge_parameters(X, alpha):
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative number")
    # Work with standardized columns and a covariance matrix. This makes the
    # penalty independent of observable units and increases it with D / K.
    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    strength = max(float(alpha), 1e-3) * (X.shape[1] / X.shape[0])
    return center, scale, strength


def _fit_ridge(X, y, alpha):
    center, scale, strength = _ridge_parameters(X, alpha)
    Xs = (X - center) / scale
    y_center = np.mean(y, axis=0)
    yc = y - y_center
    gram = (Xs.T @ Xs) / X.shape[0] + strength * np.eye(X.shape[1])
    # Solving in the smaller sample space is markedly faster for K << D.
    if X.shape[1] > X.shape[0]:
        dual = (Xs @ Xs.T) / X.shape[0] + strength * np.eye(X.shape[0])
        scaled_w = (Xs.T @ np.linalg.solve(dual, yc)) / X.shape[0]
    else:
        scaled_w = np.linalg.solve(gram, (Xs.T @ yc) / X.shape[0])
    w = scaled_w / scale.reshape((-1,) + (1,) * (scaled_w.ndim - 1))
    bias = y_center - center @ w
    return w, bias


def ridge_fit(X, y, alpha=1e-6):
    """Fit adaptive ridge regression, returning feature weights."""
    X = _feature_matrix(X)
    y = _targets(y, X.shape[0])
    return _fit_ridge(X, y, alpha)[0]


def ridge_predict(X, w):
    """Apply readout weights to a 2D feature matrix."""
    X = _feature_matrix(X)
    w = np.asarray(w, dtype=float)
    if w.ndim not in (1, 2) or w.shape[0] != X.shape[1]:
        raise ValueError("w must have one row per feature")
    if not np.isfinite(w).all():
        raise ValueError("w must contain only finite values")
    return X @ w


def rmse(y, yh):
    y, yh = np.asarray(y, dtype=float), np.asarray(yh, dtype=float)
    if y.shape != yh.shape or y.size == 0:
        raise ValueError("y and yh must have the same non-empty shape")
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def mae(y, yh):
    y, yh = np.asarray(y, dtype=float), np.asarray(yh, dtype=float)
    if y.shape != yh.shape or y.size == 0:
        raise ValueError("y and yh must have the same non-empty shape")
    return float(np.mean(np.abs(y - yh)))


def r2(y, yh):
    y, yh = np.asarray(y, dtype=float), np.asarray(yh, dtype=float)
    if y.shape != yh.shape or y.size == 0:
        raise ValueError("y and yh must have the same non-empty shape")
    ss_res = np.sum((y - yh) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def recovery_time(err_series, baseline_err, tol=0.1):
    """Return the first index at or below the tolerated baseline error."""
    errors = np.asarray(err_series, dtype=float)
    if errors.ndim != 1 or not np.isfinite(errors).all():
        raise ValueError("err_series must be a finite one-dimensional sequence")
    if not np.isfinite(baseline_err) or baseline_err < 0:
        raise ValueError("baseline_err must be finite and non-negative")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and non-negative")
    indices = np.flatnonzero(errors <= baseline_err * (1 + tol))
    return int(indices[0]) if indices.size else len(errors)


class RidgeReadout:
    """Adaptive few-shot ridge readout with an unregularized intercept."""

    def __init__(self, alpha=1e-6):
        self.alpha = alpha
        self.w = None
        self.bias = None

    def fit(self, X, y):
        X = _feature_matrix(X)
        y = _targets(y, X.shape[0])
        self.w, self.bias = _fit_ridge(X, y, self.alpha)
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w) + self.bias


class HebbianReadout:
    """Normalized one-pass online Hebbian/NLMS linear readout."""

    def __init__(self, eta=0.1, epsilon=1e-8):
        self.eta = eta
        self.epsilon = epsilon
        self.w = None
        self.bias = 0.0

    def fit(self, X, y):
        X = _feature_matrix(X)
        y = _targets(y, X.shape[0])
        if y.ndim != 1:
            raise ValueError("HebbianReadout supports one-dimensional targets")
        if not np.isfinite(self.eta) or self.eta < 0:
            raise ValueError("eta must be finite and non-negative")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.w = np.zeros(X.shape[1], dtype=float)
        self.bias = 0.0
        for x, target in zip(X, y):
            error = target - (x @ self.w + self.bias)
            norm = float(x @ x) + 1.0 + self.epsilon
            self.w += (self.eta * error / norm) * x
            self.bias += self.eta * error / norm
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w) + self.bias


class ZeroShotReadout:
    """Phase-aligned deterministic multi-scale projection readout.

    A small bank of reproducible projections is formed at progressively
    different feature scales. The projection most aligned with the centered
    calibration targets is selected, then normalized to target amplitude.
    """

    def __init__(self, seed=42):
        self.seed = seed
        self.w = None
        self.bias = 0.0

    def fit(self, X, y):
        X = _feature_matrix(X)
        y = _targets(y, X.shape[0])
        if y.ndim != 1:
            raise ValueError("ZeroShotReadout supports one-dimensional targets")
        rng = np.random.default_rng(self.seed)
        center = X.mean(axis=0)
        scale = np.maximum(X.std(axis=0), 1e-8)
        Xs = (X - center) / scale
        yc = y - np.mean(y)
        coordinate = np.linspace(0.0, 2.0 * np.pi, X.shape[1], endpoint=False)
        best_score = -np.inf
        best_projection = None
        for frequency in (0.5, 1.0, PHI if False else 1.618033988749895):
            phase = np.cos(frequency * coordinate) + 1j * np.sin(frequency * coordinate)
            random_weights = rng.standard_normal(X.shape[1]) + 1j * rng.standard_normal(X.shape[1])
            weights = np.real(random_weights * phase)
            projection = Xs @ weights
            projection -= projection.mean()
            denom = np.linalg.norm(projection) * np.linalg.norm(yc) + 1e-12
            alignment = float(projection @ yc / denom)
            if abs(alignment) > best_score:
                best_score = abs(alignment)
                best_projection = projection * (1.0 if alignment >= 0 else -1.0)
                best_weights = weights * (1.0 if alignment >= 0 else -1.0)
        target_scale = np.std(y) / (np.std(best_projection) + 1e-12)
        self.w = (best_weights * target_scale) / scale
        self.bias = float(np.mean(y) - center @ self.w)
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w) + self.bias

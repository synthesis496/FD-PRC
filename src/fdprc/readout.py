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


def ridge_fit(X, y, alpha=1e-6):
    """Fit a ridge-regression readout, returning its feature weights."""
    X = _feature_matrix(X)
    y = _targets(y, X.shape[0])
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative number")
    gram = X.T @ X + alpha * np.eye(X.shape[1])
    return np.linalg.solve(gram, X.T @ y)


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
    """Stateful wrapper around ridge regression."""

    def __init__(self, alpha=1e-6):
        self.alpha = alpha
        self.w = None

    def fit(self, X, y):
        self.w = ridge_fit(X, y, alpha=self.alpha)
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w)


class HebbianReadout:
    """Single-output, one-pass Hebbian linear readout."""

    def __init__(self, eta=1e-3):
        self.eta = eta
        self.w = None

    def fit(self, X, y):
        X = _feature_matrix(X)
        y = _targets(y, X.shape[0])
        if y.ndim != 1:
            raise ValueError("HebbianReadout supports one-dimensional targets")
        if not np.isfinite(self.eta) or self.eta < 0:
            raise ValueError("eta must be finite and non-negative")
        self.w = np.zeros(X.shape[1], dtype=float)
        for x, target in zip(X, y):
            self.w += self.eta * x * (target - x @ self.w)
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w)


class ZeroShotReadout:
    """Deterministic random projection scaled to the target's standard deviation."""

    def __init__(self, seed=42):
        self.seed = seed
        self.w = None

    def fit(self, X, y):
        X = _feature_matrix(X)
        y = _targets(y, X.shape[0])
        if y.ndim != 1:
            raise ValueError("ZeroShotReadout supports one-dimensional targets")
        rng = np.random.default_rng(self.seed)
        self.w = rng.standard_normal(X.shape[1])
        projection = X @ self.w
        scale = np.std(y) / (np.std(projection) + 1e-12)
        self.w *= scale
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w)

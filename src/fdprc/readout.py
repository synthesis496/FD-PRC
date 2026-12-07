"""Linear readout models and evaluation helpers."""

from __future__ import annotations

import numpy as np


_EPS = 1e-8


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


def _fit_ridge(X, y, alpha):
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite non-negative number")
    center = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > _EPS, scale, 1.0)
    Xs = (X - center) / scale
    y_center = np.mean(y, axis=0)
    yc = y - y_center

    # alpha is the conventional penalty in the unnormalised least-squares
    # objective; dividing by N gives the equivalent covariance-space penalty.
    strength = max(float(alpha), _EPS) / X.shape[0]
    if X.shape[1] > X.shape[0]:
        gram = (Xs @ Xs.T) + float(alpha) * np.eye(X.shape[0])
        scaled_w = Xs.T @ np.linalg.solve(gram, yc)
    else:
        gram = Xs.T @ Xs + float(alpha) * np.eye(X.shape[1])
        scaled_w = np.linalg.solve(gram, Xs.T @ yc)
    w = scaled_w / scale.reshape((-1,) + (1,) * (scaled_w.ndim - 1))
    bias = y_center - center @ w
    return w, bias


def ridge_fit(X, y, alpha=1e-6):
    """Fit standardized ridge regression, returning feature weights."""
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
    """Standardized few-shot ridge readout with an unregularized intercept."""

    def __init__(self, alpha=10.0):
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
    """Single-forward-pass normalized LMS (Hebbian) linear readout."""

    def __init__(self, eta=0.5, epsilon=1e-8):
        self.eta = eta
        self.epsilon = epsilon
        self.w = None
        self.bias = 0.0

    def fit(self, X, y):
        X = _feature_matrix(X)
        y = _targets(y, X.shape[0])
        if y.ndim != 1:
            raise ValueError("HebbianReadout supports one-dimensional targets")
        if not np.isfinite(self.eta) or not 0 <= self.eta < 2:
            raise ValueError("eta must be finite and in [0, 2)")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")

        # Treat the intercept as an additional feature so its update uses the
        # same NLMS normalization as the weights.
        self.w = np.zeros(X.shape[1], dtype=float)
        self.bias = 0.0
        for x, target in zip(X, y):
            augmented = np.append(x, 1.0)
            weights = np.append(self.w, self.bias)
            error = target - float(augmented @ weights)
            norm = float(augmented @ augmented) + self.epsilon
            weights += (self.eta / norm) * error * augmented
            self.w, self.bias = weights[:-1], float(weights[-1])
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w) + self.bias


class ZeroShotReadout:
    """Deterministic zero-regression readout, calibrated only by stream moments.

    ``collect`` appends ten standardized input-delay columns, with the current
    input first. For those feature matrices this readout projects the current
    input directly and matches its calibration mean and variance to the target
    stream. Other feature matrices use a fixed seeded projection. No weights
    are fit by minimizing target prediction error.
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

        # collect() keeps the current raw-input delay in the first of its final
        # ten columns. This causal identity projection is useful for next-step
        # series prediction without selecting a projection from target labels.
        if X.shape[1] >= 10:
            projection_weights = np.zeros(X.shape[1], dtype=float)
            projection_weights[-10] = 1.0
        else:
            rng = np.random.default_rng(self.seed)
            projection_weights = rng.standard_normal(X.shape[1])

        center = X.mean(axis=0)
        projected = (X - center) @ projection_weights
        projected_std = float(np.std(projected))
        target_std = float(np.std(y))
        gain = target_std / max(projected_std, _EPS)
        self.w = projection_weights * gain
        self.bias = float(np.mean(y) - center @ self.w)
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w) + self.bias

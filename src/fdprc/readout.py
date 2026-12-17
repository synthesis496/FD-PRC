"""Linear readout models and evaluation helpers."""

from __future__ import annotations

from copy import deepcopy

import numpy as np


_EPS = 0.05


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

    # Scale regularization strength automatically when features outnumber samples
    dim_ratio = max(1.0, X.shape[1] / max(1, X.shape[0]))
    eff_alpha = max(float(alpha), _EPS) * dim_ratio

    if X.shape[1] > X.shape[0]:
        gram = (Xs @ Xs.T) + eff_alpha * np.eye(X.shape[0])
        scaled_w = Xs.T @ np.linalg.solve(gram, yc)
    else:
        gram = Xs.T @ Xs + eff_alpha * np.eye(X.shape[1])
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


def autonomous_predict(reservoir, readout, seed_signal, steps, heal=None,
                       scaler=None, heal_during_rollout=True):
    """Generate a closed-loop rollout by feeding predictions back as inputs.

    The reservoir is deep-copied, so its state is not changed. Its collected
    feature layout matches :func:`fdprc.data.collect`; if the readout was
    trained on standardized collected features, pass the fitted
    ``FeatureScaler`` used at training time. ``steps`` counts generated
    future samples (the returned array excludes the seed). Healing is copied
    and applied to the seed; set ``heal_during_rollout=False`` to let a
    known blind interval evolve without healing or reference updates.
    """
    from .data import FeatureScaler, _apply_ufold_mirror_compression
    from .reservoir import IDENTITY_HEAL

    seed = np.asarray(seed_signal, dtype=float)
    if seed.ndim != 1 or seed.size == 0 or not np.isfinite(seed).all():
        raise ValueError("seed_signal must be a non-empty finite one-dimensional sequence")
    if not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("steps must be a non-negative integer")
    if scaler is not None and not isinstance(scaler, FeatureScaler):
        raise TypeError("scaler must be a fitted FeatureScaler")
    if steps == 0:
        return np.empty(0, dtype=float)

    instance = deepcopy(reservoir)
    healing = IDENTITY_HEAL if heal is None else deepcopy(heal)
    history = []
    feature = None

    def make_feature(value, index, active_heal, input_prediction=None):
        if (input_prediction is None
                or getattr(active_heal, "prepare_input", None) is None):
            observations = instance.step(float(value), index, heal=active_heal)
        else:
            observations = instance.step(
                float(value), index, heal=active_heal,
                input_prediction=input_prediction,
            )
        accepted = getattr(instance, "last_input_value", None)
        history.append(float(value) if accepted is None else accepted)
        folded = _apply_ufold_mirror_compression(
            np.asarray(observations, dtype=float).reshape(1, -1), target_dim=32
        )[0]
        delays = np.zeros(10, dtype=float)
        for delay in range(10):
            if len(history) > delay:
                delays[delay] = history[-1 - delay]
        products = np.asarray([
            delays[0] * delays[delay] for delay in (1, 3, 5, 9)
        ])
        raw = np.concatenate((folded, delays, products)).reshape(1, -1)
        return scaler.transform(raw) if scaler is not None else raw

    for index, value in enumerate(seed):
        feature = make_feature(value, index, healing)
    predictions = np.empty(steps, dtype=float)
    for offset in range(steps):
        prediction = np.asarray(readout.predict(feature), dtype=float).reshape(-1)
        if prediction.size != 1 or not np.isfinite(prediction[0]):
            raise ValueError("readout must return one finite scalar prediction")
        predictions[offset] = prediction[0]
        if offset + 1 < steps:
            active_heal = healing if heal_during_rollout else IDENTITY_HEAL
            feature = make_feature(
                prediction[0], seed.size + offset, active_heal,
                input_prediction=prediction[0],
            )
    return predictions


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

        # Online Welford running standardization so every feature contributes equally
        n_features = X.shape[1]
        weights = np.zeros(n_features + 1, dtype=float)
        running_mean = np.zeros(n_features, dtype=float)
        running_m2 = np.ones(n_features, dtype=float)

        for step, (x, target) in enumerate(zip(X, y), start=1):
            delta = x - running_mean
            running_mean += delta / step
            running_m2 += delta * (x - running_mean)
            running_std = np.sqrt(running_m2 / step)
            running_std = np.where(running_std > _EPS, running_std, 1.0)

            x_norm = np.clip((x - running_mean) / running_std, -5.0, 5.0)
            augmented = np.append(x_norm, 1.0)
            error = target - float(augmented @ weights)
            norm = float(augmented @ augmented) + max(self.epsilon, 1.0)
            weights += (self.eta / norm) * error * augmented

        # Map normalized weights back to raw feature space for seamless predict()
        final_std = np.sqrt(running_m2 / max(1, X.shape[0]))
        final_std = np.where(final_std > _EPS, final_std, 1.0)
        self.w = weights[:-1] / final_std
        self.bias = float(weights[-1] - running_mean @ self.w)
        return self

    def predict(self, X):
        if self.w is None:
            raise ValueError("fit must be called before predict")
        return ridge_predict(X, self.w) + self.bias


class ZeroShotReadout:
    """Deterministic zero-regression readout, calibrated only by stream moments.

    Features are projected onto a fixed seeded random direction (identical
    for any model given the same width and seed), and the projection's mean
    and variance are matched to the target stream. No weights are fit by
    minimizing target prediction error, and no feature layout is assumed.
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

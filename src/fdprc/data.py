import warnings

import numpy as np
from .reservoir import FIB_CACHE, IDENTITY_HEAL


_FEATURE_EPS = 1e-8
_INPUT_DELAYS = tuple(range(10))


def sine_signal(T=2000, noise=0.0, seed=0):
    t = np.linspace(0, 20 * np.pi, T)
    y = np.sin(t) + 0.3 * np.sin(2.7 * t)
    rng = np.random.default_rng(seed)
    return y + noise * rng.standard_normal(T)


def mackey_glass(T=2000, tau=17, beta=0.2, gamma=0.1, n=10,
                 noise=0.0, seed=0):
    """Generate Mackey-Glass series using a fourth-order buffer integration."""
    if T < 1:
        raise ValueError("T must be positive")
    if tau < 1:
        raise ValueError("tau must be positive")
    rng = np.random.default_rng(seed)
    history_len = int(tau) + 1
    history = np.full(history_len, 1.2, dtype=float)
    x = 1.2
    series = np.empty(T, dtype=float)
    dt = 1.0
    for i in range(T):
        delayed = history[-history_len]
        dx = beta * delayed / (1.0 + delayed ** n) - gamma * x
        x = max(float(x + dt * dx), 1e-8)
        history = np.roll(history, -1)
        history[-1] = x
        series[i] = x
    series += noise * rng.standard_normal(T)
    return series


def narma10(T=2000, noise=0.0, seed=0):
    """Generate the standard NARMA-10 sequence for random 0-0.5 inputs."""
    if T < 10:
        raise ValueError("T must be at least 10")
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 0.5, T)
    y = np.zeros(T, dtype=float)
    for t in range(T):
        u_history = u[t]
        y_history = y[t-10:t].sum() if t >= 10 else y[:t].sum()
        if t >= 10:
            y[t] = (0.3 * y[t-1] + 0.05 * y[t-1] * y_history
                     + 1.5 * u[t-1] * u[t-10] + 0.1)
        elif t >= 1:
            y[t] = 0.3 * y[t-1] + 1.5 * u[t-1] * u_history + 0.1
        else:
            y[t] = 0.1
    y += noise * rng.standard_normal(T)
    return y


class FeatureScaler:
    """Column standardizer with tanh bounding; statistics come from ``fit`` only."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=float)
        self.std = None if std is None else np.asarray(std, dtype=float)

    def fit(self, features):
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[0] == 0:
            raise ValueError("features must be a non-empty two-dimensional array")
        self.mean = np.mean(features, axis=0)
        scale = np.std(features, axis=0)
        self.std = np.where(scale > _FEATURE_EPS, scale, 1.0)
        return self

    def transform(self, features):
        if self.mean is None or self.std is None:
            raise ValueError("fit must be called before transform")
        standardized = (np.asarray(features, dtype=float) - self.mean) / self.std
        return np.tanh(np.clip(standardized, -5.0, 5.0))

    def fit_transform(self, features):
        return self.fit(features).transform(features)


def _apply_ufold_mirror_compression(states, target_dim=32):
    """Apply U_Fold (|k><k| x |N-k><N-k|) and Mirror cancellation to compress features.

    Folds symmetric halves of the raw observable vector to cancel symmetric
    noise while extracting nonlinear bilinear cross-couplings between mirror pairs.
    """
    _, raw_dim = states.shape
    half = raw_dim // 2
    first_half = states[:, :half]
    mirror_half = states[:, raw_dim - 1:raw_dim - 1 - half:-1]

    # Antisymmetric mirror cancellation (cancels common-mode noise)
    antisym = 0.5 * (first_half - mirror_half)
    # Bilinear U_Fold pair coupling (captures quadratic nonlinearities)
    bilinear = first_half * mirror_half

    folded = np.column_stack((antisym, bilinear))
    if folded.shape[1] >= target_dim:
        # Pool evenly into compact target_dim observables
        sizes = np.full(target_dim, folded.shape[1] // target_dim, dtype=int)
        sizes[:folded.shape[1] % target_dim] += 1
        starts = np.r_[0, np.cumsum(sizes[:-1])]
        return np.add.reduceat(folded, starts, axis=1) / sizes
    return folded


def _input_features(accepted_inputs, last_index=None):
    """Causal input delays and bilinear products used by collected features.

    With ``last_index`` only the final row is returned from a trailing window.
    """
    if last_index is not None:
        window = np.zeros(len(_INPUT_DELAYS))
        recent = np.asarray(accepted_inputs, dtype=float)[::-1]
        window[:len(recent)] = recent
        cross = [window[a] * window[b] for a, b in ((0, 1), (0, 3), (0, 5), (0, 9))]
        return np.concatenate((window, cross))[None, :]
    input_features = np.zeros((len(accepted_inputs), len(_INPUT_DELAYS)), dtype=float)
    for column, delay in enumerate(_INPUT_DELAYS):
        if delay == 0:
            input_features[:, column] = accepted_inputs
        elif delay < len(accepted_inputs):
            input_features[delay:, column] = accepted_inputs[:-delay]
    fib_pairs = ((0, 1), (0, 3), (0, 5), (0, 9))
    cross_features = np.column_stack([
        input_features[:, a] * input_features[:, b] for a, b in fib_pairs
    ])
    return np.column_stack((input_features, cross_features))


def _symmetric_fibonacci_window(inputs, radius):
    """Average available samples at the center and paired Fibonacci offsets."""
    total = inputs.copy()
    counts = np.ones(len(inputs))
    for offset in np.unique(FIB_CACHE):
        if offset > radius or offset >= len(inputs):
            break
        offset = int(offset)
        total[offset:] += inputs[:-offset]
        total[:-offset] += inputs[offset:]
        counts[offset:] += 1
        counts[:-offset] += 1
    return total / counts


def collect(fd, u_series, heal=IDENTITY_HEAL, train_len=None, scaler=None,
            standardize=True, input_predictions=None, forecaster=None,
            flatline_damping=None, buffered=False, symmetric_fib_window=False,
            window_radius=13):
    """Collect compact U_Fold + Mirror-cancelled observables and bilinear delays.

    Produces a tight 46-dimensional feature representation:
    - 32 pooled reservoir observables
    - 10 causal input delays
    - 4 multi-scale Fibonacci bilinear cross-terms u(t-F_a)*u(t-F_b)

    Without symmetric windowing, raw features at step t depend only on inputs
    up to t. Standardization statistics are chosen as follows, so test data
    can be kept out of them:

    - ``scaler``: a fitted ``FeatureScaler`` is applied as-is.
    - ``train_len``: statistics are fit on the first ``train_len`` rows only
      and applied to every row (leakage-free).
    - neither: statistics use the whole sequence (legacy, not leakage-free).

    With adaptive healing, detected input anomalies are blended toward a
    prediction in both the reservoir conditioner and explicit delay terms.
    No input anomalies are detected during the healing warmup.
    Optional ``input_predictions`` supplies the causal one-step-ahead forecast
    for each sample; without it, the healer extrapolates recent accepted inputs.
    ``forecaster=(scaler, readout)`` instead closes the loop online: the
    one-step-ahead ridge readout applied to the previous feature row predicts
    the current input (the first sample uses local extrapolation). It cannot be
    combined with ``input_predictions``. During a detected flatline,
    ``flatline_damping=d`` blends the forecast as ``d * new + (1 - d) * the
    forecast made at the start of the run``.

    ``symmetric_fib_window=True`` requires ``buffered=True`` and averages
    each input with available samples at positive and negative Fibonacci
    offsets up to ``window_radius``. It uses future samples and is offline
    only; split sequences before filtering to avoid crossing data boundaries.
    """
    if scaler is not None and train_len is not None:
        raise ValueError("pass either scaler or train_len, not both")
    if not standardize and (scaler is not None or train_len is not None):
        raise ValueError("scaler and train_len require standardize=True")
    inputs = np.asarray(u_series, dtype=float)
    if inputs.ndim != 1 or not np.isfinite(inputs).all():
        raise ValueError("u_series must be a finite one-dimensional sequence")
    if not isinstance(buffered, (bool, np.bool_)):
        raise ValueError("buffered must be a boolean")
    if not isinstance(symmetric_fib_window, (bool, np.bool_)):
        raise ValueError("symmetric_fib_window must be a boolean")
    if symmetric_fib_window:
        if not buffered:
            raise ValueError("symmetric_fib_window requires buffered=True")
        if (isinstance(window_radius, (bool, np.bool_))
                or not isinstance(window_radius, (int, np.integer)) or window_radius < 1):
            raise ValueError("window_radius must be a positive integer")
        if input_predictions is not None or forecaster is not None:
            raise ValueError("symmetric_fib_window does not support input forecasts")
        inputs = _symmetric_fibonacci_window(inputs, window_radius)
    if inputs.size == 0:
        return np.empty((0, 0), dtype=float)
    if standardize and train_len is None and scaler is None:
        warnings.warn(
            "whole-stream standardization leaks held-out statistics; use "
            "train_len=<n> or standardize=False with a training-fitted FeatureScaler",
            UserWarning,
            stacklevel=2,
        )
    if flatline_damping is not None and (
            forecaster is None or not 0.0 <= flatline_damping <= 1.0):
        raise ValueError("flatline_damping requires a forecaster and must be in [0, 1]")
    if forecaster is not None and input_predictions is not None:
        raise ValueError("pass either input_predictions or forecaster, not both")
    if input_predictions is not None:
        input_predictions = np.asarray(input_predictions, dtype=float)
        if (input_predictions.shape != inputs.shape
                or not np.isfinite(input_predictions).all()):
            raise ValueError("input_predictions must match u_series and be finite")

    states = []
    accepted_inputs = np.empty_like(inputs)
    forecast = None
    run_forecast = 0.0
    for i, u in enumerate(inputs):
        if forecaster is not None and flatline_damping is not None and forecast is not None:
            if (getattr(heal, "_flatline_anchor", None) is None
                    or abs(u - heal._flatline_anchor) > heal.flatline_tolerance):
                run_forecast = forecast
            elif (heal.flatline_window and heal._flatline_count + 1 >= heal.flatline_window
                  and heal._input_observations >= heal.warmup):
                forecast = flatline_damping * forecast + (1.0 - flatline_damping) * run_forecast
        if forecaster is not None:
            state = fd.step(float(u), i, heal=heal, input_prediction=forecast)
        elif input_predictions is None:
            state = fd.step(float(u), i, heal=heal)
        else:
            state = fd.step(float(u), i, heal=heal,
                            input_prediction=float(input_predictions[i]))
        states.append(state)
        accepted = getattr(fd, "last_input_value", None)
        accepted_inputs[i] = u if accepted is None else accepted
        if forecaster is not None:
            row = np.column_stack((
                _apply_ufold_mirror_compression(np.asarray(state, dtype=float)[None, :], 32),
                _input_features(accepted_inputs[max(0, i - 9):i + 1], i)))
            forecast = float(forecaster[1].predict(forecaster[0].transform(row))[0])
            if not np.isfinite(forecast):
                raise ValueError("forecaster produced a non-finite prediction")
    states = np.asarray(states, dtype=float)
    folded_states = _apply_ufold_mirror_compression(states, target_dim=32)

    raw = np.column_stack((folded_states, _input_features(accepted_inputs)))
    if not standardize:
        return raw
    if scaler is not None:
        return scaler.transform(raw)
    if train_len is None:
        return FeatureScaler().fit_transform(raw)
    if not 0 < train_len <= len(raw):
        raise ValueError("train_len must be in [1, len(u_series)]")
    return FeatureScaler().fit(raw[:train_len]).transform(raw)

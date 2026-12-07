import numpy as np
from .reservoir import IDENTITY_HEAL


_FEATURE_EPS = 1e-8
_FIBONACCI_DELAYS = (0, 1, 2, 3, 5)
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


def _standardize_bound(features):
    """Standardize each observable safely, then bound outlier influence."""
    center = np.mean(features, axis=0)
    scale = np.std(features, axis=0)
    scale = np.where(scale > _FEATURE_EPS, scale, 1.0)
    standardized = (features - center) / scale
    return np.tanh(np.clip(standardized, -5.0, 5.0))


def collect(fd, u_series, heal=IDENTITY_HEAL):
    """Collect bounded standardized reservoir and Fibonacci-delay features.

    The physical observables are embedded at delays 0, 1, 2, 3, and 5. Ten
    causal input delays are appended as a compact autoregressive bypass for
    next-step tasks. Missing history is zero-padded. Feature statistics are
    computed per column over the collected series with a safe constant-column
    fallback; the final tanh bounds every feature in [-1, 1].
    """
    inputs = np.asarray(u_series, dtype=float)
    if inputs.ndim != 1 or not np.isfinite(inputs).all():
        raise ValueError("u_series must be a finite one-dimensional sequence")
    if inputs.size == 0:
        return np.empty((0, 0), dtype=float)

    states = np.asarray([fd.step(float(u), i, heal=heal)
                         for i, u in enumerate(inputs)], dtype=float)
    time_features = []
    for delay in _FIBONACCI_DELAYS:
        delayed = np.zeros_like(states)
        if delay == 0:
            delayed[:] = states
        elif delay < len(states):
            delayed[delay:] = states[:-delay]
        time_features.append(delayed)

    input_features = np.zeros((len(inputs), len(_INPUT_DELAYS)), dtype=float)
    for column, delay in enumerate(_INPUT_DELAYS):
        if delay == 0:
            input_features[:, column] = inputs
        elif delay < len(inputs):
            input_features[delay:, column] = inputs[:-delay]

    return _standardize_bound(np.column_stack((*time_features, input_features)))

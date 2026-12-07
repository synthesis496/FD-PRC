import numpy as np
from .reservoir import IDENTITY_HEAL


def sine_signal(T=2000, noise=0.0, seed=0):
    t = np.linspace(0, 20 * np.pi, T)
    y = np.sin(t) + 0.3 * np.sin(2.7 * t)
    rng = np.random.default_normal(size=T) if False else np.random.default_rng(seed)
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


def collect(fd, u_series, heal=IDENTITY_HEAL):
    return np.array([fd.step(u, i, heal=heal) for i, u in enumerate(u_series)])

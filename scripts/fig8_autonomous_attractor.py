"""Compare closed-loop Lorenz-x forecasts and memory capacity."""

from pathlib import Path
import sys
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdprc.data import FeatureScaler, collect
from fdprc.dynamics import compute_lyapunov_exponent, compute_memory_capacity
from fdprc.readout import RidgeReadout, autonomous_predict
from fdprc.reservoir import FDReservoir


class StandardESN:
    """Matched-state-dimension tanh ESN with a collect-compatible interface."""

    def __init__(self, dim=64, seed=7, rho=0.9):
        rng = np.random.default_rng(seed)
        matrix = rng.standard_normal((dim, dim))
        radius = np.max(np.abs(np.linalg.eigvals(matrix)))
        self.weights = matrix * (rho / max(radius, 1e-12))
        self.input_weights = rng.standard_normal(dim) * 0.3
        self.state = np.zeros(dim)

    def step(self, value, t_idx=None, dt=0.1, heal=None):
        del t_idx, dt, heal
        self.state = np.tanh(self.weights @ self.state + self.input_weights * value)
        return np.concatenate((self.state, np.abs(self.state), self.state ** 2))


def lorenz63(n=2600, dt=0.01, initial=(0.1, 0.0, 0.0)):
    """Integrate Lorenz-63 with RK4 and return an ``(n, 3)`` trajectory."""
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def derivative(state):
        x, y, z = state
        return np.asarray((sigma * (y - x), x * (rho - z) - y,
                           x * y - beta * z))

    trajectory = np.empty((n, 3), dtype=float)
    state = np.asarray(initial, dtype=float)
    for index in range(n):
        trajectory[index] = state
        k1 = derivative(state)
        k2 = derivative(state + dt * k1 / 2)
        k3 = derivative(state + dt * k2 / 2)
        k4 = derivative(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return trajectory


def fit_and_rollout(reservoir, values, seed_length, steps):
    raw = collect(deepcopy(reservoir), values, standardize=False)
    scaler = FeatureScaler().fit(raw[:seed_length - 1])
    features = scaler.transform(raw)
    readout = RidgeReadout(alpha=1e-3).fit(
        features[:seed_length - 1], values[1:seed_length]
    )
    prediction = autonomous_predict(
        reservoir, readout, values[:seed_length], steps, scaler=scaler
    )
    return prediction


def main():
    output = ROOT / "docs" / "figures" / "fig8_autonomous_attractor.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectory = lorenz63()
    train_length, forecast_steps = 1600, 400
    mean = trajectory[:train_length, 0].mean()
    scale = trajectory[:train_length, 0].std()
    signal = (trajectory[:, 0] - mean) / scale

    fd = FDReservoir(n_qudits=16, d=4, gamma=0.35,
                     spectral_radius=0.95, seed=7, multi_timescale=True,
                     complex_modes=True)
    esn = StandardESN(dim=fd.dim, seed=7)
    fd_prediction = fit_and_rollout(fd, signal, train_length, forecast_steps)
    esn_prediction = fit_and_rollout(esn, signal, train_length, forecast_steps)
    fd_capacity_reservoir = FDReservoir(n_qudits=16, d=4, gamma=0.35,
                                        spectral_radius=0.95, seed=7,
                                        multi_timescale=True, complex_modes=True)
    esn_capacity_reservoir = StandardESN(dim=fd.dim, seed=7)
    equal_fd = FDReservoir(n_qudits=8, d=4, gamma=0.35, spectral_radius=0.95, seed=7,
                           multi_timescale=True, complex_modes=True)
    equal_esn = StandardESN(dim=2 * equal_fd.dim, seed=7)
    equal_fd_capacity = compute_memory_capacity(equal_fd, max_lag=40, n_samples=2600,
                                                washout=100, seed=11)
    equal_esn_capacity = compute_memory_capacity(equal_esn, max_lag=40, n_samples=2600,
                                                 washout=100, seed=11)
    fd_capacity = compute_memory_capacity(fd_capacity_reservoir, max_lag=40, n_samples=2600,
                                          washout=100, seed=11)
    esn_capacity = compute_memory_capacity(esn_capacity_reservoir, max_lag=40, n_samples=2600,
                                           washout=100, seed=11)

    forecast_time = np.arange(train_length, train_length + forecast_steps)
    fig = plt.figure(figsize=(13, 8), facecolor="white")
    attractor = fig.add_subplot(2, 2, 1, projection="3d")
    attractor.plot(*trajectory[300:1900].T, color="#64748b", lw=0.55,
                   alpha=0.75, label="Lorenz-63")
    attractor.set_title("Lorenz-63 reference attractor")
    attractor.set_xlabel("x")
    attractor.set_ylabel("y")
    attractor.set_zlabel("z")
    attractor.legend(loc="upper left")

    forecast = fig.add_subplot(2, 2, 2)
    truth = signal[train_length:train_length + forecast_steps]
    forecast.plot(forecast_time, truth, color="#111827", lw=1.5, label="Lorenz x")
    forecast.plot(forecast_time, fd_prediction, color="#2563eb", lw=1.2,
                  label="FD-PRC autonomous")
    forecast.plot(forecast_time, esn_prediction, color="#dc2626", lw=1.1,
                  alpha=0.85, label="ESN autonomous")
    forecast.axvline(train_length, color="#64748b", ls="--", lw=1)
    forecast.set_title("Closed-loop x-component forecast")
    forecast.set_xlabel("Lorenz integration step")
    forecast.set_ylabel("Training-normalized x")
    forecast.legend(fontsize=8)
    forecast.grid(alpha=0.25)

    linear = fig.add_subplot(2, 2, 3)
    lags = fd_capacity["lags"]
    linear.plot(lags, fd_capacity["linear"], color="#2563eb",
                label=f"FD-PRC complex modes (sum={fd_capacity['linear_total']:.2f})")
    linear.plot(lags, esn_capacity["linear"], color="#dc2626",
                label=f"Matched ESN (sum={esn_capacity['linear_total']:.2f})")
    linear.set_title("Linear memory capacity")
    linear.set_xlabel("Input lag")
    linear.set_ylabel("Held-out squared correlation")
    linear.legend(fontsize=8)
    linear.grid(alpha=0.25)

    nonlinear = fig.add_subplot(2, 2, 4)
    nonlinear.plot(lags, fd_capacity["nonlinear"], color="#2563eb",
                   label=f"FD-PRC complex modes (sum={fd_capacity['nonlinear_total']:.2f})")
    nonlinear.plot(lags, esn_capacity["nonlinear"], color="#dc2626",
                   label=f"Matched ESN (sum={esn_capacity['nonlinear_total']:.2f})")
    nonlinear.set_title("Quadratic memory capacity")
    nonlinear.set_xlabel("Input lag")
    nonlinear.set_ylabel("Held-out squared correlation")
    nonlinear.legend(fontsize=8)
    nonlinear.grid(alpha=0.25)

    fig.suptitle("Autonomous Forecasting & Memory Capacity", fontsize=17,
                 fontweight="bold")
    fig.text(0.5, 0.015,
             "One-step ridge readouts are trained before feedback; forecasts are recursively generated without teacher forcing. "
             "Memory capacities use held-out Gaussian inputs and reservoir observables only.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(output, format="svg")
    plt.close(fig)
    print(f"Saved {output}")
    print(f"FD-PRC MC: linear={fd_capacity['linear_total']:.3f}, "
          f"quadratic={fd_capacity['nonlinear_total']:.3f}")
    print(f"Matched ESN MC: linear={esn_capacity['linear_total']:.3f}, "
          f"quadratic={esn_capacity['nonlinear_total']:.3f}")
    print(f"Equal-DOF FD-PRC (32 complex = 64 real) MC: "
          f"linear={equal_fd_capacity['linear_total']:.3f}, "
          f"quadratic={equal_fd_capacity['nonlinear_total']:.3f}")
    print(f"Equal-DOF ESN (64 real states) MC: "
          f"linear={equal_esn_capacity['linear_total']:.3f}, "
          f"quadratic={equal_esn_capacity['nonlinear_total']:.3f}")
    print("Memory and conditional Lyapunov by seed:")
    for reservoir_seed, input_seed in ((7, 11), (42, 0), (123, 13)):
        signal = np.random.default_rng(input_seed).standard_normal(1200)
        for label, kwargs in (
            ("legacy", {}),
            ("multi-timescale", {"multi_timescale": True}),
            ("complex modes", {"multi_timescale": True, "complex_modes": True}),
        ):
            reservoir = FDReservoir(n_qudits=16, d=4, gamma=0.35,
                                    spectral_radius=0.95, seed=reservoir_seed,
                                    **kwargs)
            capacity = (fd_capacity if reservoir_seed == 7 and label == "complex modes"
                        else compute_memory_capacity(reservoir, max_lag=40,
                                                     n_samples=2600, washout=100,
                                                     seed=input_seed))
            exponent = compute_lyapunov_exponent(reservoir, signal, transient=200)
            print(f"{reservoir_seed}/{input_seed} {label}: "
                  f"linear={capacity['linear_total']:.3f} "
                  f"quadratic={capacity['nonlinear_total']:.3f} "
                  f"lyapunov={exponent:.3f}")


if __name__ == "__main__":
    main()

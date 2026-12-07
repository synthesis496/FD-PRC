"""Benchmark FD-PRC and a standard ESN on noisy chaotic tasks."""

import numpy as np

from fdprc.data import collect, mackey_glass, narma10
from fdprc.healing import HealingLayer
from fdprc.readout import HebbianReadout, RidgeReadout, ZeroShotReadout, rmse
from fdprc.reservoir import FDReservoir


class StandardESN:
    def __init__(self, dim=32, rho=0.9, seed=42):
        rng = np.random.default_rng(seed)
        self.state = np.zeros(dim)
        w = rng.standard_normal((dim, dim))
        eigenvalues = np.linalg.eigvals(w)
        self.w = w * rho / (np.max(np.abs(eigenvalues)) + 1e-12)
        self.w_in = rng.standard_normal(dim)
        self.state = np.zeros(dim)

    def step(self, u):
        self.state = np.tanh(self.w @ self.state + self.w_in * u)
        return np.concatenate((self.state, self.state ** 2))


def add_sudden_perturbation(series, strength=1.0):
    out = np.asarray(series, dtype=float).copy()
    index = len(out) // 2
    out[index:] += strength
    return out


def collect_esn(u_series, dim=32, seed=42):
    esn = StandardESN(dim=dim, seed=seed)
    return np.asarray([esn.step(u) for u in u_series])


def next_step_split(features, target, few_shot=30):
    X = features[:-1]
    y = target[1:]
    split = int(0.75 * len(X))
    return X[:split], y[:split], X[split:], y[split:], few_shot


def nrmse(y, yh):
    """RMSE normalized by target standard deviation (lower is better)."""
    scale = float(np.std(y))
    if scale <= 1e-12:
        return float("inf")
    return rmse(y, yh) / scale


def evaluate_model(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    return nrmse(y_test, model.predict(X_test))


def benchmark_task(name, u):
    u = add_sudden_perturbation(u)
    rng = np.random.default_rng(123)
    u += 0.05 * rng.standard_normal(len(u))

    fd = FDReservoir(n_qudits=8, d=4, input_scale=0.25,
                     spectral_radius=0.95, seed=123)
    healing = HealingLayer(fd.psi.copy(), gamma_heal=0.08)
    fd_features = collect(fd, u, heal=healing)
    esn_features = collect_esn(u, dim=fd_features.shape[1] // 2, seed=123)

    Xtr, ytr, Xte, yte, few = next_step_split(fd_features, u)
    fd_zero = evaluate_model(ZeroShotReadout(seed=123), Xtr, ytr, Xte, yte)
    fd_hebbian = evaluate_model(HebbianReadout(eta=0.5), Xtr, ytr, Xte, yte)
    fd_few = evaluate_model(RidgeReadout(), Xtr[:few], ytr[:few], Xte, yte)

    ex, ey, exte, eyte, _ = next_step_split(esn_features, u)
    esn_zero = evaluate_model(ZeroShotReadout(seed=123), ex, ey, exte, eyte)
    esn_few = evaluate_model(RidgeReadout(), ex[:few], ey[:few], exte, eyte)

    return {
        "task": name,
        "FD-PRC Zero-Shot": fd_zero,
        "FD-PRC One-Pass Hebbian": fd_hebbian,
        "FD-PRC Few-Shot K=30": fd_few,
        "Standard ESN Zero-Shot": esn_zero,
        "Standard ESN Few-Shot K=30": esn_few,
    }


def print_comparison_table(results):
    """Print aligned NRMSE columns."""
    columns = (
        "task",
        "FD-PRC Zero-Shot",
        "FD-PRC Hebbian",
        "FD-PRC K=30 Ridge",
        "ESN Zero-Shot",
        "ESN K=30 Ridge",
    )
    rows = [
        [
            result["task"],
            f"{result['FD-PRC Zero-Shot']:.6f}",
            f"{result['FD-PRC One-Pass Hebbian']:.6f}",
            f"{result['FD-PRC Few-Shot K=30']:.6f}",
            f"{result['Standard ESN Zero-Shot']:.6f}",
            f"{result['Standard ESN Few-Shot K=30']:.6f}",
        ]
        for result in results
    ]
    widths = [max(len(column), *(len(row[i]) for row in rows)) for i, column in enumerate(columns)]
    format_row = lambda row: "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |"
    rule = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    print("NRMSE (RMSE / test-target standard deviation; lower is better)")
    print(rule)
    print(format_row(columns))
    print(rule)
    for row in rows:
        print(format_row(row))
    print(rule)


def main():
    tasks = {
        "Mackey-Glass tau=17": mackey_glass(T=600, tau=17, noise=0.05, seed=1),
        "NARMA-10": narma10(T=600, noise=0.05, seed=2),
    }
    results = [benchmark_task(name, series) for name, series in tasks.items()]
    print_comparison_table(results)


if __name__ == "__main__":
    main()

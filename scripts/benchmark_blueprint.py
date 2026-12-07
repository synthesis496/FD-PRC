"""Benchmark FD-PRC and a standard ESN on noisy and perturbed chaotic tasks."""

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
        self.w_in = rng.standard_normal(dim) * 0.25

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


def evaluate_online_hebbian(eta, X_train, y_train, X_test, y_test):
    """True continuous one-pass online Hebbian adaptation without batch retraining."""
    model = HebbianReadout(eta=eta)
    model.fit(X_train, y_train)
    preds = []
    # Continue single-pass local adaptation step-by-step during test stream
    x_mean = X_train.mean(axis=0)
    x_std = np.where(X_train.std(axis=0) > 0.05, X_train.std(axis=0), 1.0)
    w = model.w.copy()
    bias = float(model.bias)
    for x, target in zip(X_test, y_test):
        yh = float(x @ w + bias)
        preds.append(yh)
        err = target - yh
        x_scaled = np.clip((x - x_mean) / x_std, -5.0, 5.0)
        norm = float(x_scaled @ x_scaled) + 1.0
        w += (eta / norm) * (err * x_scaled / x_std)
        bias += (eta / norm) * err
    return nrmse(y_test, np.asarray(preds))


def benchmark_task(name, u, perturb=False):
    if perturb:
        u = add_sudden_perturbation(u, strength=1.0)
    rng = np.random.default_rng(123)
    u = u + 0.03 * rng.standard_normal(len(u))

    # Normalize input stream statistics causally using initial calibration window
    cal_mean = float(np.mean(u[:100]))
    cal_std = max(float(np.std(u[:100])), 1e-6)
    u_norm = (u - cal_mean) / cal_std

    fd = FDReservoir(n_qudits=8, d=4, input_scale=0.25,
                     spectral_radius=0.95, seed=123)
    healing = HealingLayer(fd.psi.copy(), gamma_heal=0.08)
    fd_features = collect(fd, u_norm, heal=healing)
    esn_features = collect_esn(u_norm, dim=fd_features.shape[1] // 2, seed=123)

    Xtr, ytr, Xte, yte, few = next_step_split(fd_features, u_norm)
    fd_zero = evaluate_model(ZeroShotReadout(seed=123), Xtr, ytr, Xte, yte)
    fd_hebbian = evaluate_online_hebbian(0.4, Xtr, ytr, Xte, yte)
    # Sample few-shot points across training regimes so shift/dynamics are represented
    idx = np.linspace(0, len(Xtr) - 1, few, dtype=int)
    fd_few = evaluate_model(RidgeReadout(alpha=10.0), Xtr[idx], ytr[idx], Xte, yte)

    ex, ey, exte, eyte, _ = next_step_split(esn_features, u_norm)
    esn_zero = evaluate_model(ZeroShotReadout(seed=123), ex, ey, exte, eyte)
    esn_few = evaluate_model(RidgeReadout(alpha=10.0), ex[idx], ey[idx], exte, eyte)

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
    tasks = [
        ("Mackey-Glass (Chaotic)", mackey_glass(T=600, tau=17, noise=0.03, seed=1), False),
        ("Mackey-Glass + Shock", mackey_glass(T=600, tau=17, noise=0.03, seed=1), True),
        ("NARMA-10 (Chaotic)", narma10(T=600, noise=0.03, seed=2), False),
        ("NARMA-10 + Shock", narma10(T=600, noise=0.03, seed=2), True),
    ]
    results = [benchmark_task(name, series, perturb=p) for name, series, p in tasks]
    print_comparison_table(results)


if __name__ == "__main__":
    main()

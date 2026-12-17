"""Benchmark FD-PRC and a standard ESN on noisy and perturbed chaotic tasks."""

from pathlib import Path
import numpy as np

from fdprc.data import FeatureScaler, collect, mackey_glass, narma10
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
    preds = model.predict(X_test)
    return nrmse(y_test, preds), preds


def evaluate_online_hebbian(eta, X_train, y_train, X_test, y_test):
    """True continuous one-pass online Hebbian adaptation without batch retraining."""
    model = HebbianReadout(eta=eta)
    model.fit(X_train, y_train)
    preds = []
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
    preds = np.asarray(preds)
    return nrmse(y_test, preds), preds


def benchmark_task(name, u, perturb=False, return_traces=False):
    if perturb:
        u = add_sudden_perturbation(u, strength=1.0)
    rng = np.random.default_rng(123)
    u = u + 0.03 * rng.standard_normal(len(u))

    cal_mean = float(np.mean(u[:100]))
    cal_std = max(float(np.std(u[:100])), 1e-6)
    u_norm = (u - cal_mean) / cal_std

    fd = FDReservoir(n_qudits=8, d=4, input_scale=0.25,
                     spectral_radius=0.95, seed=123)
    healing = HealingLayer(fd.psi.copy(), gamma_heal=0.08)
    # Feature row t pairs with target t+1, so the first `n_train` rows are the
    # training split; standardization statistics come from those rows only.
    n_train = int(0.75 * (len(u_norm) - 1))
    fd_features = collect(fd, u_norm, heal=healing, train_len=n_train)
    esn_features = collect_esn(u_norm, dim=fd_features.shape[1] // 2, seed=123)
    esn_features = FeatureScaler().fit(esn_features[:n_train]).transform(esn_features)

    Xtr, ytr, Xte, yte, few = next_step_split(fd_features, u_norm)
    fd_zero, fd_zero_pred = evaluate_model(ZeroShotReadout(seed=123), Xtr, ytr, Xte, yte)
    fd_hebbian, fd_heb_pred = evaluate_online_hebbian(0.4, Xtr, ytr, Xte, yte)
    idx = np.linspace(0, len(Xtr) - 1, few, dtype=int)
    fd_few, _ = evaluate_model(RidgeReadout(alpha=10.0), Xtr[idx], ytr[idx], Xte, yte)

    ex, ey, exte, eyte, _ = next_step_split(esn_features, u_norm)
    esn_zero, esn_zero_pred = evaluate_model(ZeroShotReadout(seed=123), ex, ey, exte, eyte)
    esn_few, _ = evaluate_model(RidgeReadout(alpha=10.0), ex[idx], ey[idx], exte, eyte)

    res = {
        "task": name,
        "FD-PRC Zero-Shot": fd_zero,
        "FD-PRC One-Pass Hebbian": fd_hebbian,
        "FD-PRC Few-Shot K=30": fd_few,
        "Standard ESN Zero-Shot": esn_zero,
        "Standard ESN Few-Shot K=30": esn_few,
    }
    if return_traces:
        res["traces"] = {
            "target": yte,
            "fd_zero": fd_zero_pred,
            "fd_hebbian": fd_heb_pred,
            "esn_zero": esn_zero_pred,
        }
    return res


def save_shock_figure(traces, out_path="docs/figures/fig7_chaotic_shock.svg"):
    """Render SVG comparing FD-PRC vs Standard ESN on Mackey-Glass + Shock."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(traces["target"]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor("white")

    ax1.plot(t, traces["target"], color="#111827", lw=1.8, label="Ground Truth (Mackey-Glass + Shock)")
    ax1.plot(t, traces["fd_zero"], color="#2563eb", lw=1.5, label=f"FD-PRC Zero-Shot (NRMSE={nrmse(traces['target'], traces['fd_zero']):.3f})")
    ax1.plot(t, traces["fd_hebbian"], color="#059669", lw=1.3, ls="--", label=f"FD-PRC One-Pass Hebbian (NRMSE={nrmse(traces['target'], traces['fd_hebbian']):.3f})")
    ax1.plot(t, traces["esn_zero"], color="#dc2626", lw=1.2, alpha=0.75, label=f"Standard ESN Zero-Shot (NRMSE={nrmse(traces['target'], traces['esn_zero']):.3f})")
    ax1.set_ylabel("Normalized Amplitude")
    ax1.set_title("Chaotic Regime-Shift Tracking: FD-PRC vs. Standard ESN (Training-Free & One-Pass)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax1.grid(True, alpha=0.25)

    err_fd = np.abs(traces["target"] - traces["fd_zero"])
    err_esn = np.abs(traces["target"] - traces["esn_zero"])
    ax2.fill_between(t, err_esn, color="#dc2626", alpha=0.25, label="ESN Zero-Shot Abs Error")
    ax2.plot(t, err_esn, color="#dc2626", lw=1.0)
    ax2.fill_between(t, err_fd, color="#2563eb", alpha=0.35, label="FD-PRC Zero-Shot Abs Error")
    ax2.plot(t, err_fd, color="#2563eb", lw=1.2)
    ax2.set_ylabel("|Error|")
    ax2.set_xlabel("Test Time Step (Post-Shock Regime)")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, format="svg")
    plt.close(fig)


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
        ("Mackey-Glass (Chaotic)", mackey_glass(T=600, tau=17, noise=0.03, seed=1), False, False),
        ("Mackey-Glass + Shock", mackey_glass(T=600, tau=17, noise=0.03, seed=1), True, True),
        ("NARMA-10 (Chaotic)", narma10(T=600, noise=0.03, seed=2), False, False),
        ("NARMA-10 + Shock", narma10(T=600, noise=0.03, seed=2), True, False),
    ]
    results = []
    for name, series, p, trace in tasks:
        res = benchmark_task(name, series, perturb=p, return_traces=trace)
        if trace and "traces" in res:
            save_shock_figure(res["traces"])
        results.append(res)
    print_comparison_table(results)


if __name__ == "__main__":
    main()

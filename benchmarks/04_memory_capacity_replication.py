"""Paired, untuned 30-seed equal-real-DOF memory-capacity comparison."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fdprc.dynamics import compute_memory_capacity
from fdprc.reservoir import FDReservoir


class ClippedEqualDOFESN:
    """The benchmark's 64-real-state tanh ESN with causal step clipping."""

    def __init__(self, seed, threshold, dim=64, rho=0.9):
        rng = np.random.default_rng(seed)
        matrix = rng.standard_normal((dim, dim))
        radius = np.max(np.abs(np.linalg.eigvals(matrix)))
        self.weights = matrix * (rho / max(radius, 1e-12))
        self.input_weights = rng.standard_normal(dim) * 0.3
        self.state = np.zeros(dim)
        self.threshold = threshold
        self.last_input = None

    def step(self, value, t_idx=None, dt=0.1, heal=None):
        del t_idx, dt, heal
        if self.last_input is None:
            accepted = value
        else:
            accepted = np.clip(value, self.last_input - self.threshold,
                               self.last_input + self.threshold)
        self.last_input = accepted
        self.state = np.tanh(self.weights @ self.state + self.input_weights * accepted)
        return np.concatenate((self.state, np.abs(self.state), self.state ** 2))


def _capacity_pair(seed):
    fd = FDReservoir(n_qudits=8, d=4, gamma=0.35, spectral_radius=0.95,
                     seed=seed, multi_timescale=True, complex_modes=True)
    values = np.random.default_rng(seed).standard_normal(2600)
    threshold = float(np.quantile(np.abs(np.diff(values[:int(0.7 * len(values))])),
                                  0.999))
    esn = ClippedEqualDOFESN(seed=seed, threshold=threshold)
    options = dict(max_lag=40, washout=100, train_fraction=0.7, alpha=1e-6,
                   signal=values)
    fd_capacity = compute_memory_capacity(fd, **options)
    esn_capacity = compute_memory_capacity(esn, **options)
    return {
        "seed": seed,
        "esn_clip_threshold": threshold,
        "fd_linear": fd_capacity["linear_total"],
        "fd_quadratic": fd_capacity["nonlinear_total"],
        "esn_linear": esn_capacity["linear_total"],
        "esn_quadratic": esn_capacity["nonlinear_total"],
        "linear_difference": fd_capacity["linear_total"] - esn_capacity["linear_total"],
        "quadratic_difference": fd_capacity["nonlinear_total"] - esn_capacity["nonlinear_total"],
    }


def _summary(records):
    result = {}
    for metric in ("linear", "quadratic"):
        fd = np.asarray([row[f"fd_{metric}"] for row in records])
        esn = np.asarray([row[f"esn_{metric}"] for row in records])
        differences = np.asarray([row[f"{metric}_difference"] for row in records])
        result[metric] = {
            "fd_mean": float(fd.mean()),
            "fd_population_sd": float(fd.std(ddof=0)),
            "esn_mean": float(esn.mean()),
            "esn_population_sd": float(esn.std(ddof=0)),
            "paired_difference_mean": float(differences.mean()),
            "paired_difference_population_sd": float(differences.std(ddof=0)),
            "mean_ratio_fd_to_esn": float(fd.mean() / esn.mean()),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30,
                        help="number of paired seeds starting at 0 (default: 30)")
    parser.add_argument("--output", type=Path, default=Path("memory-capacity.json"),
                        help="path for the full JSON results")
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be positive")

    records = [_capacity_pair(seed) for seed in range(args.seeds)]
    report = {
        "protocol": {
            "seeds": list(range(args.seeds)),
            "fd_components": 32,
            "fd_real_coordinates": 64,
            "fd_parameters": {
                "n_qudits": 8, "d": 4, "gamma": 0.35,
                "spectral_radius": 0.95, "multi_timescale": True,
                "complex_modes": True,
            },
            "esn_real_coordinates": 64,
            "esn_rho": 0.9,
            "capacity": {
                "max_lag": 40, "n_samples": 2600, "washout": 100,
                "train_fraction": 0.7, "alpha": 1e-6,
            },
            "esn_clipping": "Causal step clipping; threshold is the 0.999 quantile of absolute training-prefix input differences.",
            "paired_seed_use": "Each seed initializes both models and generates their shared Gaussian input.",
            "summary_convention": "Population standard deviation (ddof=0); paired difference is FD minus ESN; ratio is ratio of means.",
        },
        "per_seed": records,
        "summary": _summary(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    print("| Capacity | FD-PRC mean ± SD | ESN mean ± SD | Paired FD − ESN mean ± SD | Mean ratio |")
    print("|---|---:|---:|---:|---:|")
    for metric, label in (("linear", "Linear"), ("quadratic", "Quadratic")):
        row = report["summary"][metric]
        print(f"| {label} | {row['fd_mean']:.6f} ± {row['fd_population_sd']:.6f} "
              f"| {row['esn_mean']:.6f} ± {row['esn_population_sd']:.6f} "
              f"| {row['paired_difference_mean']:.6f} ± "
              f"{row['paired_difference_population_sd']:.6f} "
              f"| {row['mean_ratio_fd_to_esn']:.6f} |")
    print(f"Saved {args.seeds} paired seeds to {args.output}")


if __name__ == "__main__":
    main()

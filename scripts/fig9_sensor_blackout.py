"""Simulated sensor blackout and impulse glitches with supervised online readouts."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdprc.data import collect, mackey_glass
from fdprc.healing import HealingLayer
from fdprc.reservoir import FDReservoir

from benchmark_blueprint import evaluate_online_hebbian, nrmse
from fig8_autonomous_attractor import StandardESN


ROOT = Path(__file__).resolve().parents[1]


def sustained_recovery(errors, baseline, start, window=10, factor=1.5):
    """Steps until a full window's mean absolute error meets the threshold."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not np.isfinite(errors).all():
        raise ValueError("errors must be a finite one-dimensional array")
    if not 0 <= start < len(errors) or window < 1 or not np.isfinite(baseline) or baseline < 0:
        raise ValueError("invalid recovery parameters")
    for end in range(start + window, len(errors) + 1):
        if np.mean(errors[end - window:end]) <= factor * baseline:
            return end - start
    return None


def run_benchmark(n_steps=1800, train_end=700, blackout_at=1200,
                  blackout_length=20, seed=11):
    """Predict clean next samples; reveal each clean target after prediction.

    Blackout zeroes the physical input. Three seeded impulses are injected
    before the blackout, leaving a clean 100-step pre-blackout baseline.
    Both models receive identical inputs, scaling, and supervised online
    Hebbian updates; only FD-PRC uses healing.
    """
    if (blackout_length < 1 or not 0 < train_end < blackout_at - 300
            or blackout_at + blackout_length + 201 > n_steps):
        raise ValueError("insufficient train, baseline, or post-blackout samples")
    target = mackey_glass(T=n_steps, noise=0.02, seed=seed)
    observed = target.copy()
    rng = np.random.default_rng(seed)
    spikes = blackout_at - np.array([300, 240, 180])
    observed[spikes] += rng.choice([-1.0, 1.0], size=3) * 5.0
    observed[blackout_at:blackout_at + blackout_length] = 0.0

    mean = float(target[:train_end].mean())
    std = float(target[:train_end].std())
    if std <= 1e-12:
        raise ValueError("training signal has zero variance")
    normalized_input = (observed - mean) / std
    normalized_target = (target - mean) / std
    fd = FDReservoir(seed=seed, multi_timescale=True)
    healing = HealingLayer(fd.psi)
    esn = StandardESN(dim=fd.dim, seed=seed)
    models = {
        "FD-PRC + healing": collect(fd, normalized_input, heal=healing,
                                     train_len=train_end - 1),
        "Standard ESN": collect(esn, normalized_input, train_len=train_end - 1),
    }

    results = {}
    for name, features in models.items():
        _, predictions = evaluate_online_hebbian(
            0.4, features[:train_end - 1], normalized_target[1:train_end],
            features[train_end - 1:-1], normalized_target[train_end:],
        )
        aligned = np.full(n_steps, np.nan)
        aligned[train_end:] = predictions
        errors = np.abs(aligned - normalized_target)
        first_post_target = blackout_at + blackout_length + 1
        baseline = float(np.mean(errors[blackout_at - 100:blackout_at]))
        recovery = sustained_recovery(errors[train_end:], baseline,
                                     first_post_target - train_end)
        post = slice(first_post_target, first_post_target + 200)
        results[name] = {
            "prediction": aligned,
            "error": errors,
            "baseline_mae": baseline,
            "recovery_steps": recovery,
            "post_nrmse": nrmse(normalized_target[post], aligned[post]),
        }
    return {
        "target": normalized_target, "observed": normalized_input,
        "raw_target": target, "raw_observed": observed,
        "blackout_at": blackout_at, "blackout_length": blackout_length,
        "spikes": spikes, "results": results,
    }


def main():
    result = run_benchmark()
    blackout_at = result["blackout_at"]
    blackout_end = blackout_at + result["blackout_length"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    x = np.arange(len(result["target"]))
    axes[0].plot(x, result["target"], color="#111827", lw=1.5, label="Clean target")
    axes[0].plot(x, result["observed"], color="#9ca3af", lw=0.8, alpha=0.6,
                 label="Corrupted sensor input")
    for (name, value), color in zip(result["results"].items(), ("#2563eb", "#dc2626")):
        recovery = value["recovery_steps"]
        label = f"{name}: post NRMSE={value['post_nrmse']:.3f}, recovery=" + (
            f"{recovery} steps" if recovery is not None else "not reached"
        )
        axes[0].plot(x, value["prediction"], color=color, lw=1.1, label=label)
        axes[1].plot(x, value["error"], color=color, lw=1.0, label=name)
        axes[1].axhline(1.5 * value["baseline_mae"], color=color, lw=0.8, ls=":")
        print(label)
    for ax in axes:
        ax.axvspan(blackout_at, blackout_end, color="#f59e0b", alpha=0.2,
                   label="20-step blackout")
        for spike in result["spikes"]:
            ax.axvline(spike, color="#9333ea", lw=0.8, ls="--", alpha=0.8)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Training-normalized signal")
    visible = np.r_[result["target"][blackout_at - 350:blackout_end + 220],
                    *[value["prediction"][blackout_at - 350:blackout_end + 220]
                      for value in result["results"].values()]]
    axes[0].set_ylim(float(np.min(visible)) - 0.3, float(np.max(visible)) + 0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_title("Simulated blackout and impulses: supervised online prediction")
    axes[1].set_ylabel("Absolute error")
    axes[1].set_xlabel("Target time step")
    axes[1].set_yscale("symlog", linthresh=0.03)
    axes[1].legend(fontsize=8)
    axes[1].set_xlim(blackout_at - 350, blackout_end + 220)
    fig.text(0.5, 0.01,
             "Purple: input spikes (clipped); orange: blackout (input time). Dotted: 1.5× pre-blackout MAE. "
             "Recovery requires a 10-step mean below threshold; clean targets are revealed after each prediction.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = ROOT / "docs" / "figures" / "fig9_sensor_blackout.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

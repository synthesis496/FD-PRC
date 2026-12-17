"""Compare fixed readouts during a simulated, detected sensor blackout."""

from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdprc.data import FeatureScaler, collect, mackey_glass
from fdprc.healing import HealingLayer
from fdprc.readout import RidgeReadout, autonomous_predict
from fdprc.reservoir import FDReservoir, IDENTITY_HEAL

from fig8_autonomous_attractor import StandardESN


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (3, 11, 21, 42, 99, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16)


def paired_permutation_pvalue(first, second):
    """Two-sided exact paired sign-flip test of the mean score difference."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape:
        raise ValueError("paired scores must have matching shapes")
    differences = first - second
    if differences.ndim != 1 or not 1 <= len(differences) <= 20 or not np.isfinite(differences).all():
        raise ValueError("paired scores must contain 1 to 20 finite differences")
    totals = np.array([0.0])
    for difference in differences:
        totals = np.concatenate((totals + difference, totals - difference))
    observed = abs(differences.sum())
    return float(np.mean(np.abs(totals) >= observed - 1e-12))


class _RecordingHealing(HealingLayer):
    def __init__(self, initial_psi):
        super().__init__(initial_psi, adaptive=True)
        self.input_anomaly_steps = []

    def apply_with_input(self, psi, t_idx, value):
        result = super().apply_with_input(psi, t_idx, value)
        if self.last_input_anomaly:
            self.input_anomaly_steps.append(t_idx)
        return result


def run_trial(seed, target=None, train_end=700, blackout_at=1200,
              blackout_length=25):
    """Run a detected outage using only prior observations and predictions.

    Both one-step ridge readouts are frozen after training on noisy sensor
    observations. At dropout the sensor reads zero and a known availability
    flag causes each model to use its own previous prediction instead. No
    labels or sensor values from the outage are supplied to either model.
    Adaptive healing tracks observed history but is paused during feedback.
    ``target`` is used only to simulate observations and to score afterwards.
    """
    if not isinstance(blackout_length, (int, np.integer)) or blackout_length < 1:
        raise ValueError("blackout_length must be a positive integer")
    if not 10 <= train_end < blackout_at - 300:
        raise ValueError("training must end before the first impulse")
    if target is None:
        offset = 1000 + (seed * 37) % 4000
        target = mackey_glass(T=offset + blackout_at + blackout_length + 30)[offset:]
    target = np.asarray(target, dtype=float)
    if (target.ndim != 1 or len(target) < blackout_at + blackout_length
            or not np.isfinite(target).all()):
        raise ValueError("target must be finite and cover the blackout")

    rng = np.random.default_rng(seed)
    sensor = target + 0.02 * rng.standard_normal(len(target))
    spikes = blackout_at - np.array([300, 240, 180])
    sensor[spikes] += rng.choice([-1.0, 1.0], size=3) * 5.0
    sensor[blackout_at:blackout_at + blackout_length] = 0.0
    mean = float(sensor[:train_end].mean())
    scale = float(sensor[:train_end].std())
    if scale <= 1e-12:
        raise ValueError("training observations must have nonzero variance")
    history = (sensor[:blackout_at] - mean) / scale

    fd = FDReservoir(seed=seed, multi_timescale=True, limit_cycle_feedback=0.1)
    healing = _RecordingHealing(fd.psi)
    fd_no_healing = FDReservoir(seed=seed, multi_timescale=True,
                                limit_cycle_feedback=0.1)
    esn = StandardESN(dim=fd.dim, seed=seed)
    esn_equal_dof = StandardESN(dim=2 * fd.dim, seed=seed)  # 64 real = 32 complex x 2
    predictions = {}
    detected_impulses = []
    models = (("FD-PRC + adaptive healing", fd, healing),
              ("FD-PRC without healing", fd_no_healing, None),
              ("ESN", esn, None),
              ("ESN (64 real, equal DOF)", esn_equal_dof, None))
    for name, reservoir, heal in models:
        tracker = deepcopy(heal) if heal is not None else IDENTITY_HEAL
        raw = collect(deepcopy(reservoir), history,
                      heal=tracker,
                      standardize=False)
        scaler = FeatureScaler().fit(raw[:train_end - 1])
        readout = RidgeReadout(alpha=1.0).fit(
            scaler.transform(raw[:train_end - 1]), history[1:train_end],
        )
        if heal is not None:
            detected_impulses = [int(i) for i in spikes if i in tracker.input_anomaly_steps]
        normalized = autonomous_predict(
            reservoir, readout, history, blackout_length, heal=heal, scaler=scaler,
            heal_during_rollout=False,
        )
        predictions[name] = normalized * scale + mean

    truth = target[blackout_at:blackout_at + blackout_length]
    return {
        "target": target, "sensor": sensor, "spikes": spikes,
        "blackout_at": blackout_at, "blackout_length": blackout_length,
        "detected_impulses": detected_impulses,
        "predictions": predictions, "scale": scale,
        "nrmse": {
            name: float(np.sqrt(np.mean((prediction - truth) ** 2)) / scale)
            for name, prediction in predictions.items()
        },
    }


def main():
    trials = [run_trial(seed) for seed in SEEDS]
    print("Detected injected impulses:",
          sum(len(t["detected_impulses"]) for t in trials), "/", 3 * len(trials))
    first = trials[0]
    start = first["blackout_at"]
    length = first["blackout_length"]
    stop = start + length
    summary = {}
    colors = {"FD-PRC + adaptive healing": "#2563eb", "FD-PRC without healing": "#059669",
              "ESN": "#dc2626", "ESN (64 real, equal DOF)": "#ea580c"}
    for name in colors:
        scores = np.asarray([trial["nrmse"][name] for trial in trials])
        summary[name] = (float(scores.mean()), float(scores.std()))
        print(f"{name} blind NRMSE: {scores.mean():.6f} ± {scores.std():.6f}"
              f" (seeds {', '.join(map(str, SEEDS))})")
    healed = np.array([trial["nrmse"]["FD-PRC + adaptive healing"] for trial in trials])
    for name in ("FD-PRC without healing", "ESN (64 real, equal DOF)"):
        comparator = np.array([trial["nrmse"][name] for trial in trials])
        print(f"Healed vs {name}: wins={np.sum(healed < comparator)}/{len(trials)}, "
              f"ties={np.sum(healed == comparator)}, "
              f"paired sign-flip p={paired_permutation_pvalue(healed, comparator):.6f}")
    for seed, trial in zip(SEEDS, trials):
        print(f"seed {seed}: " + ", ".join(
            f"{name}={trial['nrmse'][name]:.6f}" for name in colors))

    fig, axes = plt.subplots(3, 1, figsize=(10, 9.5))
    events = np.arange(start - 330, stop + 20)
    axes[0].plot(events, first["target"][events], color="#111827", lw=1.2,
                 label="Unperturbed truth")
    axes[0].plot(events, first["sensor"][events], color="#9ca3af", lw=0.9,
                 label="Corrupted sensor")
    for spike in first["spikes"]:
        axes[0].axvline(spike, color="#9333ea", lw=0.8, ls="--")
    axes[0].axvspan(start, stop, color="#f59e0b", alpha=0.18)
    axes[0].set_title("Sensor input: three impulses and detected blackout")
    axes[0].set_ylabel("Signal")
    axes[0].legend(fontsize=8, loc="best")
    axes[0].grid(alpha=0.25)

    t = np.arange(start - 80, stop + 20)
    axes[1].plot(t, first["target"][t], color="#111827", lw=1.7, label="Unobserved truth")
    axes[1].plot(t, first["sensor"][t], color="#9ca3af", lw=1, alpha=0.8,
                 label="Sensor (zero in blackout)")
    for name, color in colors.items():
        axes[1].plot(np.arange(start, stop), first["predictions"][name],
                     color=color, lw=1.7, label=f"{name} autonomous")
    axes[1].axvspan(start, stop, color="#f59e0b", alpha=0.18)
    axes[1].set_title(f"25-step blind rollout (seed {SEEDS[0]})")
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Signal")
    axes[1].legend(fontsize=8, loc="best")
    axes[1].grid(alpha=0.25)

    horizons = np.arange(1, length + 1)
    for name, color in colors.items():
        errors = np.asarray([
            np.abs(trial["predictions"][name] - trial["target"][start:stop]) / trial["scale"]
            for trial in trials
        ])
        avg, std = errors.mean(axis=0), errors.std(axis=0)
        axes[2].plot(horizons, avg, color=color,
                     label=f"{name} NRMSE {summary[name][0]:.3f} ± {summary[name][1]:.3f}")
        axes[2].fill_between(horizons, np.maximum(0, avg - std), avg + std,
                             color=color, alpha=0.16)
    axes[2].set_title(f"{len(SEEDS)}-seed mean absolute error ± population standard deviation")
    axes[2].set_xlabel("Blind forecast horizon (steps)")
    axes[2].set_ylabel("Absolute error / training sensor std")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.text(0.5, 0.01,
             "Known outage; adaptive healing paused; fixed ridge and own-prediction feedback for all models. "
             "Truth is used only for offline scoring.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = ROOT / "docs" / "figures" / "fig10_blind_blackout.svg"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

"""Paired direct-horizon forecasts under spikes and undetected sensor flatlines.

Run from the repository root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/02_fault_recovery.py. See benchmarks/README.md for the
protocol, score definitions and limitations.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

from fdprc import FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect, mackey_glass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fig8_autonomous_attractor import StandardESN


HORIZONS = (5, 10, 20)
MODELS = ("FD-PRC + healing", "ESN", "ESN + spike clipping")
TRAIN_END = 900
SAMPLES = 1800
RECOVERY_WINDOW = 60
RECOVERY_CONSECUTIVE = 5
RECOVERY_THRESHOLD = 0.5


def make_trial(seed):
    """Return normalized truth, sensor, and nonoverlapping held-out faults."""
    rng = np.random.default_rng(seed)
    offset = int(rng.integers(1000, 10000))
    truth = mackey_glass(T=offset + SAMPLES)[offset:]
    sensor = truth + rng.normal(0.0, 0.02, SAMPLES)
    center, scale = sensor[:TRAIN_END].mean(), sensor[:TRAIN_END].std()
    if scale <= 1e-12:
        raise ValueError("training sensor standard deviation must be nonzero")
    truth = (truth - center) / scale
    sensor = (sensor - center) / scale
    events = []
    for index, kind in enumerate(("spike", "flatline", "spike", "spike", "flatline", "spike")):
        start = TRAIN_END + 90 + index * 120 + int(rng.integers(0, 20))
        if kind == "spike":
            sensor[start] += rng.choice((-1.0, 1.0)) * rng.uniform(3.5, 5.0)
            end = start + 1
        else:
            end = start + 25
            sensor[start:end] = sensor[start - 1]
        events.append({"kind": kind, "start": start, "end": end})
    return truth, sensor, events


def step_threshold(sensor, train_end):
    """Calibrate the guard/clipping threshold on training observations only."""
    threshold = float(np.quantile(np.abs(np.diff(sensor[:train_end])), 0.999))
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("training data must have a positive finite step threshold")
    return threshold


def clip_spikes(sensor, threshold):
    """Causally clip each step relative to the preceding accepted sample."""
    accepted = np.empty_like(sensor)
    accepted[0] = sensor[0]
    for i in range(1, len(sensor)):
        accepted[i] = np.clip(sensor[i], accepted[i - 1] - threshold,
                              accepted[i - 1] + threshold)
    return accepted


def fit_horizons(raw, truth, train_end, horizons=HORIZONS):
    """Fit direct readouts using only labels strictly before train_end."""
    scaler = FeatureScaler().fit(raw[:train_end])
    features = scaler.transform(raw)
    predictions = {}
    for horizon in horizons:
        n_train = train_end - horizon
        model = RidgeReadout(alpha=1.0).fit(features[:n_train], truth[horizon:train_end])
        predictions[horizon] = model.predict(features)
    return predictions


def forecast_fd(sensor, truth, train_end, seed, threshold, horizons=HORIZONS):
    reservoir = FDReservoir(n_qudits=8, d=4, seed=seed, multi_timescale=True,
                            complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=50,
                           flatline_window=3, input_step_threshold=threshold)
    # Train the causal one-step gate forecaster without seeing any held-out input.
    initial = collect(deepcopy(reservoir), sensor[:train_end], heal=deepcopy(healing),
                      standardize=False)
    gate_scaler = FeatureScaler().fit(initial)
    gate_features = gate_scaler.transform(initial)
    gate_forecast = RidgeReadout(alpha=1.0).fit(gate_features[:-1], truth[1:train_end])
    raw = collect(reservoir, sensor, heal=healing, standardize=False,
                  forecaster=(gate_scaler, gate_forecast), flatline_damping=0.25)
    return fit_horizons(raw, truth, train_end, horizons)


def forecast_esn(sensor, truth, train_end, seed, threshold, clipping, horizons=HORIZONS):
    inputs = clip_spikes(sensor, threshold) if clipping else sensor
    raw = collect(StandardESN(dim=64, seed=seed), inputs, standardize=False)
    return fit_horizons(raw, truth, train_end, horizons)


def recovery_delay(errors, start, window=RECOVERY_WINDOW):
    """Return delay to five consecutive small errors, or window if censored."""
    segment = np.asarray(errors[start:start + window])
    if len(segment) != window:
        raise ValueError("recovery window exceeds available forecast origins")
    good = np.abs(segment) <= RECOVERY_THRESHOLD
    for delay in range(window - RECOVERY_CONSECUTIVE + 1):
        if good[delay:delay + RECOVERY_CONSECUTIVE].all():
            return delay, True
    return window, False


def run_trial(seed):
    truth, sensor, events = make_trial(seed)
    threshold = step_threshold(sensor, TRAIN_END)
    predictions = {
        MODELS[0]: forecast_fd(sensor, truth, TRAIN_END, seed, threshold),
        MODELS[1]: forecast_esn(sensor, truth, TRAIN_END, seed, threshold, False),
        MODELS[2]: forecast_esn(sensor, truth, TRAIN_END, seed, threshold, True),
    }
    origins = np.arange(TRAIN_END, len(truth) - max(HORIZONS))
    scores = {}
    for model, forecasts in predictions.items():
        scores[model] = {}
        for horizon in HORIZONS:
            errors = forecasts[horizon][origins] - truth[origins + horizon]
            event_results = []
            for event in events:
                delay, recovered = recovery_delay(errors, event["end"] - TRAIN_END)
                event_results.append({"kind": event["kind"], "delay": delay,
                                      "recovered": recovered})
            scores[model][horizon] = {
                "nrmse": float(np.sqrt(np.mean(errors ** 2))),
                "recovery": event_results,
            }
    return {"seed": seed, "step_threshold": threshold, "events": events, "scores": scores}


def paired_sign_flip(first, second, draws=100000, seed=2026):
    """Two-sided Monte Carlo paired sign-flip test of the mean difference."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if first.shape != second.shape or first.ndim != 1 or not first.size or draws < 1:
        raise ValueError("paired scores must have matching nonempty one-dimensional shapes")
    differences = first - second
    if not np.isfinite(differences).all():
        raise ValueError("paired scores must contain finite one-dimensional differences")
    observed = abs(differences.sum())
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, draws, 5000):
        count = min(5000, draws - start)
        signs = 2 * rng.integers(0, 2, size=(count, len(differences))) - 1
        extreme += int(np.count_nonzero(np.abs(signs @ differences) >= observed - 1e-12))
    return (extreme + 1) / (draws + 1)


def holm_adjust(pvalues):
    """Holm family-wise adjustment, preserving input order."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(order) - rank) * pvalues[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def summarize(trials, draws):
    comparisons = []
    for horizon in HORIZONS:
        for comparator in MODELS[1:]:
            fd = [trial["scores"][MODELS[0]][horizon]["nrmse"] for trial in trials]
            esn = [trial["scores"][comparator][horizon]["nrmse"] for trial in trials]
            comparisons.append({
                "horizon": horizon, "comparator": comparator,
                "mean_difference_fd_minus_esn": float(np.mean(np.asarray(fd) - esn)),
                "p": paired_sign_flip(fd, esn, draws=draws),
            })
    for result, adjusted in zip(comparisons, holm_adjust([c["p"] for c in comparisons])):
        result["p_holm"] = float(adjusted)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30, help="number of paired seeds (default: 30)")
    parser.add_argument("--permutations", type=int, default=100000,
                        help="Monte Carlo sign flips per comparison")
    parser.add_argument("--output", type=Path, help="write per-seed scores and comparisons as JSON")
    args = parser.parse_args()
    if args.seeds < 1 or args.permutations < 1:
        parser.error("--seeds and --permutations must be positive")

    trials = []
    for seed in range(args.seeds):
        trial = run_trial(seed)
        trials.append(trial)
        for horizon in HORIZONS:
            values = ", ".join(f"{model}={trial['scores'][model][horizon]['nrmse']:.4f}"
                               for model in MODELS)
            print(f"seed={seed:02d} H={horizon}: NRMSE {values}", flush=True)

    print("\nNRMSE: mean +/- population SD; recovery: restricted mean steps, recovered/total")
    for horizon in HORIZONS:
        for model in MODELS:
            nrmse = [t["scores"][model][horizon]["nrmse"] for t in trials]
            print(f"H={horizon:2d} {model}: {np.mean(nrmse):.4f} +/- {np.std(nrmse):.4f}")
            for kind in ("spike", "flatline"):
                events = [event for trial in trials
                          for event in trial["scores"][model][horizon]["recovery"]
                          if event["kind"] == kind]
                print(f"  {kind}: {np.mean([e['delay'] for e in events]):.2f} steps, "
                      f"{sum(e['recovered'] for e in events)}/{len(events)} recovered")
    comparisons = summarize(trials, args.permutations)
    print(f"\nTwo-sided paired sign-flip tests ({args.permutations} draws; Holm over 6 tests):")
    for result in comparisons:
        print(f"H={result['horizon']} FD minus {result['comparator']}: "
              f"mean={result['mean_difference_fd_minus_esn']:+.4f}, "
              f"p={result['p']:.6f}, p_holm={result['p_holm']:.6f}")
    if args.output:
        args.output.write_text(json.dumps({
            "horizons": HORIZONS, "train_end": TRAIN_END, "samples": SAMPLES,
            "recovery_window": RECOVERY_WINDOW, "recovery_threshold": RECOVERY_THRESHOLD,
            "recovery_consecutive": RECOVERY_CONSECUTIVE, "permutations": args.permutations,
            "trials": trials, "comparisons": comparisons,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()

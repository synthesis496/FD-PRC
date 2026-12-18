"""Select exportable FD settings on a training-only split and evaluate held-out faults."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import importlib.util
from itertools import product
import json
from pathlib import Path
import tempfile

import numpy as np

from fdprc import CRunner, FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect, export_to_c


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fault_recovery", ROOT / "02_fault_recovery.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

FIT_END = 600
GAMMAS = (0.08, 0.2, 0.35)
RADII = (0.7, 0.9, 0.95)
ALPHAS = (0.05, 1.0, 10.0)
DAMPING = (0.25, None)
VALIDATION_SCENARIOS = 3


@dataclass(frozen=True)
class Settings:
    gamma: float = 0.35
    spectral_radius: float = 0.95
    alpha: float = 1.0
    flatline_damping: float | None = 0.25


def validation_stream(truth, sensor, seed, scenario=0):
    """Create faults inside the training prefix using fit-only normalization."""
    truth, sensor = np.asarray(truth), np.asarray(sensor)
    if truth.shape != (benchmark.TRAIN_END,) or sensor.shape != truth.shape:
        raise ValueError("selection requires exactly the training prefix")
    mean, std = float(sensor[:FIT_END].mean()), float(sensor[:FIT_END].std())
    if std <= 1e-12:
        raise ValueError("fit-prefix sensor standard deviation must be nonzero")
    truth = (truth - mean) / std
    sensor = (sensor - mean) / std
    rng = np.random.default_rng(seed + 100000 + scenario * 10000)
    for base, kind in ((620, "spike"), (695, "flatline"), (790, "spike")):
        start = base + int(rng.integers(0, 10))
        if kind == "spike":
            sensor[start] += rng.choice((-1.0, 1.0)) * rng.uniform(3.5, 5.0)
        else:
            sensor[start:start + 25] = sensor[start - 1]
    return truth, sensor.astype(np.float32)


def fit_gate(sensor, truth, fit_end, seed, gamma, radius):
    """Fit a one-step gate forecaster and its shared scaler on the fit prefix."""
    threshold = benchmark.step_threshold(sensor, fit_end)
    reservoir = FDReservoir(n_qudits=8, d=4, seed=seed, multi_timescale=True,
                            complex_modes=True, gamma=gamma, spectral_radius=radius)
    healer = HealingLayer(reservoir.psi, adaptive=True, warmup=50, flatline_window=3,
                          input_step_threshold=threshold)
    initial = collect(deepcopy(reservoir), sensor[:fit_end], heal=deepcopy(healer),
                      standardize=False)
    scaler = FeatureScaler().fit(initial)
    initial_features = scaler.transform(initial)
    forecaster = RidgeReadout(alpha=1.0).fit(initial_features[:-1], truth[1:fit_end])
    return reservoir, healer, scaler, forecaster


def collect_features(sensor, gate, damping):
    reservoir, healer, scaler, forecaster = gate
    raw = collect(deepcopy(reservoir), sensor, heal=deepcopy(healer), standardize=False,
                  forecaster=(scaler, forecaster), flatline_damping=damping)
    return scaler.transform(raw)


def fd_features(sensor, truth, fit_end, seed, gamma, radius, damping):
    """Fit and collect with one shared scaler for exportable forecasts."""
    gate = fit_gate(sensor, truth, fit_end, seed, gamma, radius)
    return (collect_features(sensor, gate, damping), *gate)


def fit_readout(features, truth, fit_end, horizon, alpha):
    return RidgeReadout(alpha=alpha).fit(features[:fit_end - horizon],
                                        truth[horizon:fit_end])


def select_settings(truth, sensor, seed):
    """Select H=20 NRMSE using only a chronological training/validation split."""
    scenarios = [validation_stream(truth, sensor, seed, i)
                 for i in range(VALIDATION_SCENARIOS)]
    origins = np.arange(FIT_END, benchmark.TRAIN_END - max(benchmark.HORIZONS))
    records = []
    for gamma, radius in product(GAMMAS, RADII):
        gate = fit_gate(scenarios[0][1], scenarios[0][0], FIT_END, seed, gamma, radius)
        for damping in DAMPING:
            features = [collect_features(sensor, gate, damping) for _, sensor in scenarios]
            for alpha in ALPHAS:
                # All scenarios have an identical fit prefix; fit once.
                model = fit_readout(features[0], scenarios[0][0], FIT_END, 20, alpha)
                losses = []
                for (target, _), feature in zip(scenarios, features):
                    error = model.predict(feature[origins]) - target[origins + 20]
                    losses.append(float(np.sqrt(np.mean(error ** 2))))
                config = Settings(gamma, radius, alpha, damping)
                records.append({"settings": asdict(config), "nrmse": float(np.mean(losses)),
                                "scenario_nrmse": losses})
    best = min(records, key=lambda row: row["nrmse"])
    return Settings(**best["settings"]), records


def score_regions(prediction, truth, events, horizon=20):
    """Partition held-out forecast origins into clean, spike and flatline windows."""
    origins = np.arange(benchmark.TRAIN_END, len(truth) - max(benchmark.HORIZONS))
    spike = np.zeros(len(truth), dtype=bool)
    flatline = np.zeros(len(truth), dtype=bool)
    flatline_only = np.zeros(len(truth), dtype=bool)
    for event in events:
        target = spike if event["kind"] == "spike" else flatline
        target[event["start"]:event["end"] + benchmark.RECOVERY_WINDOW] = True
        if event["kind"] == "flatline":
            flatline_only[event["start"]:event["end"]] = True
    masks = {"clean": ~(spike | flatline), "spike_window": spike,
             "flatline_window": flatline, "flatline_only": flatline_only,
             "flatline_recovery": flatline & ~flatline_only}
    error = prediction[origins] - truth[origins + horizon]
    return {name: float(np.sqrt(np.mean(error[mask[origins]] ** 2)))
            for name, mask in masks.items()}


def evaluate(seed, verify_c=True, fast_tanh=False):
    truth, sensor, events = benchmark.make_trial(seed)
    selected, validation = select_settings(truth[:benchmark.TRAIN_END],
                                           sensor[:benchmark.TRAIN_END], seed)
    # C consumes float32 samples; use precisely those values in Python as well.
    sensor = sensor.astype(np.float32)
    threshold = benchmark.step_threshold(sensor, benchmark.TRAIN_END)
    features, reservoir, healer, scaler, forecaster = fd_features(
        sensor, truth, benchmark.TRAIN_END, seed, selected.gamma,
        selected.spectral_radius, selected.flatline_damping)
    origins = np.arange(benchmark.TRAIN_END, len(truth) - max(benchmark.HORIZONS))
    predictions = {}
    c_max_errors = {}
    for horizon in benchmark.HORIZONS:
        readout = fit_readout(features, truth, benchmark.TRAIN_END, horizon, selected.alpha)
        prediction = readout.predict(features)
        predictions[horizon] = prediction
        if verify_c:
            with tempfile.TemporaryDirectory(prefix="fdprc-ablation-") as directory:
                export_to_c(reservoir, healer, scaler, readout, directory,
                            forecast_readout=forecaster,
                            flatline_damping=selected.flatline_damping, fast_tanh=fast_tanh)
                c_prediction = CRunner(directory).process(sensor)
            difference = float(np.max(np.abs(c_prediction - prediction)))
            if difference >= 1e-6:
                raise RuntimeError(f"C/Python mismatch for seed {seed}, H={horizon}: {difference}")
            c_max_errors[horizon] = difference

    original = benchmark.forecast_fd(sensor, truth, benchmark.TRAIN_END, seed, threshold)
    clipped = benchmark.forecast_esn(sensor, truth, benchmark.TRAIN_END, seed, threshold, True)
    scores, recovery = {}, {}
    for name, forecasts in (("tuned FD", predictions), ("original FD", original),
                            ("clipped ESN", clipped)):
        scores[name], recovery[name] = {}, {}
        for horizon in benchmark.HORIZONS:
            error = forecasts[horizon][origins] - truth[origins + horizon]
            scores[name][horizon] = float(np.sqrt(np.mean(error ** 2)))
            recovery[name][horizon] = [
                {"kind": event["kind"], "delay": delay, "recovered": recovered}
                for event in events
                for delay, recovered in [
                    benchmark.recovery_delay(error, event["end"] - benchmark.TRAIN_END)
                ]
            ]
    return {
        "seed": seed, "selected": asdict(selected), "validation": validation,
        "scores": scores, "recovery": recovery, "c_max_errors": c_max_errors,
        "regions_h20": {
            name: score_regions(forecasts[20], truth, events)
            for name, forecasts in (("tuned FD", predictions), ("original FD", original),
                                    ("clipped ESN", clipped))
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=0,
                        help="first paired seed (default: 0)")
    parser.add_argument("--permutations", type=int, default=100000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fast-tanh", action="store_true",
                        help="verify the default table-based C99 model instead of libm")
    args = parser.parse_args()
    if args.seeds < 1 or args.permutations < 1 or args.seed_start < 0:
        parser.error("--seeds and --permutations must be positive and --seed-start non-negative")
    trials = []
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        trial = evaluate(seed, fast_tanh=args.fast_tanh)
        trials.append(trial)
        print(f"seed={seed:02d} settings={trial['selected']} "
              + " ".join(
                  f"H={h}:FD={trial['scores']['tuned FD'][h]:.4f},"
                  f"clipped_ESN={trial['scores']['clipped ESN'][h]:.4f}"
                  for h in benchmark.HORIZONS), flush=True)

    print("\nH=20 region NRMSE: mean over paired seeds")
    for region in ("clean", "spike_window", "flatline_only", "flatline_recovery", "flatline_window"):
        print(region + ": " + ", ".join(
            f"{model}={np.mean([t['regions_h20'][model][region] for t in trials]):.4f}"
            for model in ("original FD", "tuned FD", "clipped ESN")))
    print("\nTraining-validation H=20 NRMSE: marginal mean over other grid dimensions and seeds")
    for key, choices in (("flatline_damping", DAMPING), ("alpha", ALPHAS),
                         ("gamma", GAMMAS), ("spectral_radius", RADII)):
        for value in choices:
            scores = [row["nrmse"] for trial in trials for row in trial["validation"]
                      if row["settings"][key] == value]
            print(f"{key}={value}: {np.mean(scores):.4f}")
    print("\nSelected settings:", dict(Counter(str(t["selected"]) for t in trials)))
    print("\nHeld-out NRMSE (mean +/- population SD):")
    comparisons = []
    for horizon in benchmark.HORIZONS:
        for model in ("original FD", "tuned FD", "clipped ESN"):
            scores = [t["scores"][model][horizon] for t in trials]
            print(f"H={horizon} {model}: {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
            for kind in ("spike", "flatline"):
                events = [event for trial in trials for event in trial["recovery"][model][horizon]
                          if event["kind"] == kind]
                print(f"  {kind} recovery: {np.mean([e['delay'] for e in events]):.2f}, "
                      f"{sum(e['recovered'] for e in events)}/{len(events)} recovered")
        fd = [t["scores"]["tuned FD"][horizon] for t in trials]
        esn = [t["scores"]["clipped ESN"][horizon] for t in trials]
        comparisons.append({"horizon": horizon, "mean_difference": float(np.mean(np.asarray(fd) - esn)),
                            "p": benchmark.paired_sign_flip(fd, esn, draws=args.permutations)})
    for result, adjusted in zip(comparisons, benchmark.holm_adjust([x["p"] for x in comparisons])):
        result["p_holm"] = float(adjusted)
        print(f"H={result['horizon']} tuned FD minus clipped ESN: "
              f"mean={result['mean_difference']:+.4f}, p={result['p']:.6f}, "
              f"p_holm={result['p_holm']:.6f}")
    print(f"Maximum C/Python difference: "
          f"{max(v for t in trials for v in t['c_max_errors'].values()):.9g}")
    if args.output:
        args.output.write_text(json.dumps({"trials": trials, "comparisons": comparisons,
                                           "permutations": args.permutations,
                                           "fast_tanh": args.fast_tanh}, indent=2) + "\n")


if __name__ == "__main__":
    main()

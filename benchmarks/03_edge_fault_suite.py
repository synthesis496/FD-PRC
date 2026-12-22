#!/usr/bin/env python3
"""Strictly causal synthetic edge-streaming benchmark under four sensor faults.

Run from the repository root:
    python benchmarks/03_edge_fault_suite.py --quick --output /tmp/edge.json

For reproducible single-threaded BLAS execution, set OPENBLAS_NUM_THREADS=1
and OMP_NUM_THREADS=1 before starting Python. Scores are protocol-specific
measurements, not universal or clinical claims. See docs/EDGE_TARGET.md.
"""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experimental.reservoir import ExperimentalReservoir
from fdprc import FDReservoir, FeatureScaler, HealingLayer, RidgeReadout
from fdprc.data import _apply_ufold_mirror_compression, _input_features, mackey_glass


HORIZONS = (1, 5, 10, 20)
FAULTS = ("spike", "flatline", "slow_drift", "blackout")
TRAIN_END = 600
EVALUATION_LENGTH = 300
TOTAL = TRAIN_END + EVALUATION_LENGTH
RECOVERY_ORIGINS = 60
BASELINE = "fdprc_default"
ADVANCED = "fdprc_advance_gated_history"
DRIFT = "fdprc_advance_gated_history_slow_drift"
EQUAL_DOF = "esn_64_real"
MODELS = (
    BASELINE,
    ADVANCED,
    DRIFT,
    "spectral_clock_alpha_0.5",
    "spectral_clock_alpha_1.0",
    "innovation_gate_fdprc",
    EQUAL_DOF,
    "rolling_median_ar",
)


def make_trial(seed):
    """Create one clean training prefix and four independently faulted tests."""
    rng = np.random.default_rng(seed)
    offset = int(rng.integers(1000, 10000))
    truth = mackey_glass(T=offset + TOTAL)[offset:]
    sensor = truth + rng.normal(0.0, 0.02, TOTAL)
    center = float(sensor[:TRAIN_END].mean())
    scale = float(sensor[:TRAIN_END].std())
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("training sensor scale must be finite and positive")
    truth = (truth - center) / scale
    sensor = (sensor - center) / scale
    return truth, sensor


def inject_fault(sensor, kind):
    """Inject exactly one fault wholly inside the held-out evaluation segment."""
    corrupted = sensor.copy()
    start = TRAIN_END + 35
    if kind == "spike":
        end = start + 1
        corrupted[start] += 6.0
    elif kind == "flatline":
        end = start + 25
        corrupted[start:end] = corrupted[start - 1]
    elif kind == "slow_drift":
        end = start + 80
        corrupted[start:end] += np.linspace(0.0, 1.5, end - start, endpoint=True)
    elif kind == "blackout":
        end = start + 30
        corrupted[start:end] = 0.0
    else:
        raise ValueError(f"unknown fault type: {kind}")
    if start < TRAIN_END or end > len(corrupted):
        raise ValueError("fault must be entirely inside evaluation")
    origins = np.zeros(len(corrupted), dtype=bool)
    origins[start:min(end + RECOVERY_ORIGINS, len(corrupted))] = True
    return corrupted, {"start": start, "end": end}, origins


def training_step_threshold(sensor):
    """Calibrate an online step guard using training-prefix differences only."""
    threshold = float(np.quantile(np.abs(np.diff(sensor[:TRAIN_END])), 0.999))
    return max(threshold, 1e-6)


class CausalInnovationGate:
    """Scalar classical gate with parameters calibrated on training data only."""

    @classmethod
    def fit(cls, training):
        differences = np.diff(np.asarray(training, dtype=float))
        median = float(np.median(differences))
        mad = float(np.median(np.abs(differences - median)))
        scale = max(1.4826 * mad, 1e-3)
        threshold = float(np.quantile(np.abs(differences), 0.995))
        k = max(1.0, threshold / scale)
        centered = differences - differences.mean()
        if np.dot(centered, centered) > 1e-12:
            correlation = float(np.dot(centered[:-1], centered[1:])
                                / np.dot(centered, centered))
        else:
            correlation = 0.0
        eta = float(np.clip(1.0 - np.clip(correlation, 0.0, 0.99), 0.01, 0.25))
        return cls(scale, k, eta)

    def __init__(self, scale, k, eta):
        self.scale = float(scale)
        self.k = float(k)
        self.eta = float(eta)

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        accepted = np.empty_like(values)
        reference = float(values[0])
        accepted[0] = reference
        for index in range(1, len(values)):
            innovation = values[index] - reference
            logit = self.k - abs(innovation) / self.scale
            weight = float(np.exp(-np.logaddexp(0.0, -logit)))
            accepted[index] = reference + weight * innovation
            reference += self.eta * (accepted[index] - reference)
        return accepted


class EqualDOFESN:
    """Fixed 64-real-coordinate tanh ESN with deterministic seeded weights."""

    def __init__(self, seed, dimension=64, rho=0.9):
        rng = np.random.default_rng(seed)
        matrix = rng.standard_normal((dimension, dimension))
        radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
        self.weights = matrix * (rho / max(radius, 1e-12))
        self.input_weights = rng.standard_normal(dimension) * 0.3
        self.state = np.zeros(dimension)

    def run(self, values):
        states = np.empty((len(values), len(self.state)), dtype=float)
        for index, value in enumerate(values):
            self.state = np.tanh(self.weights @ self.state
                                 + self.input_weights * value)
            states[index] = self.state
        return states


def make_fd(kind, seed, threshold):
    options = dict(n_qudits=8, d=4, seed=seed, multi_timescale=True,
                   complex_modes=True)
    if kind == BASELINE:
        reservoir = FDReservoir(**options)
    elif kind.startswith("spectral_clock_"):
        alpha = float(kind.rsplit("_", 1)[1])
        reservoir = ExperimentalReservoir(
            **options, spectral_clock=True, clock_k=6,
            clock_alpha=alpha, clock_omega=1.0)
    else:
        reservoir = FDReservoir(**options)
    healer = HealingLayer(reservoir.psi, adaptive=True, warmup=50,
                          flatline_window=3, input_step_threshold=threshold,
                          advance_gated_history=(kind in (ADVANCED, DRIFT)),
                          slow_drift=(kind == DRIFT))
    return reservoir, healer


def reservoir_features(kind, seed, values, threshold):
    """Run causal FD dynamics and build the export-compatible 46 features."""
    reservoir, healer = make_fd(kind, seed, threshold)
    if kind == DRIFT:
        healer.fit_slow_drift(values[:TRAIN_END])
    states = []
    accepted_inputs = np.empty_like(values)
    for index, value in enumerate(values):
        states.append(reservoir.step(float(value), index, heal=healer))
        accepted = reservoir.last_input_value
        accepted_inputs[index] = value if accepted is None else accepted
    states = np.asarray(states, dtype=float)
    folded = _apply_ufold_mirror_compression(states, target_dim=32)
    return np.column_stack((folded, _input_features(accepted_inputs)))


def direct_forecasts(features, truth, train_end):
    """Fit feature scaler and direct horizon readouts on the training prefix."""
    scaler = FeatureScaler().fit(features[:train_end])
    standardized = scaler.transform(features)
    forecasts = {}
    for horizon in HORIZONS:
        readout = RidgeReadout(alpha=1.0).fit(
            standardized[:train_end - horizon],
            truth[horizon:train_end],
        )
        forecasts[horizon] = readout.predict(standardized)
    return forecasts


def rolling_median(values, width=5):
    """Trailing-only median; the current sample is included, future is not."""
    result = np.empty_like(values, dtype=float)
    for index in range(len(values)):
        result[index] = np.median(values[max(0, index - width + 1):index + 1])
    return result


def causal_step_clip(values, threshold):
    """Clip each sample against the preceding accepted sensor value."""
    accepted = np.empty_like(values, dtype=float)
    accepted[0] = values[0]
    for index in range(1, len(values)):
        accepted[index] = np.clip(
            values[index], accepted[index - 1] - threshold,
            accepted[index - 1] + threshold)
    return accepted


def rolling_ar_features(values, lags=20):
    features = np.zeros((len(values), lags), dtype=float)
    for index in range(len(values)):
        recent = values[max(0, index - lags + 1):index + 1][::-1]
        features[index, :len(recent)] = recent
    return features


def all_forecasts(seed, clean_sensor, corrupted_sensor, threshold):
    forecasts = {}
    for kind in (BASELINE, ADVANCED, DRIFT, "spectral_clock_alpha_0.5",
                 "spectral_clock_alpha_1.0"):
        features = reservoir_features(kind, seed, corrupted_sensor, threshold)
        forecasts[kind] = direct_forecasts(features, clean_sensor, TRAIN_END)

    gate = CausalInnovationGate.fit(clean_sensor[:TRAIN_END])
    accepted = gate.transform(corrupted_sensor)
    gated_features = reservoir_features(
        "innovation_gate_fdprc", seed, accepted, threshold)
    forecasts["innovation_gate_fdprc"] = direct_forecasts(
        gated_features, clean_sensor, TRAIN_END)

    clipped = causal_step_clip(corrupted_sensor, threshold)
    esn = EqualDOFESN(seed=seed)
    forecasts[EQUAL_DOF] = direct_forecasts(
        esn.run(clipped), clean_sensor, TRAIN_END)

    smooth = rolling_median(corrupted_sensor)
    ar_features = rolling_ar_features(smooth)
    forecasts["rolling_median_ar"] = direct_forecasts(
        ar_features, clean_sensor, TRAIN_END)
    return forecasts, {"gate_scale": gate.scale, "gate_k": gate.k,
                       "gate_eta": gate.eta}


def score_trial(seed, fault, truth, clean_sensor):
    threshold = training_step_threshold(clean_sensor)
    corrupted, event, origins_mask = inject_fault(clean_sensor, fault)
    forecasts, gate_params = all_forecasts(seed, clean_sensor, corrupted, threshold)
    valid = np.arange(TRAIN_END, TOTAL - max(HORIZONS))
    scores = {}
    for model in MODELS:
        scores[model] = {}
        for horizon in HORIZONS:
            origins = valid[origins_mask[valid]]
            target_indices = origins + horizon
            errors = forecasts[model][horizon][origins] - truth[target_indices]
            nrmse = float(np.sqrt(np.mean(errors ** 2))
                          / np.std(truth[:TRAIN_END], ddof=0))
            scores[model][horizon] = {"nrmse": nrmse, "n_origins": len(origins)}
    return {
        "seed": seed,
        "fault": fault,
        "event": event,
        "training_step_threshold": threshold,
        "gate_parameters": gate_params,
        "scores": scores,
    }


def summarize(trials):
    results = {}
    for fault in FAULTS:
        results[fault] = {}
        for horizon in HORIZONS:
            subset = [trial for trial in trials
                      if trial["fault"] == fault]
            model_means = {
                model: float(np.mean([
                    trial["scores"][model][horizon]["nrmse"] for trial in subset
                ]))
                for model in MODELS
            }
            paired = {}
            for model in MODELS:
                if model in (BASELINE, EQUAL_DOF):
                    continue
                for comparator in (BASELINE, EQUAL_DOF):
                    paired[f"{model}_minus_{comparator}"] = float(np.mean([
                        trial["scores"][model][horizon]["nrmse"]
                        - trial["scores"][comparator][horizon]["nrmse"]
                        for trial in subset
                    ]))
            paired[f"{DRIFT}_minus_{ADVANCED}"] = float(np.mean([
                trial["scores"][DRIFT][horizon]["nrmse"]
                - trial["scores"][ADVANCED][horizon]["nrmse"]
                for trial in subset
            ]))
            results[fault][str(horizon)] = {
                "mean_nrmse": model_means,
                "paired_mean_differences": paired,
            }
    return results


def print_summary(summary):
    print("\nMean per-fault NRMSE (lower is better)")
    print("| Fault | H | FD-PRC | Advanced history | Slow drift | Spectral α=.5 | Spectral α=1 | Innovation gate | Clipped ESN 64-real | Median+AR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fault in FAULTS:
        for horizon in HORIZONS:
            values = summary[fault][str(horizon)]["mean_nrmse"]
            print("| {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                fault, horizon, values[BASELINE], values[ADVANCED], values[DRIFT], values["spectral_clock_alpha_0.5"],
                values["spectral_clock_alpha_1.0"], values["innovation_gate_fdprc"],
                values[EQUAL_DOF], values["rolling_median_ar"]))
    print("\nH=20 paired mean differences (candidate minus comparator; lower is better)")
    print("| Fault | Candidate | vs FD-PRC | vs ESN 64-real |")
    print("|---|---|---:|---:|")
    for fault in FAULTS:
        paired = summary[fault]["20"]["paired_mean_differences"]
        for model in (ADVANCED, DRIFT, "spectral_clock_alpha_0.5", "spectral_clock_alpha_1.0",
                      "innovation_gate_fdprc", "rolling_median_ar"):
            print(f"| {fault} | {model} | "
                  f"{paired[f'{model}_minus_{BASELINE}']:+.4f} | "
                  f"{paired[f'{model}_minus_{EQUAL_DOF}']:+.4f} |")
    print("\nContext: prior seeds 30–59 reported H=20 NRMSE 0.4011 (tuned FD-PRC) "
          "vs 0.3595 (clipped equal-DOF ESN); protocols differ.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=None,
                        help="number of deterministic seeds (default: 30; quick: 3)")
    parser.add_argument("--quick", action="store_true",
                        help="smoke mode; defaults to 3 seeds unless --seeds is supplied")
    parser.add_argument("--output", type=Path,
                        help="optional JSON report path")
    args = parser.parse_args(argv)
    seeds = args.seeds if args.seeds is not None else (3 if args.quick else 30)
    if seeds < 1:
        parser.error("--seeds must be positive")

    trials = []
    for seed in range(seeds):
        truth, clean_sensor = make_trial(seed)
        for fault in FAULTS:
            trial = score_trial(seed, fault, truth, clean_sensor)
            trials.append(trial)
            h20 = trial["scores"][BASELINE][20]["nrmse"]
            esn_h20 = trial["scores"][EQUAL_DOF][20]["nrmse"]
            print(f"seed={seed:02d} fault={fault:10s} "
                  f"H=20 FD={h20:.4f} ESN64={esn_h20:.4f}", flush=True)

    summary = summarize(trials)
    print_summary(summary)
    report = {
        "protocol": {
            "seeds": seeds,
            "seed_values": list(range(seeds)),
            "train_end": TRAIN_END,
            "evaluation_length": EVALUATION_LENGTH,
            "horizons": HORIZONS,
            "faults": FAULTS,
            "recovery_origins": RECOVERY_ORIGINS,
            "nrmse_denominator": "clean training-target population standard deviation",
            "leakage_controls": (
                "normalization, feature scalers, readouts, step guard, and innovation "
                "gate scale/k/eta and drift reference use training prefix only; "
                "all online filters are causal"
            ),
            "prior_h20_context": {
                "fdprc": 0.4011,
                "clipped_equal_dof_esn": 0.3595,
                "seed_range": "30-59",
                "note": "prior protocol; not directly comparable",
            },
        },
        "summary": summary,
        "trials": trials,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nJSON report: {args.output}")


if __name__ == "__main__":
    main()

"""Reproducible, supervised MIT-BIH sensor-corruption benchmark, not clinical advice."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from typing import NamedTuple
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdprc import FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experimental"))
from fig8_autonomous_attractor import StandardESN

FIXTURE = ROOT / "examples" / "mitbih_100_excerpt.npz"
SAMPLE_RATE = 360
BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ?")


class GateTrace(NamedTuple):
    input_gate_history: np.ndarray
    flatline_history: np.ndarray


class CrossRecordModel(NamedTuple):
    seed: int
    scaler: FeatureScaler
    readout: RidgeReadout
    forecast: RidgeReadout
    step_threshold: float


def load_record(offline=False):
    """Load record 100 MLII and beat annotations; use the identical local excerpt offline."""
    if not offline:
        try:
            import wfdb
            record = wfdb.rdrecord("100", pn_dir="mitdb/1.0.0", sampto=10000,
                                   channels=[0])
            annotations = wfdb.rdann("100", "atr", pn_dir="mitdb/1.0.0",
                                     sampto=10000)
        except (ImportError, OSError) as exc:
            warnings.warn(f"PhysioNet unavailable ({exc}); using bundled record 100 excerpt",
                          RuntimeWarning)
        else:
            if record.fs != SAMPLE_RATE or record.units[0] != "mV":
                raise ValueError("unexpected record sampling rate or units")
            beats = np.array([s for s, symbol in zip(annotations.sample, annotations.symbol)
                              if symbol in BEAT_SYMBOLS], dtype=int)
            return record.p_signal[:, 0], beats, "PhysioNet record 100"
    with np.load(FIXTURE, allow_pickle=False) as data:
        mask = np.isin(data["beat_symbols"], list(BEAT_SYMBOLS))
        return data["signal"].copy(), data["beat_samples"][mask], "bundled record 100 excerpt"


def corrupt(clean, beats, train_len, seed=42):
    """Add background noise throughout, and labeled spike/dropout faults only in test."""
    clean = np.asarray(clean, dtype=float)
    beats = np.asarray(beats, dtype=int)
    if clean.ndim != 1 or not np.isfinite(clean).all() or not 100 <= train_len <= len(clean) - 200:
        raise ValueError("finite signal and at least 100 train/200 test samples required")
    test_beats = beats[(beats >= train_len + 30) & (beats < len(clean) - 30)]
    if len(test_beats) < 2:
        raise ValueError("at least two held-out annotated beats are required")
    rng = np.random.default_rng(seed)
    t = np.arange(len(clean)) / SAMPLE_RATE
    observed = clean + rng.normal(0, 0.035, len(clean)) + 0.035 * np.sin(2 * np.pi * 0.3 * t)
    size = len(clean) - train_len
    spike_centers = train_len + (size * np.array([0.10, 0.32, 0.45, 0.62, 0.76, 0.92])).astype(int)
    spike_centers[0] = test_beats[np.argmin(abs(test_beats - spike_centers[0]))]
    dropout_starts = train_len + (size * np.array([0.22, 0.53, 0.85])).astype(int)
    dropout_starts[0] = test_beats[np.argmin(abs(test_beats - dropout_starts[0]))] - 7
    spike_mask = np.zeros(len(clean), dtype=bool)
    dropout_mask = np.zeros(len(clean), dtype=bool)
    for i, center in enumerate(spike_centers):
        indexes = np.arange(center - 1, center + 2)
        observed[indexes] += (1 if i % 2 == 0 else -1) * 2.0 * np.array([0.5, 1, 0.5])
        spike_mask[indexes] = True
    for start in dropout_starts:
        observed[start:start + 15] = 0.0
        dropout_mask[start:start + 15] = True
    if np.any(spike_mask & dropout_mask):
        raise ValueError("fault placement overlaps; use a longer signal")
    return observed, spike_mask, dropout_mask


def _ridge_predict(raw, clean, train_len):
    scaler = FeatureScaler().fit(raw[:train_len])
    features = scaler.transform(raw)
    readout = RidgeReadout(alpha=1.0).fit(features[:train_len], clean[:train_len])
    return readout.predict(features)


def validate_templates(clean, train_len=5000):
    """Compare template candidates using only a split of the training portion."""
    clean = np.asarray(clean, dtype=float)[:train_len]
    split = int(0.56 * len(clean))
    if clean.ndim != 1 or len(clean) < 500 or not np.isfinite(clean).all():
        raise ValueError("validation requires at least 500 finite training samples")
    rng = np.random.default_rng(42)
    observed = (clean + rng.normal(0, 0.035, len(clean))
                + 0.035 * np.sin(np.arange(len(clean)) * 2 * np.pi * 0.3 / SAMPLE_RATE))
    starts = np.arange(split + 60, len(clean) - 20, 35)
    scores = {
        "hold": float(np.sqrt(np.mean([
            (clean[start:start + 15] - observed[start - 1]) ** 2 for start in starts
        ])))
    }
    for context in (16, 32, 64):
        histories = np.lib.stride_tricks.sliding_window_view(observed[:split], context)[:-15]
        futures = np.lib.stride_tricks.sliding_window_view(clean[:split], 15)[context:]
        for neighbors in (1, 5, 20, 50):
            errors = []
            for start in starts:
                history = observed[start - context:start]
                distances = np.sum((histories - history) ** 2, axis=1)
                nearest = np.argsort(distances, kind="stable")[:neighbors]
                prediction = futures[nearest].mean(axis=0)
                errors.extend((clean[start:start + 15] - prediction) ** 2)
            scores[(context, neighbors)] = float(np.sqrt(np.mean(errors)))
    return scores


def _validate_healed_inputs(observed, clean, train_len, flatline_window, damping):
    observed = np.asarray(observed, dtype=float)
    clean = np.asarray(clean, dtype=float)
    if (observed.ndim != 1 or clean.shape != observed.shape
            or not isinstance(train_len, (int, np.integer))
            or not 100 <= train_len < len(observed)
            or not np.isfinite(observed).all()
            or not np.isfinite(clean[:train_len]).all()):
        raise ValueError("signals must match and contain finite training data and observations")
    if (isinstance(flatline_window, (bool, np.bool_))
            or not isinstance(flatline_window, (int, np.integer))
            or flatline_window < 0 or flatline_window == 1):
        raise ValueError("flatline_window must be zero or an integer of at least two")
    if not np.isfinite(damping) or not 0 <= damping <= 1:
        raise ValueError("damping must be finite and in [0, 1]")
    return observed, clean


def calibrate_step_threshold(observed, train_len):
    """Estimate a high normal step size from the observed training portion only."""
    training = np.asarray(observed, dtype=float)[:train_len]
    if training.ndim != 1 or len(training) < 2 or not np.isfinite(training).all():
        raise ValueError("calibration requires at least two finite training observations")
    return float(np.quantile(np.abs(np.diff(training)), 0.999))


def fit_cross_record_model(source_observed, source_reference, seed=42):
    """Fit once using paired source-record samples; no target data is accepted."""
    observed = np.asarray(source_observed, dtype=float)
    reference = np.asarray(source_reference, dtype=float)
    if (observed.ndim != 1 or observed.shape != reference.shape or len(observed) < 100
            or not np.isfinite(observed).all() or not np.isfinite(reference).all()):
        raise ValueError("source observations and reference must be matching finite training data")
    reservoir = FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)
    healer = HealingLayer(reservoir.psi, adaptive=True, warmup=50, flatline_window=3)
    raw = np.empty((len(observed), 46))
    delays = np.zeros(10)
    previous = float(observed[0])
    for i, value in enumerate(observed):
        state = reservoir.step(float(value), i, heal=healer, input_prediction=previous)
        previous = reservoir.last_input_value
        delays[1:] = delays[:-1].copy()
        delays[0] = previous
        first, mirror = state[:48], state[-1:47:-1]
        raw[i, :16] = (0.5 * (first - mirror)).reshape(16, 3).mean(axis=1)
        raw[i, 16:32] = (first * mirror).reshape(16, 3).mean(axis=1)
        raw[i, 32:42] = delays
        raw[i, 42:] = delays[0] * delays[[1, 3, 5, 9]]
    scaler = FeatureScaler().fit(raw)
    features = scaler.transform(raw)
    return CrossRecordModel(
        seed, scaler, RidgeReadout(alpha=1.0).fit(features, reference),
        RidgeReadout(alpha=1.0).fit(features[:-1], reference[1:]),
        calibrate_step_threshold(observed, len(observed)))


def cross_record_predict(model, observed):
    """Run a fresh causal state on a target stream, without target labels or fitting."""
    reservoir = FDReservoir(seed=model.seed, multi_timescale=True, complex_modes=True)
    healer = HealingLayer(reservoir.psi, adaptive=True, warmup=50, flatline_window=3,
                          input_step_threshold=model.step_threshold)
    raw = collect(reservoir, observed, heal=healer, standardize=False,
                  forecaster=(model.scaler, model.forecast), flatline_damping=0.25)
    return model.readout.predict(model.scaler.transform(raw)), GateTrace(
        np.asarray(healer.input_gate_history), np.asarray(healer.flatline_history))


def cross_record_targets(source, beats, offline=False):
    """Load independent records or explicitly labeled transformations of held-out record 100."""
    if not offline:
        try:
            import wfdb
            import requests
        except ImportError as exc:
            warnings.warn(f"WFDB unavailable ({exc}); using shifted record 100 controls",
                          RuntimeWarning)
        else:
            records = []
            try:
                for name in ("101", "103", "105"):
                    record = wfdb.rdrecord(name, pn_dir="mitdb/1.0.0", sampto=10000,
                                           channels=[0])
                    ann = wfdb.rdann(name, "atr", pn_dir="mitdb/1.0.0", sampto=10000)
                    if (record.fs != SAMPLE_RATE or record.units[0] != "mV"
                            or record.sig_name[0] != "MLII"):
                        raise ValueError(f"record {name} has unexpected channel, rate or units")
                    signal = record.p_signal[:, 0]
                    target_beats = np.array([s for s, symbol in zip(ann.sample, ann.symbol)
                                             if symbol in BEAT_SYMBOLS], dtype=int)
                    records.append((f"record {name}", signal, target_beats))
            except (OSError, requests.exceptions.RequestException) as exc:
                warnings.warn(f"PhysioNet unavailable ({exc}); using shifted record 100 controls",
                              RuntimeWarning)
            else:
                return records
    heldout = np.asarray(source, dtype=float)[5000:10000]
    source_beats = np.asarray(beats, dtype=int)
    source_beats = source_beats[(source_beats >= 5000) & (source_beats < 10000)] - 5000
    if len(heldout) != 5000 or len(source_beats) < 2:
        raise ValueError("shifted controls require the complete held-out record 100 excerpt")
    records = []
    for name, shift, gain, offset in (("shift A", 0, 0.8, 0.10),
                                      ("shift B", 500, 1.2, -0.10),
                                      ("shift C", 1000, 1.0, 0.20)):
        base = gain * np.roll(heldout, shift) + offset
        shifted_beats = np.sort((source_beats + shift) % len(heldout))
        records.append((f"synthetic {name} (record 100 held-out)",
                        np.tile(base, 2), np.r_[shifted_beats, shifted_beats + len(heldout)]))
    return records


def run_cross_record_benchmark(source, source_beats, offline=False, seed=42):
    """Evaluate frozen record-100 readouts on independent records or labeled controls."""
    source_observed, _, _ = corrupt(source, source_beats, 5000, seed)
    model = fit_cross_record_model(source_observed[:5000], source[:5000], seed)
    results = []
    for name, target, beats in cross_record_targets(source, source_beats, offline=offline):
        observed, spikes, dropouts = corrupt(target, beats, 1000, seed)
        prediction, trace = cross_record_predict(model, observed)
        scores = gate_scores(trace.input_gate_history >= 0.5, spikes, dropouts, beats, 1000)
        error = prediction[1000:] - target[1000:]
        results.append({"name": name, "rmse": float(np.sqrt(np.mean(error**2))),
                        "input_rmse": float(np.sqrt(np.mean(
                            (observed[1000:] - target[1000:])**2))),
                        "flatline_rmse": float(np.sqrt(np.mean(
                            (prediction[dropouts] - target[dropouts])**2))),
                        "gate_scores": scores})
    return model, results


def shared_healed_predict(observed, clean, train_len, seed, flatline_window, damping=0.25,
                          calibrate_gate=False):
    """Run one reservoir with training-only nearest-history flatline recovery."""
    observed, clean = _validate_healed_inputs(
        observed, clean, train_len, flatline_window, damping)
    reservoir = FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=50,
                           flatline_window=flatline_window)
    raw = np.empty((len(observed), 46))
    forecasts = np.empty(len(observed))
    delays = np.zeros(10)
    run_forecast = float(observed[0])
    template = None
    histories = np.lib.stride_tricks.sliding_window_view(observed[:train_len], 64)
    histories = histories[:max(0, train_len - 32 - 64 + 1)]
    futures = np.lib.stride_tricks.sliding_window_view(clean[:train_len], 32)[64:]

    def step(index, forecast):
        nonlocal run_forecast, template
        value = float(observed[index])
        if (healing._flatline_anchor is None
                or abs(value - healing._flatline_anchor) > healing.flatline_tolerance):
            run_forecast = forecast
            template = None
        elif (flatline_window and healing._flatline_count + 1 >= flatline_window
              and healing._input_observations >= healing.warmup):
            forecast = damping * forecast + (1.0 - damping) * run_forecast
            run_start = index - healing._flatline_count
            if (healing._flatline_count + 1 == flatline_window and index >= train_len
                    and run_start >= 64 and len(histories) >= 20):
                history = raw[run_start - 64:run_start, 32]
                distances = np.sum((histories - history) ** 2, axis=1)
                nearest = np.argsort(distances, kind="stable")[:20]
                template = futures[nearest].mean(axis=0)
            horizon = index - run_start
            if template is not None and horizon < len(template):
                forecast = template[horizon]
        else:
            template = None
        forecasts[index] = forecast
        state = reservoir.step(value, index, heal=healing,
                               input_prediction=forecast)
        delays[1:] = delays[:-1].copy()
        delays[0] = reservoir.last_input_value
        first, mirror = state[:48], state[-1:47:-1]
        raw[index, :16] = (0.5 * (first - mirror)).reshape(16, 3).mean(axis=1)
        raw[index, 16:32] = (first * mirror).reshape(16, 3).mean(axis=1)
        raw[index, 32:42] = delays
        raw[index, 42:] = delays[0] * delays[[1, 3, 5, 9]]

    previous = float(observed[0])
    for i in range(train_len):
        step(i, previous)
        previous = reservoir.last_input_value
    if calibrate_gate:
        healing.input_step_threshold = calibrate_step_threshold(observed, train_len)
    scaler = FeatureScaler().fit(raw[:train_len])
    training = scaler.transform(raw[:train_len])
    forecast_readout = RidgeReadout(alpha=1.0).fit(training[:-1], clean[1:train_len])
    readout = RidgeReadout(alpha=1.0).fit(training, clean[:train_len])
    forecast = float(forecast_readout.predict(training[-1:])[0])
    for i in range(train_len, len(observed)):
        step(i, forecast)
        features = np.tanh(np.clip((raw[i] - scaler.mean) / scaler.std, -5.0, 5.0))
        forecast = float(features @ forecast_readout.w + forecast_readout.bias)
    prediction = readout.predict(scaler.transform(raw))
    mask = np.asarray(healing.flatline_history, dtype=bool)
    mask[:train_len] = False
    prediction[mask] = forecasts[mask]
    trace = GateTrace(np.asarray(healing.input_gate_history), np.asarray(healing.flatline_history))
    return prediction, trace, raw, forecasts


def compiled_healed_predict(observed, clean, train_len, seed, flatline_window, damping=0.25,
                            calibrate_gate=False):
    """Compiled equivalent of the benchmark's fixed complex FD/healing configuration."""
    from _mitbih_numba import healed_segment

    observed, clean = _validate_healed_inputs(
        observed, clean, train_len, flatline_window, damping)
    reservoir = FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=50,
                           flatline_window=flatline_window)
    _, pole, gain = reservoir._multiscale_kinetics(0.1)
    n = len(observed)
    raw = np.empty((n, 46))
    forecasts = np.empty(n)
    gates = np.empty(n)
    flatlines = np.empty(n, dtype=np.bool_)
    psi = reservoir.psi.copy()
    psi_ref = healing.psi_ref.copy()
    z_history = np.zeros(n)
    stats = np.zeros(16)
    stats[12] = observed[0]
    delays = np.zeros(10)

    def run(start, stop, mean, scale, weights, bias, step_threshold):
        healed_segment(observed, start, stop, train_len, flatline_window, psi,
                       reservoir._reference, psi_ref, pole, reservoir.w_in,
                       reservoir._quadratic_input_weights, gain, z_history, stats,
                       delays, raw, forecasts, gates, flatlines, mean, scale, weights, bias,
                       damping, clean[:train_len], template, step_threshold)

    zeros, ones = np.zeros(46), np.ones(46)
    template = np.zeros(32)
    run(0, train_len, zeros, ones, zeros, 0.0, 0.0)
    scaler = FeatureScaler().fit(raw[:train_len])
    training = scaler.transform(raw[:train_len])
    forecast_readout = RidgeReadout(alpha=1.0).fit(training[:-1], clean[1:train_len])
    readout = RidgeReadout(alpha=1.0).fit(training, clean[:train_len])
    stats[12] = float(forecast_readout.predict(training[-1:])[0])
    step_threshold = calibrate_step_threshold(observed, train_len) if calibrate_gate else 0.0
    run(train_len, n, scaler.mean, scaler.std, forecast_readout.w, forecast_readout.bias,
        step_threshold)
    prediction = readout.predict(scaler.transform(raw))
    mask = flatlines.copy()
    mask[:train_len] = False
    prediction[mask] = forecasts[mask]
    return prediction, GateTrace(gates, flatlines), raw, forecasts


def gate_scores(gate, spikes, dropouts, beats, train_len, radius=18):
    """Sample-level spike precision/recall and beat-level false-alarm rate."""
    gate = np.asarray(gate, dtype=bool)
    heldout = np.arange(len(gate)) >= train_len
    tp = int(np.sum(gate & spikes & heldout))
    flagged = int(np.sum(gate & heldout))
    spike_count = int(np.sum(spikes & heldout))
    eligible = flagged_beats = 0
    for beat in beats:
        lo, hi = max(train_len, beat - radius), min(len(gate), beat + radius + 1)
        if beat < train_len or lo >= hi or np.any(spikes[lo:hi] | dropouts[lo:hi]):
            continue
        eligible += 1
        flagged_beats += int(np.any(gate[lo:hi]))
    return {"precision": tp / flagged if flagged else 0.0,
            "recall": tp / spike_count if spike_count else 0.0,
            "tp": tp, "flagged": flagged, "spike_samples": spike_count,
            "beat_false_alarms": flagged_beats, "eligible_beats": eligible}


def run_benchmark(clean, beats, train_len=5000, seed=42, backend="python",
                  calibrate_gate=True):
    """Fit on paired training samples; use causal features and frozen readouts in test."""
    if backend not in ("python", "numba"):
        raise ValueError("backend must be 'python' or 'numba'")
    clean = np.asarray(clean, dtype=float)
    observed, spikes, dropouts = corrupt(clean, beats, train_len, seed)
    predictions, timings = {}, {}
    def make_fd():
        return FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)

    models = (("FD + healing + template", make_fd, 3),
              ("FD + healing (spike only)", make_fd, 0),
              ("FD without healing", make_fd, None),
              ("ESN", lambda: StandardESN(dim=32, seed=seed), None))
    gate = flatlines = accepted_inputs = applied_forecasts = None
    for name, make_reservoir, flatline_window in models:
        start = perf_counter()
        if flatline_window is not None:
            healed = compiled_healed_predict if backend == "numba" else shared_healed_predict
            prediction, healing, raw, forecasts = healed(
                observed, clean, train_len, seed, flatline_window, calibrate_gate=calibrate_gate)
        elif name == "ESN" and backend == "numba":
            from _mitbih_numba import esn_features
            reservoir = make_reservoir()
            raw = esn_features(observed, reservoir.weights, reservoir.input_weights)
            prediction = _ridge_predict(raw, clean, train_len)
        else:
            raw = collect(make_reservoir(), observed, standardize=False)
            prediction = _ridge_predict(raw, clean, train_len)
        if raw.shape[1] != 46:
            raise ValueError(f"{name} produced {raw.shape[1]} features, expected 46")
        predictions[name] = prediction
        timings[name] = 1000 * (perf_counter() - start)
        if name == "FD + healing + template":
            gate = np.asarray(healing.input_gate_history) >= 0.5
            flatlines = np.asarray(healing.flatline_history)
            accepted_inputs = raw[:, -14]
            applied_forecasts = forecasts

    start = perf_counter()
    delays = np.zeros((len(clean), 10))
    for lag in range(10):
        delays[lag:, lag] = observed[:len(clean) - lag]
    predictions["Causal 10-tap ridge"] = _ridge_predict(delays, clean, train_len)
    timings["Causal 10-tap ridge"] = 1000 * (perf_counter() - start)
    start = perf_counter()
    predictions["Corrupted input"] = observed.copy()
    timings["Corrupted input"] = 1000 * (perf_counter() - start)

    truth = clean[train_len:]
    input_mse = np.mean((observed[train_len:] - truth) ** 2)
    metrics = {}
    for name, prediction in predictions.items():
        mse = np.mean((prediction[train_len:] - truth) ** 2)
        dropout_rmse = np.sqrt(np.mean((prediction[dropouts] - clean[dropouts]) ** 2))
        metrics[name] = {"rmse": float(np.sqrt(mse)),
                         "snr_gain": float(10 * np.log10(input_mse / mse)),
                         "dropout_rmse": float(dropout_rmse),
                         "runtime_ms": timings[name]}
    return {"clean": clean, "observed": observed, "beats": beats, "spikes": spikes,
            "dropouts": dropouts, "gate": gate, "flatlines": flatlines,
            "accepted_inputs": accepted_inputs, "forecasts": applied_forecasts,
            "predictions": predictions,
            "metrics": metrics, "gate_scores": gate_scores(gate, spikes, dropouts, beats, train_len),
            "spike_gate_scores": gate_scores(gate & ~flatlines, spikes, dropouts, beats, train_len),
            "step_threshold": calibrate_step_threshold(observed, train_len) if calibrate_gate else 0.0,
            "train_len": train_len, "backend": backend}


def print_results(result, source):
    print(f"MIT-BIH {source}; MLII, 360 Hz; {result['backend']} backend; train={result['train_len']}, "
          f"test={len(result['clean']) - result['train_len']}")
    print(f"{'Model':24} {'RMSE mV':>9} {'SNR gain dB':>12} {'Dropout RMSE':>13} {'Time ms':>10}")
    for name, score in result["metrics"].items():
        print(f"{name:24} {score['rmse']:9.4f} {score['snr_gain']:12.2f} "
              f"{score['dropout_rmse']:13.4f} {score['runtime_ms']:10.1f}")
    scores = result["gate_scores"]
    print(f"Input gate, spike samples: precision={scores['precision']:.3f} "
          f"({scores['tp']}/{scores['flagged']} flagged), recall={scores['recall']:.3f} "
          f"({scores['tp']}/{scores['spike_samples']} spike samples).")
    scores = result["spike_gate_scores"]
    print(f"Innovation gate excluding flatline detections: precision={scores['precision']:.3f} "
          f"({scores['tp']}/{scores['flagged']} flagged), recall={scores['recall']:.3f}; "
          f"training-calibrated step threshold={result['step_threshold']:.5f} mV.")
    print(f"Uncorrupted annotated beats with an innovation gate event within ±18 samples: "
          f"{scores['beat_false_alarms']}/{scores['eligible_beats']}.")
    flatlines = result["flatlines"]
    heldout = np.arange(len(flatlines)) >= result["train_len"]
    print(f"Flatline detector: {np.sum(flatlines & result['dropouts'])}/"
          f"{np.sum(result['dropouts'])} dropout samples; "
          f"{np.sum(flatlines & ~result['dropouts'] & heldout)} other test samples flagged.")
    starts = np.flatnonzero(result["dropouts"] & ~np.r_[False, result["dropouts"][:-1]])
    for start in starts:
        sl = slice(start, start + 15)
        error = np.sqrt(np.mean((result["predictions"]["FD + healing + template"][sl]
                                 - result["clean"][sl]) ** 2))
        beat = np.any((result["beats"] >= start) & (result["beats"] < start + 15))
        print(f"  Flatline at sample {start}: FD + healing + template RMSE={error:.4f} mV"
              f"{' (annotated beat)' if beat else ''}")
    print("Runtime includes model setup, feature extraction, readout fitting and inference; "
          "excludes data loading, fault injection, scoring and plotting"
          + (" and JIT compilation." if result["backend"] == "numba" else "."))


def save_figure(result, path):
    clean, observed = result["clean"], result["observed"]
    spike = np.flatnonzero(result["spikes"])[1]
    dropout = np.flatnonzero(result["dropouts"])[0]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), constrained_layout=True)
    for ax, center, title in zip(axes[:2], (spike, dropout),
                                 ("Injected motion spike at annotated heartbeat",
                                  "15-sample flatline at annotated heartbeat")):
        index = np.arange(max(result["train_len"], center - 100), min(len(clean), center + 140))
        seconds = index / SAMPLE_RATE
        ax.plot(seconds, observed[index], color="#a8b1bd", lw=1, label="Corrupted input")
        ax.plot(seconds, clean[index], color="#192d46", lw=1.4, label="Patient reference")
        ax.plot(seconds, result["predictions"]["FD + healing + template"][index],
                color="#d1492f", lw=1.1, label="FD + healing + template")
        ax.fill_between(seconds, 0, 1, where=result["gate"][index],
                        transform=ax.get_xaxis_transform(), color="#e5a700", alpha=0.2,
                        label="Input gate ≥ 0.5")
        ax.set(title=title, ylabel="MLII (mV)")
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=4, fontsize=8, loc="upper right")
    axes[1].set_xlabel("Time from record start (s)")
    names = list(result["metrics"])
    values = [result["metrics"][name]["rmse"] for name in names]
    axes[2].barh(names[::-1], values[::-1],
                 color=["#a8b1bd", "#7d91a9", "#6f9c95", "#4786b6", "#cf8d70", "#d1492f"])
    axes[2].set(xlabel="Held-out RMSE (mV; lower is better)",
                title="Record 100: supervised same-record training, held-out faults")
    axes[2].grid(axis="x", alpha=0.2)
    fig.suptitle("MIT-BIH ECG: injected sensor faults (single record, seed 42)", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use the bundled PhysioNet excerpt")
    parser.add_argument("--backend", choices=("python", "numba"), default="python",
                        help="execution backend; numba requires the accelerated extra")
    parser.add_argument("--legacy-gate", action="store_true",
                        help="disable the training-calibrated step-change guard")
    parser.add_argument("--cross-record", action="store_true",
                        help="train on record 100 and evaluate frozen readouts on other records")
    parser.add_argument("--validate-templates", action="store_true",
                        help="run the training-only template validation instead of the benchmark")
    args = parser.parse_args()
    if args.cross_record and (args.backend != "python" or args.legacy_gate
                              or args.validate_templates):
        parser.error("--cross-record uses the Python backend and calibrated gate without templates")
    clean, beats, source = load_record(offline=args.offline)
    if args.cross_record:
        model, results = run_cross_record_benchmark(clean, beats, offline=args.offline)
        print(f"Source: {source}, first 5,000 samples; fixed step threshold "
              f"{model.step_threshold:.6f} mV.")
        print("Target: first 1,000 samples warmup, remaining samples scored; "
              "no target fitting or target labels in inference; no template repair.")
        for result in results:
            scores = result["gate_scores"]
            print(f"{result['name']}: RMSE={result['rmse']:.5f} mV; "
                  f"input RMSE={result['input_rmse']:.5f} mV; "
                  f"flatline RMSE={result['flatline_rmse']:.5f} mV; "
                  f"spike precision={scores['tp']}/{scores['flagged']}, "
                  f"recall={scores['tp']}/{scores['spike_samples']}")
        return
    if args.validate_templates:
        for candidate, score in validate_templates(clean).items():
            print(f"{str(candidate):>12}: RMSE {score:.4f} mV")
        return
    if args.backend == "numba":
        from _mitbih_numba import esn_features
        probe = np.linspace(-0.2, 0.2, 160)
        start = perf_counter()
        compiled_healed_predict(probe, probe, 100, 42, 3)
        fd_startup = 1000 * (perf_counter() - start)
        start = perf_counter()
        reservoir = StandardESN(dim=32, seed=42)
        esn_features(probe, reservoir.weights, reservoir.input_weights)
        esn_startup = 1000 * (perf_counter() - start)
        print(f"Numba first-call JIT/cache loading plus probe setup: FD {fd_startup:.1f} ms; "
              f"ESN {esn_startup:.1f} ms (excluded from table; includes cache if present).")
    result = run_benchmark(clean, beats, backend=args.backend,
                           calibrate_gate=not args.legacy_gate)
    print_results(result, source)
    output = ROOT / "docs" / "figures" / "fig12_mitbih_real_ecg.svg"
    save_figure(result, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

"""Reproducible, supervised MIT-BIH sensor-corruption benchmark, not clinical advice."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdprc import FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect
from fdprc.data import _apply_ufold_mirror_compression, _input_features

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fig8_autonomous_attractor import StandardESN

FIXTURE = ROOT / "examples" / "mitbih_100_excerpt.npz"
SAMPLE_RATE = 360
BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ?")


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


class ForecastHealing(HealingLayer):
    """Forecast from accepted inputs and hold the forecast made at a flatline's start."""

    def __init__(self, initial_psi, forecaster, scaler, readout, flatline_window):
        super().__init__(initial_psi, adaptive=True, warmup=50,
                         flatline_window=flatline_window)
        self.forecaster = forecaster
        self.scaler = scaler
        self.readout = readout
        self.forecast_inputs = []
        self.next_forecast = None
        self.run_forecast = None

    def prepare_input(self, value, t_idx, prediction=None):
        if prediction is not None:
            raise ValueError("ForecastHealing generates its own predictions")
        prediction = value if self.next_forecast is None else self.next_forecast
        if (self._flatline_anchor is None
                or abs(value - self._flatline_anchor) > self.flatline_tolerance):
            self.run_forecast = prediction
        elif self.flatline_window and self._flatline_count + 1 >= self.flatline_window:
            prediction = self.run_forecast
        accepted = super().prepare_input(value, t_idx, prediction)
        state = self.forecaster.step(accepted, t_idx)
        self.forecast_inputs.append(accepted)
        inputs = np.asarray(self.forecast_inputs[-10:])
        folded = _apply_ufold_mirror_compression(state.reshape(1, -1))
        raw = np.column_stack((folded, _input_features(inputs)[-1:]))
        features = self.scaler.transform(raw)
        self.next_forecast = float(self.readout.predict(features)[0])
        return accepted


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


def run_benchmark(clean, beats, train_len=5000, seed=42):
    """Fit on paired training samples; use causal features and frozen readouts in test."""
    clean = np.asarray(clean, dtype=float)
    observed, spikes, dropouts = corrupt(clean, beats, train_len, seed)
    predictions, timings = {}, {}
    def make_fd():
        return FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)

    models = (("FD + healing", make_fd, 3),
              ("FD + healing (spike only)", make_fd, 0),
              ("FD without healing", make_fd, None),
              ("ESN", lambda: StandardESN(dim=32, seed=seed), None))
    gate = flatlines = accepted_inputs = None
    for name, make_reservoir, flatline_window in models:
        start = perf_counter()
        reservoir = make_reservoir()
        if flatline_window is not None:
            forecast_reservoir = make_fd()
            forecast_raw = collect(forecast_reservoir, observed[:train_len], standardize=False)
            forecast_scaler = FeatureScaler().fit(forecast_raw[:train_len - 1])
            forecast_features = forecast_scaler.transform(forecast_raw)
            forecast_readout = RidgeReadout(alpha=1.0).fit(
                forecast_features[:train_len - 1], clean[1:train_len])
            healing = ForecastHealing(reservoir.psi, make_fd(), forecast_scaler,
                                      forecast_readout, flatline_window)
            raw = collect(reservoir, observed, heal=healing, standardize=False)
        else:
            raw = collect(reservoir, observed, standardize=False)
        if raw.shape[1] != 46:
            raise ValueError(f"{name} produced {raw.shape[1]} features, expected 46")
        predictions[name] = _ridge_predict(raw, clean, train_len)
        timings[name] = 1000 * (perf_counter() - start)
        if name == "FD + healing":
            gate = np.asarray(healing.input_gate_history) >= 0.5
            flatlines = np.asarray(healing.flatline_history)
            accepted_inputs = raw[:, -14]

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
            "accepted_inputs": accepted_inputs, "predictions": predictions,
            "metrics": metrics, "gate_scores": gate_scores(gate, spikes, dropouts, beats, train_len),
            "train_len": train_len}


def print_results(result, source):
    print(f"MIT-BIH {source}; MLII, 360 Hz, train={result['train_len']}, "
          f"test={len(result['clean']) - result['train_len']}")
    print(f"{'Model':24} {'RMSE mV':>9} {'SNR gain dB':>12} {'Dropout RMSE':>13} {'Time ms':>10}")
    for name, score in result["metrics"].items():
        print(f"{name:24} {score['rmse']:9.4f} {score['snr_gain']:12.2f} "
              f"{score['dropout_rmse']:13.4f} {score['runtime_ms']:10.1f}")
    scores = result["gate_scores"]
    print(f"Input gate, spike samples: precision={scores['precision']:.3f} "
          f"({scores['tp']}/{scores['flagged']} flagged), recall={scores['recall']:.3f} "
          f"({scores['tp']}/{scores['spike_samples']} spike samples).")
    print(f"Uncorrupted annotated beats with a gate event within ±18 samples: "
          f"{scores['beat_false_alarms']}/{scores['eligible_beats']}.")
    flatlines = result["flatlines"]
    heldout = np.arange(len(flatlines)) >= result["train_len"]
    print(f"Flatline detector: {np.sum(flatlines & result['dropouts'])}/"
          f"{np.sum(result['dropouts'])} dropout samples; "
          f"{np.sum(flatlines & ~result['dropouts'] & heldout)} other test samples flagged.")
    starts = np.flatnonzero(result["dropouts"] & ~np.r_[False, result["dropouts"][:-1]])
    for start in starts:
        sl = slice(start, start + 15)
        error = np.sqrt(np.mean((result["predictions"]["FD + healing"][sl]
                                 - result["clean"][sl]) ** 2))
        beat = np.any((result["beats"] >= start) & (result["beats"] < start + 15))
        print(f"  Flatline at sample {start}: FD + healing RMSE={error:.4f} mV"
              f"{' (annotated beat)' if beat else ''}")
    print("Runtime includes model setup, feature extraction, readout fitting and inference; "
          "excludes data loading, fault injection, scoring and plotting.")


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
        ax.plot(seconds, result["predictions"]["FD + healing"][index],
                color="#d1492f", lw=1.1, label="FD + healing")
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
    args = parser.parse_args()
    clean, beats, source = load_record(offline=args.offline)
    result = run_benchmark(clean, beats)
    print_results(result, source)
    output = ROOT / "docs" / "figures" / "fig12_mitbih_real_ecg.svg"
    save_figure(result, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

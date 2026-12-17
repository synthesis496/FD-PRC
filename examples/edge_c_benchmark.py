"""Export and benchmark a train-only ECG FD pipeline on the host CPU."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np

from fdprc import CRunner, FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect, export_to_c

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "scripts"))
from mitbih_benchmark import corrupt, load_record
from fig8_autonomous_attractor import StandardESN


def run(output_dir):
    clean, beats, _ = load_record(offline=True)
    observed, _, dropouts = corrupt(clean, beats, 5000)
    observed = observed.astype(np.float32)
    reservoir = FDReservoir(seed=42, multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=50, flatline_window=3)
    raw_train = collect(deepcopy(reservoir), observed[:5000], heal=deepcopy(healing),
                        standardize=False)
    scaler = FeatureScaler().fit(raw_train)
    readout = RidgeReadout(alpha=1.0).fit(scaler.transform(raw_train), clean[:5000])
    # One-step-ahead forecaster: row t predicts clean[t+1]. Refit on its own closed-loop features.
    forecast = RidgeReadout(alpha=1.0).fit(scaler.transform(raw_train)[:-1], clean[1:5000])
    forecast_raw = raw_train
    for _ in range(2):
        forecast_raw = collect(deepcopy(reservoir), observed[:5000], heal=deepcopy(healing),
                               standardize=False, forecaster=(scaler, forecast),
                               flatline_damping=0.25)
        forecast = RidgeReadout(alpha=1.0).fit(scaler.transform(forecast_raw)[:-1], clean[1:5000])
    forecast_readout = RidgeReadout(alpha=1.0).fit(scaler.transform(forecast_raw), clean[:5000])
    damped = {"forecaster": (scaler, forecast), "flatline_damping": 0.25}
    variants = {
        "local extrapolation, exact tanh": (readout, {}, {"fast_tanh": False}),
        "ridge forecast, exact tanh": (forecast_readout, {"forecaster": (scaler, forecast)},
                                       {"forecast_readout": forecast, "fast_tanh": False}),
        "ridge forecast + flatline damping, exact tanh": (
            forecast_readout, damped,
            {"forecast_readout": forecast, "flatline_damping": 0.25, "fast_tanh": False}),
        "ridge forecast + flatline damping, table tanh": (
            forecast_readout, damped,
            {"forecast_readout": forecast, "flatline_damping": 0.25}),
    }
    for name, (variant_readout, options, export_options) in variants.items():
        print(f"== {name} ==")
        export_to_c(reservoir, healing, scaler, variant_readout, output_dir,
                    **export_options)
        runner = CRunner(output_dir, native=True)
        start = perf_counter()
        python_raw = collect(deepcopy(reservoir), observed, heal=deepcopy(healing),
                             standardize=False, **options)
        python_prediction = variant_readout.predict(scaler.transform(python_raw))
        python_ms = 1000*(perf_counter() - start)
        runner.process(observed[:1])
        c_times = []
        for _ in range(7):
            runner.reset()
            start = perf_counter()
            c_prediction = runner.process(observed)
            c_times.append(1000*(perf_counter() - start))
        c_ms = float(np.median(c_times))
        max_difference = float(np.max(np.abs(c_prediction - python_prediction)))
        heldout_rmse = float(np.sqrt(np.mean((c_prediction[5000:] - clean[5000:])**2)))
        print(f"FDPRCState: {runner.state_size} bytes ({runner.state_size/1024:.2f} KiB)")
        print(f"Host shared-library file: {runner.library_path.stat().st_size/1024:.2f} KiB")
        print(f"10,000-sample inference (median of 7): C {c_ms:.3f} ms ({c_ms/10:.3f} us/sample); "
              f"Python {python_ms:.3f} ms")
        print(f"Maximum absolute C/Python difference: {max_difference:.9g}")
        print(f"Held-out RMSE: {heldout_rmse:.5f} mV")
        print(f"Flatline RMSE: {np.sqrt(np.mean((c_prediction[dropouts]-clean[dropouts])**2)):.5f} mV")
        if max_difference >= 1e-4:
            raise RuntimeError("C/Python equivalence threshold not met")
        if runner.state_size >= 10 * 1024:
            raise RuntimeError("state exceeds 10 KiB")
    try:
        from _mitbih_numba import esn_features
    except ImportError:
        print("Numba unavailable; ESN inference comparison skipped.")
    else:
        esn = StandardESN(dim=32, seed=42)
        esn_features(observed[:1], esn.weights, esn.input_weights)
        esn_train = esn_features(observed[:5000], esn.weights, esn.input_weights)
        esn_scaler = FeatureScaler().fit(esn_train)
        esn_readout = RidgeReadout(alpha=1.0).fit(esn_scaler.transform(esn_train), clean[:5000])
        esn_times = []
        for _ in range(7):
            start = perf_counter()
            esn_raw = esn_features(observed, esn.weights, esn.input_weights)
            esn_prediction = esn_readout.predict(esn_scaler.transform(esn_raw))
            esn_times.append(1000*(perf_counter()-start))
        esn_ms = float(np.median(esn_times))
        print(f"Numba ESN inference (warmed, median of 7): {esn_ms:.3f} ms; held-out RMSE "
              f"{np.sqrt(np.mean((esn_prediction[5000:]-clean[5000:])**2)):.5f} mV; "
              f"flatline RMSE {np.sqrt(np.mean((esn_prediction[dropouts]-clean[dropouts])**2)):.5f} mV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", help="retain generated C source and header in this directory")
    args = parser.parse_args()
    if args.output_dir:
        run(args.output_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="fdprc-edge-") as directory:
            run(directory)


if __name__ == "__main__":
    main()

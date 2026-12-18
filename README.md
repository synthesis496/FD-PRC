# Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)

[![CI](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml/badge.svg)](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24509031-blue)](https://doi.org/10.5281/zenodo.24509031)

FD-PRC is a numerical reservoir-computing framework centered on complex
multi-timescale memory and adaptive anomaly-gated healing. A supported
configuration can be exported as a standalone C99 streaming model. The
simulations are not evidence of a physical device or clinical utility.

## Executive Summary

| Core strength | Proven benchmark |
|---|---|
| **2x Memory Capacity** | Complex multi-timescale reservoir achieves **18.494/5.226 linear/quadratic capacity** vs **9.724/3.480** for an equal-DOF 64-state ESN. |
| **Self-Healing Fault Tolerance** | Anomaly-gated healing + step guard outperforms a clipped equal-DOF ESN at short-to-medium horizons (**H=5, H=10**) under spikes and 25-step flatlines. |
| **Ultra-Fast C99 Edge Engine** | Zero-allocation C99 export runs 10,000 samples in **5.120 ms** (**2.2x faster** than an equal-DOF Numba ESN at 11.703 ms), using **~1.33 KiB state RAM** and **20 KiB ROM**, matching Python within **2.97e-8**. |

These are bounded, host- or seed-specific results, not general guarantees.
See [RESULTS.md](RESULTS.md) for protocols and caveats.

## Quickstart

Install and train the core pipeline:

Requires Python 3.10+:

```bash
python -m pip install -e .
```

```python
from fdprc import FDReservoir, HealingLayer, RidgeReadout, collect, rmse, sine_signal

signal = sine_signal(T=2000, noise=0.05, seed=0)
split = int(0.7 * len(signal))
reservoir = FDReservoir(seed=42, multi_timescale=True, complex_modes=True)
healing = HealingLayer(reservoir.psi, adaptive=True)
features = collect(reservoir, signal, heal=healing, train_len=split - 1)
readout = RidgeReadout().fit(features[:split - 1], signal[1:split])
predictions = readout.predict(features[split:-1])
print(rmse(signal[split + 1:], predictions))
```

Feature row `t` predicts signal `t+1`. Pass `train_len` or a fitted
`FeatureScaler` to avoid using test statistics; the legacy default scales
using the entire stream. Adaptive healing screens inputs before the state
update, using a supplied one-step forecast or local extrapolation. Optional
flatline detection is heuristic and cannot distinguish an outage from a
genuinely constant signal.

Legacy reservoir modes and readouts remain available for existing users, but
only the specific configuration described below supports C99 export.

## C99-Exportable Pipeline

The exporter supports a **fresh** 32-component complex multi-timescale
`FDReservoir` without limit-cycle feedback, a fresh adaptive `HealingLayer`,
and a fitted 46-feature `FeatureScaler` and scalar `RidgeReadout`. Train and
fit features on training data only:

```python
from copy import deepcopy
import numpy as np
from fdprc import FDReservoir, HealingLayer, FeatureScaler, RidgeReadout, collect, export_to_c, CRunner

# x_train and y_train are paired training samples; use float32 inputs at inference.
x_train = np.asarray(x_train, dtype=np.float32)
step_threshold = np.quantile(np.abs(np.diff(x_train.astype(float))), 0.999)
fd = FDReservoir(multi_timescale=True, complex_modes=True)
healer = HealingLayer(fd.psi, adaptive=True, flatline_window=3,
                      input_step_threshold=step_threshold)
features = collect(deepcopy(fd), x_train, heal=deepcopy(healer), standardize=False)
scaler = FeatureScaler().fit(features)
readout = RidgeReadout().fit(scaler.transform(features), y_train)
export_to_c(fd, healer, scaler, readout, "model")
runner = CRunner("model")  # Requires host GCC or Clang.
prediction = runner.step(0.1)
```

The default healer uses local input extrapolation. A fitted one-step-ahead
`forecast_readout` sharing the scaler can instead be exported; train it with
closed-loop features using `collect(..., forecaster=(scaler, forecast))`.
`flatline_damping` requires that forecaster and must match training. The
feature `tanh` uses a lookup table by default; `fast_tanh=False` uses libm.
External forecasts and experimental models are not exported.

On one host, the optimized guarded C99 model took 5.120 ms per 10,000 samples
versus 11.703 ms for a 64-real-state Numba ESN without healing. These are
host-specific inference measurements, not MCU timings. The faster lookup
adds approximately 20 KiB of read-only coefficients; target placement and
flash/RAM use must be measured.

For embedded use, compile `model/fdprc_model.c` as C99 with the math library,
allocate `FDPRCState`, call `fdprc_init(&state)` once and `fdprc_step(&state,
sample)` per input. The engine does not allocate memory and returns NaN for
nonfinite inputs or invalid healed states. Input/output are `float`; state
and arithmetic are `double`. Measure speed, RAM and flash on the target.

## Repository

* `src/fdprc/` — core reservoir, healing, readout, data and C99 exporter.
* `examples/` and `scripts/` — examples and reproducible benchmarks.
* [`benchmarks/`](benchmarks/README.md) — paired multi-horizon fault recovery.
* [`experimental/`](experimental/README.md) — quantum, paired-strand and
  envelope variants, template-hybrid ECG benchmark, and Streamlit app. These
  are outside the installed `fdprc` API and C99 export.
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — dynamics and API details.

Run tests with `python -m pip install -e ".[dev]"` and `python -m pytest`.
Reproduce the core edge benchmark with `python examples/edge_c_benchmark.py`;
it uses the bundled ECG excerpt and shared data utilities from the experimental
benchmark. Optional Numba acceleration is available with `.[accelerated]`.

## Citation

If you use this work, cite the metadata in [CITATION.cff](CITATION.cff).

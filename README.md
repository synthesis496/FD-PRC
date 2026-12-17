# Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)

[![CI](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml/badge.svg)](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24509031-blue)](https://doi.org/10.5281/zenodo.24509031)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![License AGPL-3.0-or-later](https://img.shields.io/badge/License-AGPL--3.0--or--later-blue)
![Version v3.1.0](https://img.shields.io/badge/Version-v3.1.0-blue)
![Optional backend Qiskit Quantum](https://img.shields.io/badge/Optional%20backend-Qiskit%20Quantum-blue)
![Optional backend C99 TinyML](https://img.shields.io/badge/Optional%20backend-C99%20TinyML-blue)

FD-PRC is a reservoir-computing framework combining Fibonacci-inspired timing, dissipative dynamics, mirror folding and optional anomaly-gated healing. Its original models are numerical simulations; an optional Qiskit example can also submit measured circuits to IBM Quantum hardware.

**[Theoretical blueprint and implementation limits](docs/THEORY.md)** explains the Fibonacci clock, mirror involution, lattice analogy, limit-cycle map and proposed qudit pump.

![Animated comparison of shock recovery with and without healing](docs/figures/healing_demo.gif)

The animation is one seeded Mackey–Glass example. Both models receive the same shock and supervised online Hebbian updates; each target is revealed **after** prediction. It does not establish a general healing advantage.

## Benchmark highlights

* **Blind blackout:** Over 20 seeded 25-step known outages, mean NRMSE ± population SD is **0.726 ± 0.455** with healing, **0.957 ± 0.493** without healing, and **0.686 ± 0.468** for an equal-DOF 64-real-state ESN. Healed FD wins 10/20 against that ESN; this simulation does not establish an advantage. The input gate detects 60/60 injected impulses. No targets or measurements are supplied during the outage; feedback is autonomous and healing is paused.
* **Shock recovery:** In Figure 3, the input gate detects a +15 impulse; first-20-step MAE is 0.0995 with adaptive healing versus 0.1234 without it. This is one simulated sequence.
* **Experimental mirror and envelope:** Across five simulated seeds, mirror folding alone did not improve corrupted-input NRMSE on either tested task. The Gaussian envelope helped Mackey–Glass but worsened NARMA-10; [details and limitations](RESULTS.md#mirror-and-gaussian-envelope-shock-experiment).
* **Memory:** On the Figure 8 seed, the opt-in complex-mode FD linear/quadratic capacities are 32.133/11.237, versus 2.623/0.923 for the previous multi-timescale mode and 9.724/3.480 for the ESN. FD has 64 complex components (128 real coordinates), versus 64 real ESN states; these are not equal real degrees of freedom. At equal DOF (32 complex = 64 real versus 64 real ESN states) the capacities are 18.494/5.226 versus 9.724/3.480; see [RESULTS.md](RESULTS.md).
* **Synthetic ECG:** In a single nonclinical simulation, held-out RMSE is 0.0926 for the FD prediction versus 0.1275 for the corrupted input. The innovation gate detects all four injected motion spikes with no additional normal-waveform triggers in this seed. The readout is trained on paired clean/noisy samples and then frozen; this is not a validated artifact detector.
* **MIT-BIH ECG:** On one real record with simulated faults, FD + healing + a training-derived template prior achieves **0.0511 mV** held-out RMSE and **0.1757 mV** flatline RMSE, versus **0.0667/0.4638 mV** for the standard ESN. A training-calibrated step-change guard reduces false spike alarms in this example. With both compiled, warm runtimes are **20.1 ms** versus **8.8 ms** for the ESN; compilation costs are additional. This hybrid uses supervised training templates unavailable to the ESN and is not clinically validated. See the [protocol and limitations](RESULTS.md#mit-bih-real-ecg-with-injected-faults).
* **Cross-record ECG:** `examples/mitbih_benchmark.py --cross-record` freezes models fitted on record 100 and evaluates records 101, 103 and 105 if available. Offline controls are shifted, rescaled held-out record-100 data—not independent patients; real cross-record results have not been measured here.
* **Quantum circuits:** A four-qubit, 1,024-shot Mackey–Glass simulation yields held-out RMSE **0.4596** for ideal finite-shot circuits, **0.6048** with illustrative noise, and **0.4902** with classical adaptive healing. With two readout qubits, noisy fresh circuits score **0.7425**, persistent memory **0.8175**, and persistent memory with golden echo **0.8271**. In one live run on IBM `ibm_fez` (open-instance; 4 qubits, 1,024 shots, 160 train / 80 test input steps, 240 circuits in one batch job), QPU + healing scored **0.46980** held-out RMSE in **123.54 s** total; the input gate detected 2/2 spike samples and 3/5 flatline samples. This is a single hardware run with classical input gating and count post-processing, not hardware error correction or evidence of quantum advantage. See the [protocol and limitations](RESULTS.md#quantum-circuit-simulation-and-ibm-hardware-run).

![Blind blackout forecast comparison](docs/figures/fig10_blind_blackout.svg)

![Synthetic nonclinical ECG denoising](docs/figures/fig11_ecg_application.svg)

![MIT-BIH real ECG with injected faults](docs/figures/fig12_mitbih_real_ecg.svg)

![Quantum circuit finite-shot noise simulation](docs/figures/fig13_quantum_reservoir.svg)

See [`RESULTS.md`](RESULTS.md) for protocols, per-seed scores, and limitations; the remaining figures are in [`docs/figures/`](docs/figures/). Benchmark feature scaling uses training rows only. FD and ESN zero-shot readouts use the same seeded random projection and training-target moment calibration.

## Quickstart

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

Feature row `t` predicts signal `t+1`. Pass `train_len` or a previously fitted `FeatureScaler` for train-only standardization; omitting both retains legacy whole-stream scaling and leaks test statistics. After warmup, adaptive healing blends detected anomalies toward a supplied one-step prediction (or its local extrapolation) before updating the conditioner and delay features. `HealingLayer(..., adaptive=True, flatline_window=3)` optionally detects three consecutive nearly equal inputs; it is disabled by default.

`FDReservoir(mirror_folding=True, smooth_envelope=True)` enables experimental paired-strand projection and a Gaussian Fibonacci clock. Cancellation is exact only for equally paired state perturbations at the projection, not arbitrary input shocks or drift. These options are not supported by the C exporter.

## Installation Extras

Install optional dependencies with `python -m pip install -e ".[EXTRA]"`:

| Extra | Purpose |
| --- | --- |
| `[demo]` | Interactive Streamlit demo |
| `[realdata]` | WFDB access to real ECG data |
| `[accelerated]` | Numba-accelerated benchmarks |
| `[quantum]` | Qiskit simulation and IBM Quantum support |
| `[dev]` | Tests and development tools |

## Interactive demo

```bash
python -m pip install -e ".[demo]"
streamlit run examples/streamlit_app.py
```

Choose a signal, noise, shock and reservoir settings, then explore predictions, recovery errors and state trajectories.

## Optional quantum reservoir

```bash
python -m pip install -e ".[quantum]"
python examples/quantum_benchmark.py
```

By default, `QuantumFDReservoir` uses a fresh 4–6 qubit circuit per sample, with a classical delay line and finite-shot measurements. `QuantumFDReservoir(persistent_memory=True).process(values)` instead executes the whole known stream in one dynamic circuit: half the qubits are measured and reset between steps, while the others remain unmeasured and interact with later readouts. Quantum state does not persist across jobs, so this mode is not a streaming `step` API. `HealingLayer` gates classical inputs before submission and post-processes counts; it does not correct hardware errors. The default benchmark compares both modes on local Aer. Set `IBM_QUANTUM_TOKEN` and explicitly run `python examples/quantum_benchmark.py --ibm` (optionally `--backend BACKEND_NAME`) to submit all fresh-mode circuits in **one SamplerV2 job**. One live run on `ibm_fez` is reported in [RESULTS.md](RESULTS.md#quantum-circuit-simulation-and-ibm-hardware-run); it is a single result with classical input gating and post-processing. Persistent-mode Runtime execution has only been exercised on a local fake backend, not live hardware. IBM access, queueing, dynamic-circuit support and charges depend on your account and backend.

For an experimental phase-selected X echo, use `QuantumFDReservoir(persistent_memory=True, golden_decoupling=True)`. It inserts a post-measurement idle window, defaulting to `memory_idle_ns=1000`, with echoes only at selected golden-ratio phases. Plain persistent mode defaults to zero added idle; set `memory_idle_ns=1000` on both modes to match their nominal idle windows. The echo cancels ideal static Z phase in selected windows, not general decoherence; pulse errors and additional pulse duration matter. The illustrative Aer model is not a realistic measurement-latency or hardware calibration model.

## C99 streaming export

The exporter targets a fresh, 32-component, complex multi-timescale `FDReservoir` without limit-cycle feedback, a fresh adaptive `HealingLayer`, and a fitted 46-feature `FeatureScaler` and scalar `RidgeReadout`. By default it uses the healer's local input extrapolation. Passing `forecast_readout=` (a fitted 46-feature one-step-ahead `RidgeReadout` sharing the scaler, trained with `collect(..., forecaster=(scaler, forecast))` closed-loop features) makes the C healer screen inputs against that readout's forecast from the previous step instead. `flatline_damping=0.25` blends 25% new with 75% start-of-flatline forecast during detected flatlines (use the same value in `collect`), and the 46 feature `tanh` calls use a cubic-Hermite table by default (`fast_tanh=False` restores libm). A positive `HealingLayer(input_step_threshold=...)` exports a fixed step-change guard active from the first input; calibrate it on training data only, before export. Externally supplied forecasts and the MIT-BIH template hybrid are **not** exported. Training and feature fitting must use training data only:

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
runner = CRunner("model")  # host GCC/Clang; compile cost is separate
prediction = runner.step(0.1)
```

For embedded use, compile `model/fdprc_model.c` with a C99 compiler and its math library, allocate `FDPRCState`, call `fdprc_init(&state)` once and `fdprc_step(&state, sample)` per sample. The generated engine does not allocate memory; it returns NaN for nonfinite inputs or invalid healed states. Input/output are `float`, while state and arithmetic use `double`; actual speed, RAM including stack, math-library behavior and flash use must be measured on the target.

On one host, the ECG export used **1,360 bytes of state**. Adding the step guard to the ridge-forecast model reduced held-out RMSE from **0.07108** to **0.06563 mV**; flatline RMSE was **0.46912 mV**. It took **7.557 ms** per 10,000 samples versus **6.131 ms** and **0.06674 mV** for the warmed Numba ESN. This single-record result is not the template hybrid and does not establish a general advantage. See [measurements and limitations](RESULTS.md#c99-edge-export).

## Repository Layout

```text
.
|-- src/fdprc/
|   |-- __init__.py          Public API and version
|   |-- config.py            Experiment configuration
|   |-- data.py              Signals and feature collection
|   |-- demo.py              Demo helpers
|   |-- dynamics.py          Dynamical diagnostics
|   |-- export_c.py          C99 model export and host runner
|   |-- _export_c_template.c C99 streaming engine template
|   |-- healing.py           Anomaly-gated healing
|   |-- quantum.py           Optional quantum reservoir
|   |-- readout.py           Readouts and metrics
|   |-- readout_fixed.py     Fixed readout implementation
|   `-- reservoir.py         Classical reservoir dynamics
|-- scripts/                 Reproducibility and figure generation
|-- examples/
|   |-- _mitbih_numba.py     Numba benchmark kernels
|   |-- benchmark.py         Reservoir benchmark
|   |-- ecg_denoising.py     Synthetic ECG example
|   |-- edge_c_benchmark.py  C99 ECG export and host timings
|   |-- mitbih_100_excerpt.npz Bundled offline ECG excerpt
|   |-- mitbih_benchmark.py  Real ECG with injected faults
|   |-- quantum_benchmark.py Finite-shot quantum noise benchmark
|   `-- streamlit_app.py     Interactive demo
|-- docs/
|   |-- ARCHITECTURE.md      Mathematical formulation and API notes
|   |-- THEORY.md            Theoretical blueprint and implementation limits
|   |-- index.html           Project page
|   `-- figures/
|       |-- fig1_accuracy.svg ... fig9_sensor_blackout.svg
|       |-- fig10_blind_blackout.svg
|       |-- fig11_ecg_application.svg
|       |-- fig12_mitbih_real_ecg.svg
|       |-- fig13_quantum_reservoir.svg
|       `-- healing_demo.gif
|-- tests/                   Unit and script tests
|-- CITATION.cff             Citation metadata
|-- LICENSE
|-- pyproject.toml           Package metadata and extras
|-- README.md                Project overview and quickstart
|-- requirements*.txt        Dependency lists
`-- RESULTS.md               Benchmark protocols and results
```

## Reproduce

```bash
python -m pip install -e ".[dev]"
python scripts/fig3_recovery.py
python scripts/fig10_blind_blackout.py
python examples/ecg_denoising.py
python -m pip install -e ".[realdata]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/mitbih_benchmark.py
python -m pip install -e ".[accelerated]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/mitbih_benchmark.py --offline --backend numba
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python examples/edge_c_benchmark.py
python scripts/benchmark_blueprint.py
python scripts/verify_physics.py
python -m pytest -q
```

`python scripts/run_all.py` regenerates the numbered figures in `scripts/`; the ECG figures use the example commands above. `python scripts/generate_hero_gif.py` regenerates the hero. Numerical results can vary across environments. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for dynamics, healing, readout and diagnostic APIs.

The MIT-BIH example fetches record 100 from PhysioNet using WFDB, or falls back to the bundled identical excerpt when unavailable; `--offline` selects it explicitly. It fits on paired samples from the same patient and injects faults only in the held-out portion. The reference itself can contain physiological noise; neither denoising nor fault detection is clinically validated.

## Citation

```bibtex
@software{bunloed_fdprc,
  author = {Bunloed, Chutiphong},
  title = {Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)},
  version = {v3.1.0},
  doi = {10.5281/zenodo.24509031},
  url = {https://doi.org/10.5281/zenodo.24509031},
  orcid = {https://orcid.org/0009-0003-4295-7521}
}
```

Licensed under AGPL-3.0-or-later.

# Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)

[![CI](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml/badge.svg)](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24509031-blue)](https://doi.org/10.5281/zenodo.24509031)

FD-PRC is a numerical reservoir-computing framework combining Fibonacci-inspired timing, dissipative dynamics, mirror folding and optional anomaly-gated healing. It simulates a reservoir; it does not interface with physical hardware.

![Animated comparison of shock recovery with and without healing](docs/figures/healing_demo.gif)

The animation is one seeded Mackey–Glass example. Both models receive the same shock and supervised online Hebbian updates; each target is revealed **after** prediction. It does not establish a general healing advantage.

## Benchmark highlights

* **Blind blackout:** Over five seeded 25-step known outages, mean blackout NRMSE ± population SD is **0.728 ± 0.520** with adaptive healing, **0.968 ± 0.530** without healing, and **1.003 ± 0.417** for a standard ESN. The input gate detects all 15 injected impulses. No targets or measurements are supplied during the outage; feedback is autonomous and healing is paused.
* **Shock recovery:** In Figure 3, the input gate detects a +15 impulse; first-20-step MAE is 0.0995 with adaptive healing versus 0.1234 without it. This is one simulated sequence.
* **Memory:** On the Figure 8 seed, the opt-in complex-mode FD linear/quadratic capacities are 32.133/11.237, versus 2.623/0.923 for the previous multi-timescale mode and 9.724/3.480 for the ESN. FD has 64 complex components (128 real coordinates), versus 64 real ESN states; these are not equal real degrees of freedom.
* **Synthetic ECG:** In a single nonclinical simulation, held-out RMSE is 0.0926 for the FD prediction versus 0.1275 for the corrupted input. The innovation gate detects all four injected motion spikes with no additional normal-waveform triggers in this seed. The readout is trained on paired clean/noisy samples and then frozen; this is not a validated artifact detector.
* **MIT-BIH ECG:** On one real record with simulated faults, FD + healing + a training-derived template prior achieves **0.0586 mV** held-out RMSE and **0.1720 mV** flatline RMSE, versus **0.0667/0.4638 mV** for the standard ESN. With both compiled, warm runtimes are **24.0 ms** versus **8.8 ms** for the ESN; compilation costs are additional. This hybrid uses supervised training templates unavailable to the ESN and is not clinically validated. See the [protocol and limitations](RESULTS.md#mit-bih-real-ecg-with-injected-faults).

![Blind blackout forecast comparison](docs/figures/fig10_blind_blackout.svg)

![Synthetic nonclinical ECG denoising](docs/figures/fig11_ecg_application.svg)

![MIT-BIH real ECG with injected faults](docs/figures/fig12_mitbih_real_ecg.svg)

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
reservoir = FDReservoir(seed=42, multi_timescale=True)
healing = HealingLayer(reservoir.psi, adaptive=True)
features = collect(reservoir, signal, heal=healing, train_len=split - 1)
readout = RidgeReadout().fit(features[:split - 1], signal[1:split])
predictions = readout.predict(features[split:-1])
print(rmse(signal[split + 1:], predictions))
```

Feature row `t` predicts signal `t+1`. Pass `train_len` or a previously fitted `FeatureScaler` for train-only standardization; omitting both retains legacy whole-stream scaling and leaks test statistics. After warmup, adaptive healing blends detected anomalies toward a supplied one-step prediction (or its local extrapolation) before updating the conditioner and delay features. `HealingLayer(..., adaptive=True, flatline_window=3)` optionally detects three consecutive nearly equal inputs; it is disabled by default.

## Interactive demo

```bash
python -m pip install -e ".[demo]"
streamlit run examples/streamlit_app.py
```

Choose a signal, noise, shock and reservoir settings, then explore predictions, recovery errors and state trajectories.

## Repository Layout

```text
.
|-- src/fdprc/           Reservoir, healing, readout, dynamics, and demo modules
|-- scripts/             Reproducibility and figure generation
|-- examples/
|   |-- streamlit_app.py Interactive demo
|   |-- ecg_denoising.py Synthetic ECG example
|   `-- mitbih_benchmark.py Real ECG with injected faults
|-- docs/
|   |-- ARCHITECTURE.md  Mathematical formulation and API notes
|   `-- figures/         Generated figures and animation
`-- tests/               Unit and script tests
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
  version = {v2.0.0},
  doi = {10.5281/zenodo.24509031},
  url = {https://doi.org/10.5281/zenodo.24509031},
  orcid = {https://orcid.org/0009-0003-4295-7521}
}
```

Licensed under AGPL-3.0-or-later.

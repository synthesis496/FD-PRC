# Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)

[![FD-PRC CI & Benchmark](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml/badge.svg)](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24522923-blue)](https://doi.org/10.5281/zenodo.24522923)

**Chutiphong bunloed · Independent Researcher, Quantum Computing & Theoretical Physics**  
📍 Buriram, Thailand | ✉️ [synthesis496@gmail.com](mailto:synthesis496@gmail.com)  
🔗 [ORCID: 0009-0003-4295-7521](https://orcid.org/0009-0003-4295-7521) · [Publication DOI](https://doi.org/10.5281/zenodo.24522923)

FD-PRC is a numerical reservoir-computing framework combining Fibonacci-inspired timing, dissipative dynamics, mirror folding, an optional healing layer, and bounded state updates. A fixed nonlinear reservoir transforms a signal into features for linear readouts; the implementation is a simulation, not an interface to physical hardware.

## Empirical Validation & Benchmarks

### Figure 7: Chaotic Regime-Shift Tracking (FD-PRC vs. Standard ESN)

![Chaotic Shock Tracking](docs/figures/fig7_chaotic_shock.svg)

The table reproduces the latest checked-in [`RESULTS.md`](RESULTS.md). Values are NRMSE: RMSE divided by the standard deviation of the test targets (lower is better). The benchmark adds a +1.0 offset halfway through each shock series and evaluates the final quarter of the sequence, so the plotted test interval is already post-shock; it does not show recovery across the shock itself.

| Task | FD-PRC Zero-Shot | FD-PRC One-Pass Hebbian | FD-PRC Few-Shot ($K=30$) | Standard ESN Zero-Shot | Standard ESN Few-Shot ($K=30$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mackey-Glass (Chaotic) | 0.333184 | 0.349539 | 0.497809 | 1.637163 | 0.292555 |
| Mackey-Glass + Shock | 0.411410 | 0.493436 | 0.611356 | 0.735850 | 0.289824 |
| NARMA-10 (Chaotic) | 1.078913 | 0.972372 | 1.002109 | 1.336612 | 1.045521 |
| NARMA-10 + Shock | 0.948763 | 1.038271 | 1.196277 | 0.944214 | 0.902642 |

`benchmark_blueprint.py` generates 600-point Mackey-Glass and NARMA-10 series, each with noise 0.03, and adds another seeded noise realization with standard deviation 0.03. It normalizes each input using its first 100 samples, predicts the next sample, and splits the aligned examples 75%/25%. Both ridge models use 30 evenly spaced training examples. The FD Hebbian model fits the training sequence once and then adapts after each test prediction using that test target. The zero-shot readout does not optimize prediction error, but **does** use training-target mean and standard deviation for calibration.

These are results of this particular protocol, not a strictly causal or leakage-free evaluation: `collect` standardizes features using the complete supplied sequence, including the test interval. The ESN supplies state and squared-state features; for feature matrices with at least 14 columns the same zero-shot implementation selects column `-14`, which is the current-input delay only for the FD feature layout. Comparisons therefore use different zero-shot projections. The timestamp in `RESULTS.md` is currently a literal shell expression, not a recorded update time.

<details><summary>Click to view baseline validation experiments (Figures 1–6)</summary>

The following SVGs are tracked publication figures. The current scripts produce separate PNGs and may not reproduce the tracked SVGs exactly.

### Figure 1 — One-step prediction accuracy

![One-step prediction accuracy](docs/figures/fig1_accuracy.svg)

`fig1_accuracy.py` fits a ridge readout on a noisy sine signal and plots held-out predictions, RMSE, and R².

### Figure 2 — Noise sweep

![Noise sweep](docs/figures/fig2_noise_sweep.svg)

`fig2_noise_sweep.py` compares held-out RMSE with and without healing for five noise levels and five seeds; bands represent one standard deviation.

### Figure 3 — Recovery after perturbation

![Recovery after perturbation](docs/figures/fig3_recovery.svg)

The tracked figure depicts a recovery experiment with a single input perturbation after the training interval. The current `fig3_recovery.py` cannot regenerate it: it passes a one-dimensional raw reservoir output to a readout trained on collected features, and `ridge_predict` requires a two-dimensional feature matrix.

### Figure 4 — Pillar ablation

![Pillar ablation](docs/figures/fig4_ablation.svg)

`fig4_ablation.py` compares the full reservoir against constant timing, disabled mirror operations, an identity limit-cycle map, and `gamma=0`. These modifications test the implemented components on a noisy sine signal.

### Figure 5 — Reservoir phase-space trajectory

![Limit-cycle phase-space trajectory](docs/figures/fig5_trajectory.svg)

`fig5_trajectory.py` plots the real and imaginary parts of the first state component during 1,000 zero-input steps following 1,000 driven steps. A bounded trajectory alone does not establish a limit-cycle attractor.

### Figure 6 — Readout comparison

![Readout comparison](docs/figures/fig6_readout_compare.svg)

`fig6_readout_compare.py` compares ridge, one-pass Hebbian, and zero-shot readouts on the same features. Despite the script's “Random” label, the current zero-shot implementation selects the current-input feature for this feature layout and calibrates it using training targets.

</details>

## Quickstart

Python 3.10 or later is required. From the repository root, install the package and its NumPy and Matplotlib dependencies:

```bash
python -m pip install -e .
```

Generate a signal, collect features with healing, and train a ridge readout for one-step prediction:

```python
from fdprc import FDReservoir, HealingLayer, RidgeReadout, collect, rmse, sine_signal

signal = sine_signal(T=2000, noise=0.05, seed=0)
reservoir = FDReservoir(seed=42)
healing = HealingLayer(reservoir.psi)
features = collect(reservoir, signal, heal=healing)

split = int(0.7 * len(signal))
readout = RidgeReadout(alpha=1e-6).fit(features[:split - 1], signal[1:split])
predictions = readout.predict(features[split:-1])
print(f"Held-out RMSE: {rmse(signal[split + 1:], predictions):.4f}")
```

Each feature row at index `t` is paired with the signal at `t + 1`; the example omits the boundary pair and does not reset the reservoir between training and test. As in the benchmark, feature standardization uses the entire signal, so the held-out score is illustrative rather than a leakage-free evaluation. `RidgeReadout` retains an intercept; the lower-level `ridge_fit` returns only weights and `ridge_predict` applies only those weights.

## Reproducibility

Install the package before running the scripts: installing `requirements.txt` alone does not install `fdprc`. The benchmark prints its table to standard output and writes `docs/figures/fig7_chaotic_shock.svg` relative to the **current working directory**. Running it from the repository root overwrites the tracked figure.

```bash
python -m pip install -e .
python scripts/benchmark_blueprint.py
```

The following independently runnable baseline scripts write PNGs to the repository's `docs/figures/` directory:

```bash
python scripts/fig1_accuracy.py
python scripts/fig2_noise_sweep.py
python scripts/fig4_ablation.py
python scripts/fig5_trajectory.py
python scripts/fig6_readout_compare.py
```

`fig3_recovery.py` currently fails as described above; consequently, `scripts/run_all.py` also stops at Figure 3. `scripts/verify_physics.py` currently imports `tests` without ensuring the repository root is on the import path and refers to test functions that no longer exist. Use the actual test suite instead:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

The CI workflow [`.github/workflows/test.yml`](.github/workflows/test.yml) uses Python 3.11, runs the tests on pushes and pull requests, and runs the benchmark on `main`, updating `RESULTS.md` and the Figure 7 SVG. Numerical results can vary with dependency versions and numerical libraries.

## Architecture

1. **Fibonacci-inspired timing and memory:** `FDReservoir` conditions inputs using running statistics and delayed taps `(1, 2, 3, 5, 8, 13)`; its timing function uses golden-ratio folding and an alternating gate.
2. **Dissipative reservoir dynamics:** the default reservoir has eight four-level blocks, a complex state, seeded input weights, and normalized updates. `gamma` and `spectral_radius` affect the update's leak factor. Optional `HealingLayer` contracts toward its initial reference and applies jump operations at Fibonacci-numbered steps.
3. **Mirror and dimensional folding:** the reservoir transforms its state with mirror cancellation and within-block folding before returning amplitude, phase, and power observables. `collect` further compresses symmetric observable pairs.
4. **Bounded map:** the reservoir's limit-cycle map uses `tanh` magnitudes and a time-dependent phase; the state is normalized after each step.

For the default reservoir, `collect` returns 46 features per input: 32 folded observables, 10 input delays (including the current input), and four bilinear delay products. It standardizes each column over the supplied sequence and applies `tanh`. For smaller reservoirs the folded portion can have fewer than 32 columns. `FDReservoir.step` instead returns `3 * n_qudits * d` raw observables; these are not interchangeable with collected features.

The public API exports `FDNoFib`, `FDNoMirror`, and `FDNoLimitCycle` ablations; `sine_signal`, `mackey_glass`, and `narma10` generators; `RidgeReadout`, `HebbianReadout`, and `ZeroShotReadout`; and `rmse`, `mae`, `r2`, and `recovery_time` metrics. `ExperimentConfig` and `build_reservoir`, `build_healing`, and `build_readout` provide configuration-based construction. Note that `ReservoirConfig` defaults (`gamma=0.15`, `beta=0.4`) differ from direct `FDReservoir` defaults (`gamma=0.35`, `beta=PHI`). `build_readout` returns a ridge fitting function, not a readout instance.

## Citation

Chutiphong. (2026). *synthesis496/FD-PRC: V.2 main* (Version v1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24522923

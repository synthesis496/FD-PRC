# Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)

[![FD-PRC CI & Benchmark](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml/badge.svg)](https://github.com/synthesis496/FD-PRC/actions/workflows/test.yml)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24522923-blue)](https://doi.org/10.5281/zenodo.24522923)

**Chutiphong bunloed · Independent Researcher, Quantum Computing & Theoretical Physics**  
📍 Buriram, Thailand | ✉️ [synthesis496@gmail.com](mailto:synthesis496@gmail.com)  
🔗 [ORCID: 0009-0003-4295-7521](https://orcid.org/0009-0003-4295-7521) · [Publication DOI](https://doi.org/10.5281/zenodo.24522923)

FD-PRC is a numerical reservoir-computing framework combining Fibonacci-inspired timing, dissipative dynamics, mirror folding, an optional healing layer, and bounded state updates. A fixed nonlinear reservoir transforms a signal into features for linear readouts; the implementation is a simulation, not an interface to physical hardware.

![Animated comparison of shock recovery with and without healing](docs/figures/healing_demo.gif)

The animation shows one seeded Mackey-Glass example: both reservoirs receive the same single input shock and use the same online Hebbian readout. The target is the unshocked noisy signal; each target is revealed **after** its prediction for supervised adaptation. The marker denotes the target step following the shocked input. This example does not establish that healing improves every task or shock.

## Interactive Demo

```bash
python -m pip install -e ".[demo]"
streamlit run examples/streamlit_app.py
```

Choose a signal, shock, reservoir parameters and healing setting, then use the replay slider to explore predictions, errors and state trajectories over time. Regenerate the animation with `python scripts/generate_hero_gif.py`.

## Empirical Validation & Benchmarks

### Figure 7: Chaotic Regime-Shift Tracking (FD-PRC vs. Standard ESN)

![Chaotic Shock Tracking](docs/figures/fig7_chaotic_shock.svg)

The table reproduces the latest checked-in [`RESULTS.md`](RESULTS.md). Values are NRMSE: RMSE divided by the standard deviation of the test targets (lower is better). The benchmark adds a +1.0 offset halfway through each shock series and evaluates the final quarter of the sequence, so the plotted test interval is already post-shock; it does not show recovery across the shock itself.

| Task | FD-PRC Zero-Shot | FD-PRC One-Pass Hebbian | FD-PRC Few-Shot ($K=30$) | Standard ESN Zero-Shot | Standard ESN Few-Shot ($K=30$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mackey-Glass (Chaotic) | 1.358943 | 0.348533 | 0.493841 | 1.682202 | 0.497283 |
| Mackey-Glass + Shock | 2.657309 | 0.457600 | 0.675565 | 0.975666 | 0.311638 |
| NARMA-10 (Chaotic) | 1.514723 | 0.968492 | 1.001485 | 1.304783 | 1.077203 |
| NARMA-10 + Shock | 6.222899 | 1.011894 | 1.156298 | 1.198297 | 0.962619 |

`benchmark_blueprint.py` generates 600-point Mackey-Glass and NARMA-10 series, each with noise 0.03, and adds another seeded noise realization with standard deviation 0.03. It normalizes each input using its first 100 samples, predicts the next sample, and splits the aligned examples 75%/25%. Both ridge models use 30 evenly spaced training examples. The FD Hebbian model fits the training sequence once and then adapts after each test prediction using that test target. The zero-shot readout does not optimize prediction error, but **does** use training-target mean and standard deviation for calibration.

Evaluation is strictly causal: `collect(..., train_len=n)` fits feature standardization (mean/std) on the training rows only and applies it to the test rows; the ESN features use the same train-only `FeatureScaler`. Both zero-shot readouts use an identical seeded random projection (no layout-specific column), so the comparison is symmetric. Under this protocol the zero-shot readout is not competitive for FD-PRC; the earlier zero-shot advantage came from leakage and from selecting the current-input column. `RESULTS.md` records the regeneration time.

### Figure 8: Autonomous Forecasting & Memory Capacity

![Closed-loop Lorenz-63 forecasting and held-out memory capacities](docs/figures/fig8_autonomous_attractor.svg)

`fig8_autonomous_attractor.py` fits one-step readouts to the Lorenz-63 x-component and then recursively feeds each prediction back as the next input. Its linear and quadratic memory-capacity curves are held-out squared correlations from i.i.d. Gaussian inputs and reservoir observables. It uses opt-in multi-timescale FD-PRC and an ESN with equal state component counts (64 complex vs 64 real components). On this seed, FD-PRC's linear/quadratic capacities increase from 0.047/0.067 in legacy mode to 2.623/0.923; the ESN scores 9.724/3.480.

The public `compute_lyapunov_exponent` estimates the largest conditional exponent by perturbing and renormalizing paired trajectories; `verify_echo_state_property` reports convergence of two initial states under a shared input; `compute_memory_capacity` returns held-out per-lag linear/quadratic capacities and totals. `autonomous_predict` returns a future-only rollout without modifying the supplied reservoir. If the readout was fitted on standardized `collect` features, pass the same fitted `FeatureScaler` to `autonomous_predict`.

### Figure 9: Simulated sensor blackout and glitches

![Simulated sensor blackout and impulse glitches](docs/figures/fig9_sensor_blackout.svg)

On one noisy Mackey-Glass stream, both models use the same corrupted inputs and online Hebbian updates; the FD model additionally uses healing and multi-timescale dynamics. **Clean targets are revealed after each prediction**, including during the 20-step blackout, so this is a supervised simulation, not unsupervised sensor recovery. Post-blackout NRMSE is 0.213 for FD-PRC and 0.217 for the ESN; recovery takes 10 and 20 steps respectively under the model-specific baseline threshold defined in [`RESULTS.md`](RESULTS.md). A single seed and two simultaneous model differences cannot establish a healing advantage.

### Figure 10: Blind sensor blackout

![Blind blackout forecast comparison](docs/figures/fig10_blind_blackout.svg)

In this simulated **known** 25-step outage, the sensor reads zero and each model feeds back its own predictions; no targets or blackout measurements are revealed until offline scoring. Adaptive healing tracks the observed history and is paused during blind feedback. Across five seeded, shifted Mackey–Glass windows with impulses, mean blackout NRMSE ± standard deviation is 0.969 ± 0.529 for FD-PRC with adaptive healing, 0.968 ± 0.530 without healing, and 1.003 ± 0.417 for the ESN. This small experiment does **not** show a healing or physical advantage. The two reservoirs have equal component counts but FD's state is complex and the ESN's is real. See [`RESULTS.md`](RESULTS.md) for the protocol and per-seed scores.

<details><summary>Click to view baseline validation experiments (Figures 1–6)</summary>

The following SVGs are tracked publication figures. The scripts write both PNG and SVG copies; the SVGs were regenerated with the leakage-free protocol, though they may differ in rendering details.

### Figure 1 — One-step prediction accuracy

![One-step prediction accuracy](docs/figures/fig1_accuracy.svg)

`fig1_accuracy.py` fits a ridge readout on a noisy sine signal and plots held-out predictions, RMSE, and R².

### Figure 2 — Noise sweep

![Noise sweep](docs/figures/fig2_noise_sweep.svg)

`fig2_noise_sweep.py` compares held-out RMSE with and without healing for five noise levels and five seeds; bands represent one standard deviation.

### Figure 3 — Recovery after perturbation

![Recovery after perturbation](docs/figures/fig3_recovery.svg)

`fig3_recovery.py` injects a single +15 input perturbation after the training interval and compares prediction errors against the unperturbed signal, with and without adaptive healing. Feature standardization is fit on the training interval only. The state anomaly gate does not trigger in this example, so the traces coincide.

### Figure 4 — Pillar ablation

![Pillar ablation](docs/figures/fig4_ablation.svg)

`fig4_ablation.py` compares the full reservoir against constant timing, disabled mirror operations, an identity limit-cycle map, and `gamma=0`. These modifications test the implemented components on a noisy sine signal.

### Figure 5 — Reservoir phase-space trajectory

![Limit-cycle phase-space trajectory](docs/figures/fig5_trajectory.svg)

`fig5_trajectory.py` plots the real and imaginary parts of the first state component during 1,000 zero-input steps following 1,000 driven steps. A bounded trajectory alone does not establish a limit-cycle attractor.

### Figure 6 — Readout comparison

![Readout comparison](docs/figures/fig6_readout_compare.svg)

`fig6_readout_compare.py` compares ridge, one-pass Hebbian, and zero-shot readouts on the same features. The zero-shot readout uses a seeded random projection calibrated using training targets.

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
split = int(0.7 * len(signal))
reservoir = FDReservoir(seed=42)
healing = HealingLayer(reservoir.psi)
features = collect(reservoir, signal, heal=healing, train_len=split - 1)

readout = RidgeReadout(alpha=1e-6).fit(features[:split - 1], signal[1:split])
predictions = readout.predict(features[split:-1])
print(f"Held-out RMSE: {rmse(signal[split + 1:], predictions):.4f}")
```

Each feature row at index `t` is paired with the signal at `t + 1`; the example omits the boundary pair and does not reset the reservoir between training and test. Pass `train_len` to `collect` (or a fitted `FeatureScaler` via `scaler=`) so standardization statistics come from the training rows only; omitting both standardizes over the whole sequence and leaks test statistics. `RidgeReadout` retains an intercept; the lower-level `ridge_fit` returns only weights and `ridge_predict` applies only those weights.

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
python scripts/fig3_recovery.py
python scripts/fig4_ablation.py
python scripts/fig5_trajectory.py
python scripts/fig6_readout_compare.py
```

Generate the autonomous forecasting and capacity comparison:

```bash
python scripts/fig8_autonomous_attractor.py
python scripts/fig9_sensor_blackout.py
python scripts/fig10_blind_blackout.py
```

Alternatively, run all `fig*.py` scripts together:

```bash
python scripts/run_all.py
```

Run the physics checks or the complete test suite:

```bash
python -m pip install -e ".[dev]"
python scripts/verify_physics.py
python -m pytest -q
```

The CI workflow [`.github/workflows/test.yml`](.github/workflows/test.yml) uses Python 3.11 and runs the tests and benchmark on pushes and pull requests. Tracked results and figures are regenerated explicitly, not committed by CI. Numerical results can vary with dependency versions and numerical libraries.

## Architecture

1. **Fibonacci-inspired timing and memory:** `FDReservoir` conditions inputs using running statistics and delayed taps `(1, 2, 3, 5, 8, 13)`; its timing function uses golden-ratio folding and an alternating gate.
2. **Dissipative reservoir dynamics:** the default reservoir has eight four-level blocks, a complex state, seeded input weights, and normalized updates. `gamma` and `spectral_radius` affect the update's leak factor. Optional `HealingLayer` contracts toward its initial reference and applies jump operations at Fibonacci-numbered steps.
3. **Mirror and dimensional folding:** the reservoir transforms its state with mirror cancellation and within-block folding before returning amplitude, phase, and power observables. `collect` further compresses symmetric observable pairs.
4. **Bounded map:** the reservoir's limit-cycle map uses `tanh` magnitudes and a time-dependent phase; the state is normalized after each step.

The opt-in `FDReservoir(multi_timescale=True)` instead uses a bounded input-driven fixed-point update with block rates `gamma * geomspace(1.5, 80, n_qudits)` and a quadratic input channel. Its default `gamma=0.35` and `spectral_radius=0.95` were evaluated with the capacity and conditional Lyapunov protocols above. The original phase-driven dynamics remain the default (`multi_timescale=False`) for reproducibility; the `ReservoirConfig` flag also supports opting in. Normalization bounds the complex state, while negative conditional exponents on the tested streams are empirical observations rather than a global stability proof.

`HealingLayer(..., adaptive=True)` tracks a Fibonacci-weighted state reference and innovation statistics after a 30-step warmup; normal states pass unchanged, and outliers are smoothly pulled toward the reference without updating its statistics. This heuristic does not guarantee anomaly detection or identify a mathematical attractor. `HealingConfig(adaptive=True)` also enables it. For known blind rollouts use `autonomous_predict(..., heal=healing, heal_during_rollout=False)` to apply healing to the observed seed but pause it during feedback; the reservoir and healing objects are copied.

`limit_cycle_feedback=0.1` optionally adds the existing bounded map to the multi-timescale target, as used in Figure 10; its default of zero preserves previous behavior. This map alone does not establish a limit-cycle attractor. Integer Fibonacci timing and phase values for steps 0–8191 and block-fold indices are precomputed, with an exact calculation fallback outside the table. On one local 6,000-step workload this reduced median `collect` time from 0.315 to 0.274 seconds for legacy mode and 0.292 to 0.261 seconds for multi-timescale mode; speed depends on the environment.

For the default reservoir, `collect` returns 46 features per input: 32 folded observables, 10 input delays (including the current input), and four bilinear delay products. It standardizes each column (train-only statistics when `train_len` or `scaler` is given) and applies `tanh`. For smaller reservoirs the folded portion can have fewer than 32 columns. `FDReservoir.step` instead returns `3 * n_qudits * d` raw observables; these are not interchangeable with collected features.

The public API exports `FDNoFib`, `FDNoMirror`, and `FDNoLimitCycle` ablations; `sine_signal`, `mackey_glass`, and `narma10` generators; `RidgeReadout`, `HebbianReadout`, and `ZeroShotReadout`; and `rmse`, `mae`, `r2`, `recovery_time`, `compute_lyapunov_exponent`, `compute_memory_capacity`, `verify_echo_state_property`, and `autonomous_predict`. `ExperimentConfig` and `build_reservoir`, `build_healing`, and `build_readout` provide configuration-based construction. Note that `ReservoirConfig` defaults (`gamma=0.15`, `beta=0.4`) differ from direct `FDReservoir` defaults (`gamma=0.35`, `beta=PHI`). `build_readout` returns a ridge fitting function, not a readout instance.

## Citation

Chutiphong. (2026). *synthesis496/FD-PRC: V.2 main* (Version v1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24522923

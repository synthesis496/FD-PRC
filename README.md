# Fibonacci-Dissipative Physical Reservoir Computing (FD-PRC)

[![FD-PRC CI & Benchmark](https://github.com)](https://github.com)
[![DOI](https://zenodo.org)](https://doi.org)

**Chutiphong bunloed · Independent Researcher, Quantum Computing & Theoretical Physics**  
📍 Buriram, Thailand | ✉️ [synthesis496@gmail.com](mailto:synthesis496@gmail.com)  
🔗 [ORCID: 0009-0003-4295-7521](https://orcid.org/0009-0003-4295-7521) · [Publication DOI](https://doi.org/10.5281/zenodo.24522923)

FD-PRC is a physical reservoir computing framework that combines Fibonacci-time input injection, dissipative reservoir dynamics, mirror symmetry, self-healing, and limit-cycle stabilization. A fixed nonlinear reservoir transforms the signal; a lightweight linear readout maps its observables to predictions.

## Empirical Validation & Benchmarks

The figures below summarize the repository's benchmark experiments. Together, they examine prediction quality, noise sensitivity, perturbation recovery, component ablations, reservoir-state dynamics, and readout choices.

### Figure 7: Chaotic Regime-Shift Tracking (FD-PRC vs. Standard ESN)

![Chaotic Shock Tracking](docs/figures/fig7_chaotic_shock.svg)

*Figure 7: Post-shock tracking on noisy Mackey-Glass chaotic dynamics following a sudden $+1.0$ regime shift. With $U_{\text{Fold}}$ dimensional folding and mirror noise cancellation, FD-PRC maintains phase-locked tracking in both training-free Zero-Shot ($\text{NRMSE} = 0.333$ nominal / $0.411$ post-shock) and single-pass Hebbian modes without offline retraining.*

| Task | FD-PRC Zero-Shot | FD-PRC One-Pass Hebbian | FD-PRC Few-Shot ($K=30$) | Standard ESN Zero-Shot | Standard ESN Few-Shot ($K=30$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mackey-Glass (Chaotic)** | **0.333** | **0.350** | 0.498 | 1.637 | 0.293 |
| **Mackey-Glass + Shock** | **0.411** | **0.493** | 0.611 | 0.736 | 0.290 |
| **NARMA-10 (Chaotic)** | 1.079 | **0.972** | **1.002** | 1.337 | 1.046 |
| **NARMA-10 + Shock** | 0.949 | 1.038 | 1.196 | 0.944 | 0.903 |

*(Full automated benchmark logs are continuously updated in [`RESULTS.md`](RESULTS.md).)*

<details><summary>Click to view baseline validation experiments (Figures 1–6)</summary>

### Figure 1 — One-step prediction accuracy

![One-step prediction accuracy](docs/figures/fig1_accuracy.svg)

The plot compares the model's one-step predictions with the held-out signal and reports RMSE and R². Agreement between the traces provides a direct view of predictive fit on this noisy-signal benchmark.

### Figure 2 — Noise sweep

![Noise sweep](docs/figures/fig2_noise_sweep.svg)

Test RMSE is evaluated over increasing input-noise levels and five random seeds, with and without the healing layer; shaded bands show one standard deviation. The comparison probes graceful degradation and whether the model's structural dynamics and healing reduce sensitivity to noise.

### Figure 3 — Recovery after perturbation

![Recovery after perturbation](docs/figures/fig3_recovery.svg)

This experiment applies a large input perturbation after the training interval and tracks prediction error with healing enabled and disabled. The error trajectories show how quickly performance returns toward its pre-perturbation regime, testing the system's self-healing behavior.

### Figure 4 — Pillar ablation

![Pillar ablation](docs/figures/fig4_ablation.svg)

Held-out RMSE is compared for the full reservoir and variants without Fibonacci timing, mirror dynamics, limit-cycle mapping, or dissipation. The ablations test the contribution of the four architectural pillars; increases in error relative to the complete model indicate components important to this benchmark.

### Figure 5 — Reservoir phase-space trajectory

![Limit-cycle phase-space trajectory](docs/figures/fig5_trajectory.svg)

The trajectory plots the real and imaginary parts of a reservoir-state component after signal drive and during subsequent zero-input evolution. Its bounded orbit illustrates the limit-cycle stability examined by the experiment.

### Figure 6 — Readout comparison

![Readout comparison](docs/figures/fig6_readout_compare.svg)

The benchmark compares test RMSE for ridge regression, a one-pass Hebbian readout, and a random zero-shot readout on the same reservoir features. It makes the accuracy-versus-training trade-off between these readout strategies explicit.

</details>

## Quickstart

Install the package and its dependencies from the repository root:

```bash
python -m pip install -e .
```

Run the reservoir, healing layer, and ridge readout on a generated signal:

```python
from fdprc import FDReservoir, HealingLayer, sine_signal, collect, ridge_fit, ridge_predict, rmse

signal = sine_signal(noise=0.05)
reservoir = FDReservoir(seed=42)
healing = HealingLayer(reservoir.psi)
features = collect(reservoir, signal, heal=healing)

split = int(0.7 * len(signal))
weights = ridge_fit(features[: split - 1], signal[1:split])
predictions = ridge_predict(features[split:-1], weights)
print(f"Held-out RMSE: {rmse(signal[split + 1:], predictions):.4f}")
```

## Reproducibility

From the repository root, install the declared dependencies and run the benchmark suite:

```bash
python -m pip install -r requirements.txt
python scripts/benchmark_blueprint.py
```

See the complete benchmark results in [`RESULTS.md`](RESULTS.md). To reproduce an individual baseline benchmark, run its script:

```bash
python scripts/fig1_accuracy.py
python scripts/fig2_noise_sweep.py
python scripts/fig3_recovery.py
python scripts/fig4_ablation.py
python scripts/fig5_trajectory.py
python scripts/fig6_readout_compare.py
```

The scripts write rendered PNG outputs to `docs/figures/`. The SVGs embedded above are the repository's tracked publication figures.

## Architecture

FD-PRC combines four mechanisms in a fixed reservoir:

1. **Fibonacci-time injection** introduces inputs on a non-uniform, Fibonacci-inspired schedule.
2. **Dissipative reservoir dynamics** provide fading memory, while a healing operator is used in recovery experiments.
3. **Mirror symmetry** folds reservoir-state dynamics and is evaluated through the mirror ablation.
4. **Limit-cycle stabilization** bounds state evolution and is tested through phase-space trajectories and ablation.

Reservoir features are mapped to predictions with a linear readout. The benchmark suite also compares non-ridge alternatives rather than assuming a single readout is universally best.

## Citation

Chutiphong. (2026). *synthesis496/FD-PRC: V.2 main* (Version v1.2.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24522923

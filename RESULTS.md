# FD-PRC Benchmark Results

## Proven Core Benchmarks

### Earlier tuned single-pair memory capacity

A 32-complex-component, equal-DOF FD-PRC reservoir reached **linear/quadratic memory capacity of 18.494/5.226**, versus **9.724/3.480** for a 64-real-state ESN. This is a 1.9x linear and 1.5x quadratic advantage on one tuned Figure 8 seed pair; it is not a general guarantee. Parameters were tuned on this benchmark.

See [the memory protocol and caveats](#multi-timescale-memory-and-stability) below.

### Untuned 30-seed paired memory-capacity replication

The reproducible run in `benchmarks/04_memory_capacity_replication.py`
compares a 32-complex-component FD-PRC reservoir (64 real coordinates) with
the tanh-clipped 64-real-state ESN. Each paired seed `0..29` initializes both
models and generates their shared i.i.d. Gaussian input. Neither model is
tuned on these seeds. Both use `max_lag=40`, `n_samples=2600`, `washout=100`,
`train_fraction=0.7`, and ridge `alpha=1e-6`; the FD uses `n_qudits=8`,
`d=4`, `gamma=0.35`, `spectral_radius=0.95`, `multi_timescale=True`, and
`complex_modes=True`; the ESN uses `rho=0.9` and causal step clipping. For
each seed, the clipping threshold is the 0.999 quantile of absolute input
differences in the first 70% training prefix. The ESN's reservoir receives
the clipped input, while the capacity targets remain the original Gaussian
signal. Paired differences are FD minus ESN. Standard deviations are
population SD (`ddof=0`); ratios are ratios of the two model means.

| Capacity | FD-PRC mean ± SD | ESN mean ± SD | Paired FD − ESN mean ± SD | Mean ratio |
|---|---:|---:|---:|---:|
| Linear | 18.436444 ± 1.159970 | 10.063512 ± 0.530197 | 8.372932 ± 1.269547 | 1.832009 |
| Quadratic | 5.963583 ± 0.790235 | 3.430087 ± 0.307179 | 2.533496 ± 0.935733 | 1.738610 |

These are protocol-specific aggregate results from 30 paired initializations
and inputs; they do not establish general superiority. The earlier tuned
single-pair values above are retained for context and are a different
measurement.

### Self-Healing Fault Tolerance

Anomaly-gated healing plus the step guard was tested against a clipped, equal-DOF 64-real-state ESN under spikes and 25-step flatlines. On 30 additional simulated Mackey-Glass fault seeds, mean NRMSE for FD-PRC versus ESN was:

| Horizon | FD-PRC | Clipped equal-DOF ESN | Result |
|---|---:|---:|---|
| H=5 | 0.4196 | 0.4439 | FD-PRC lower; Holm-adjusted p=0.2669, not significant |
| H=10 | 0.4224 | 0.4844 | FD-PRC lower; Holm-adjusted p=0.0444 |
| H=20 | 0.4011 | 0.3595 | ESN lower; Holm-adjusted p=0.2353 |

H=5 and H=20 do not establish a fault-tolerance advantage, and H=10 has only limited statistical support in this synthetic protocol. Scores include clean periods, trajectory segments may overlap, and equal state DOF does not equal total model complexity.

See [the full multi-horizon protocol](#multi-horizon-fault-recovery) and [benchmark details](benchmarks/README.md).

### Edge fault streaming: 30-seed comparison

The deterministic edge-fault suite evaluates four injected faults only in the
held-out segment; training-prefix normalization, thresholds, feature scaling,
and readouts are fit without held-out data. The figures below are mean NRMSE
across 30 seeds (lower is better). Paired deltas are advanced-history FD-PRC
minus the stated comparator; negative values favor advanced-history FD-PRC.
The clipped ESN has 64 real state coordinates. These are protocol-specific
numerical measurements, not general performance guarantees.

| Fault | H | Default FD-PRC | Advanced history | Clipped ESN (64 real) | Δ history − default | Δ history − ESN |
|---|---:|---:|---:|---:|---:|---:|
| spike | 1 | 0.1522 | 0.1522 | 0.1616 | +0.0000 | -0.0094 |
| spike | 5 | 0.2351 | 0.2351 | 0.3917 | +0.0000 | -0.1566 |
| spike | 10 | 0.2367 | 0.2367 | 0.5207 | +0.0000 | -0.2840 |
| spike | 20 | 0.1650 | 0.1650 | 0.4373 | +0.0000 | -0.2723 |
| flatline | 1 | 1.1153 | 0.8145 | 0.7957 | -0.3008 | +0.0188 |
| flatline | 5 | 0.9437 | 0.7590 | 0.7552 | -0.1847 | +0.0038 |
| flatline | 10 | 0.8278 | 0.7230 | 0.7346 | -0.1048 | -0.0116 |
| flatline | 20 | 1.0184 | 0.7629 | 0.8508 | -0.2555 | -0.0879 |
| slow_drift | 1 | 0.5480 | 0.5126 | 0.6114 | -0.0354 | -0.0987 |
| slow_drift | 5 | 0.6343 | 0.6076 | 0.5673 | -0.0267 | +0.0403 |
| slow_drift | 10 | 0.9368 | 0.9255 | 0.7357 | -0.0113 | +0.1898 |
| slow_drift | 20 | 1.0591 | 1.0489 | 0.9193 | -0.0102 | +0.1296 |
| blackout | 1 | 1.0399 | 0.6800 | 0.6101 | -0.3599 | +0.0699 |
| blackout | 5 | 0.9297 | 0.7200 | 0.6688 | -0.2097 | +0.0512 |
| blackout | 10 | 0.8686 | 0.7087 | 0.6955 | -0.1599 | +0.0132 |
| blackout | 20 | 0.9474 | 0.6616 | 0.6669 | -0.2857 | -0.0053 |

On seed 0, the advanced-history healer reduces the flatline H=20
post-recovery error from **2.7767 to 0.3627**. This is a single-seed,
protocol-specific diagnostic, not a population guarantee.

#### Experimental slow-baseline ablations

Both candidates add `slow_drift=True` to advanced-history FD-PRC. Entries are
candidate mean NRMSE and its paired difference from advanced history (negative
is better). The `gate >= 0.5` variant updates the baseline only below that
gate. The stricter `gate != 0` variant freezes on any positive gate.

| Fault | H | gate >= 0.5 mean | Δ vs history | gate != 0 mean | Δ vs history |
|---|---:|---:|---:|---:|---:|
| spike | 1 | 0.1437 | -0.0085 | 0.1554 | +0.0032 |
| spike | 5 | 0.2321 | -0.0030 | 0.2388 | +0.0037 |
| spike | 10 | 0.2598 | +0.0231 | 0.2436 | +0.0069 |
| spike | 20 | 0.1905 | +0.0255 | 0.1764 | +0.0114 |
| flatline | 1 | 0.8463 | +0.0318 | 0.8186 | +0.0041 |
| flatline | 5 | 0.8076 | +0.0486 | 0.7709 | +0.0118 |
| flatline | 10 | 0.8054 | +0.0823 | 0.7254 | +0.0023 |
| flatline | 20 | 0.8451 | +0.0822 | 0.7851 | +0.0222 |
| slow_drift | 1 | 0.5057 | -0.0069 | 0.5242 | +0.0116 |
| slow_drift | 5 | 0.5891 | -0.0185 | 0.5999 | -0.0077 |
| slow_drift | 10 | 0.8178 | -0.1076 | 0.9136 | -0.0119 |
| slow_drift | 20 | 0.9401 | -0.1089 | 1.0681 | +0.0192 |
| blackout | 1 | 0.6533 | -0.0268 | 0.6896 | +0.0096 |
| blackout | 5 | 0.7294 | +0.0094 | 0.7328 | +0.0128 |
| blackout | 10 | 0.7922 | +0.0835 | 0.7137 | +0.0050 |
| blackout | 20 | 0.7942 | +0.1326 | 0.6767 | +0.0150 |

Neither ablation meets the non-regression bar. The `gate >= 0.5` version
improved slow-drift NRMSE across all four horizons:
`H=1 -0.0069`, `H=5 -0.0185`, `H=10 -0.1076`, and `H=20 -0.1089`
(paired mean differences versus advanced-history FD-PRC). It still failed the
non-regression bar because it regressed non-drift faults: spike, flatline, and
blackout. The strict `gate != 0` version additionally
freezes after warmup because the sigmoid has positive tails even on ordinary
inputs; it only improves slow-drift H=5 and H=10 and regresses elsewhere.
Both remain Python-only experiments; `export_to_c` rejects `slow_drift=True`
with `ValueError`, and this option is not promoted into C99.

### Ultra-Fast C99 Edge Engine

On one shared AMD EPYC 9V74 host class, GCC 13.3 `-O3 -march=native`, Python 3.12.3, NumPy 2.5.5, and Numba 0.68.1, the medians of seven warmed inference runs were:

| Model | 10,000 samples (ms) | Held-out RMSE (mV) | Flatline RMSE (mV) |
|---|---:|---:|---:|
| C99 FD, guarded forecast, before optimization | 7.527 | 0.06563 | 0.46912 |
| C99 FD, guarded forecast, optimized | 5.120 | 0.06563 | 0.46912 |
| Numba ESN, 32 real states | 6.416 | 0.06674 | 0.46383 |
| Numba ESN, 64 real states (equal state DOF) | 11.703 | 0.06706 | 0.43996 |

The zero-allocation C99 engine was 2.2x faster than the equal-DOF Numba ESN (5.120 ms vs 11.703 ms). `FDPRCState` is 1,360 bytes (~1.33 KiB). The optimized interpolation table occupies 20 KiB of read-only constants. Maximum C/Python difference was 2.97e-8 over 10,000 float32 inputs. These are host measurements, not MCU measurements or proof of a general speed advantage.

The inner loop combines the two sigmoid gates, removes redundant normalization
and remainder operations, and uses precomputed cubic-Hermite coefficients for
the default bounded `tanh`. The guarded ECG model's maximum absolute C/Python
difference was **2.97e-8** over 10,000 float32 inputs. Across 180 selected
multi-horizon model/seed combinations, the maximum was **1.20e-7**; all were
below 1e-6. This is a measurement on those streams, not a universal error
guarantee. The 64-state ESN had lower flatline RMSE on this record.

See [C99 edge export details](#c99-edge-export).

For the standalone C99 footprint check, GCC 13.3.0 and GNU `size` 2.42 with
C99 and `-Os` measured `sizeof(FDPRCState)` as **1,360 bytes** with
`advance_gated_history=False` and **1,384 bytes** with it enabled; combined
`.rodata + .rodata.*` was **24,456 bytes** (120 bytes below 24 KiB) for both
settings. The same models at `-O3` measured **25,032 bytes** (456 bytes above
24 KiB). Footprint results depend on compiler flags and model constants;
`CRunner` defaults to `-O3` for backward compatibility and supports `-O2` and
`-Os` as explicit alternatives. Double-precision Python/C99 parity across the `spike`,
`flatline`, `slow_drift`, and `blackout` streams had observed maximum absolute
difference **1.3313e-10**. These measurements are specific to those builds
and test streams.

## Historical & Exploratory Benchmarks

_Regenerated 2026-12-17 UTC. The original benchmark uses the legacy default reservoir; feature standardization is fit on training only and both zero-shot readouts use the same seeded projection._

```text
NRMSE (RMSE / test-target standard deviation; lower is better)
+------------------------+------------------+----------------+-------------------+---------------+----------------+
| task                   | FD-PRC Zero-Shot | FD-PRC Hebbian | FD-PRC K=30 Ridge | ESN Zero-Shot | ESN K=30 Ridge |
+------------------------+------------------+----------------+-------------------+---------------+----------------+
| Mackey-Glass (Chaotic) | 1.358943         | 0.348533       | 0.493841          | 1.682202      | 0.497283       |
| Mackey-Glass + Shock   | 2.657309         | 0.457600       | 0.675565          | 0.975666      | 0.311638       |
| NARMA-10 (Chaotic)     | 1.514723         | 0.968492       | 1.001485          | 1.304783      | 1.077203       |
| NARMA-10 + Shock       | 6.222899         | 1.011894       | 1.156298          | 1.198297      | 0.962619       |
+------------------------+------------------+----------------+-------------------+---------------+----------------+
```

## Mirror and Gaussian-envelope shock experiment

`python -m experimental.benchmark_mirror_shock` compares four opt-in settings on
five seeds (0–4) for simulated Mackey–Glass and the repository's NARMA-10
output series. Each series has 600 samples and noise SD 0.03. It is normalized
using its first 100 samples. A 32-complex-component multi-timescale reservoir
with complex modes, no healing, a training-only feature scaler, and a ridge
readout (`alpha=10`) are fitted on clean feature rows 0–448 and clean
next-sample targets 1–449. The held-out inputs receive impulses of +1, −1,
+1 in original signal units at indices 470, 510 and 550, plus a +0.3 offset
from index 530 onward. Predictions are scored against the **clean**
next-sample targets. Clean and corrupted trajectories use the same fitted
readout and identical initial state. NRMSE divides by the clean held-out
target SD; values are mean ± population SD across seeds.

| Task | Mode | Clean NRMSE | Corrupted NRMSE | Mean paired increase |
|---|---|---:|---:|---:|
| Mackey–Glass | Baseline | 0.2123 ± 0.0098 | 0.7236 ± 0.0342 | 0.5113 |
| Mackey–Glass | Mirror | 0.2096 ± 0.0140 | 0.7254 ± 0.0426 | 0.5158 |
| Mackey–Glass | Envelope | 0.2169 ± 0.0115 | 0.6952 ± 0.0215 | 0.4783 |
| Mackey–Glass | Mirror + envelope | 0.2171 ± 0.0116 | 0.6926 ± 0.0205 | 0.4756 |
| NARMA-10 | Baseline | 0.8352 ± 0.0396 | 1.3654 ± 0.3151 | 0.5302 |
| NARMA-10 | Mirror | 0.8326 ± 0.0389 | 1.3916 ± 0.3080 | 0.5591 |
| NARMA-10 | Envelope | 0.8354 ± 0.0416 | 1.4421 ± 0.3381 | 0.6067 |
| NARMA-10 | Mirror + envelope | 0.8329 ± 0.0408 | 1.4733 ± 0.3092 | 0.6403 |

Mirror alone is slightly worse on both corrupted scores; the envelope and
combined mode improve Mackey–Glass here but worsen NARMA-10. Five seeds and
one combined fault pattern do not support general robustness claims or
separate the effects of impulses and offset. Mackey–Glass seeds vary its
additive noise and reservoir initialization, not the underlying trajectory;
NARMA seeds also change its generated input. Input faults
affect the driven strand and the explicit input-delay features, so the exact
paired-state cancellation tested at the projection does not guarantee their
removal. This differs from the original table's regime-shift protocol, split,
healer and readouts; the scores are not directly comparable. NARMA is used
here as an output-series prediction task, not standard NARMA input-to-output
benchmarking.

## Multi-timescale memory and stability

The opt-in `multi_timescale=True` uses `gamma=0.35`, `spectral_radius=0.95` and 16 four-level blocks (64 complex state components). The additional `complex_modes=True` selects damped phase-diverse dynamics and exposes scaled real and imaginary quadratures plus power. Capacity uses 2,600 Gaussian inputs, 100 washout steps, lags 1–40 and held-out squared correlations; no explicit `collect` delay features are used. The reservoir's existing Fibonacci-tap input conditioner is used in each FD mode. The conditional Lyapunov estimate uses 1,200 Gaussian inputs with a 200-step transient. Values are per step, not a proof of global stability. Run `python scripts/fig8_autonomous_attractor.py` to reproduce this table.

| Reservoir seed / input seed | Mode | Linear capacity | Quadratic capacity | Conditional Lyapunov |
|---|---|---:|---:|---:|
| 7 / 11 | Legacy | 0.047 | 0.067 | -0.015 |
| 7 / 11 | Multi-timescale | 2.623 | 0.923 | -0.050 |
| 7 / 11 | Complex modes | 32.133 | 11.237 | -0.029 |
| 42 / 0 | Legacy | 0.057 | 0.044 | -0.013 |
| 42 / 0 | Multi-timescale | 2.650 | 0.628 | -0.051 |
| 42 / 0 | Complex modes | 31.696 | 10.299 | -0.029 |
| 123 / 13 | Legacy | 0.042 | 0.061 | -0.010 |
| 123 / 13 | Multi-timescale | 2.365 | 1.188 | -0.050 |
| 123 / 13 | Complex modes | 32.186 | 11.540 | -0.029 |

For the seed 7 / 11 protocol in Figure 8, the 64-real-state ESN yields linear capacity 9.724 and quadratic capacity 3.480. The optimized FD mode uses 64 **complex** components (128 real coordinates before normalization), not 64 real states, so this is not an equal-degrees-of-freedom comparison. Both produce 192 direct readout features.

**Equal-DOF comparison.** `scripts/fig8_autonomous_attractor.py` also runs a 32-complex-component FD (`n_qudits=8`, 64 real coordinates, complex modes, same seeds and protocol) against the 64-real-state ESN. FD-PRC reaches linear/quadratic capacity **18.494/5.226** versus **9.724/3.480** for the ESN, so the advantage persists at equal real degrees of freedom but is smaller than the 64-complex comparison (about 1.9×/1.5× rather than 3.3×/3.2×). It is one seed pair, and parameters were tuned on this benchmark. For the optimized FD, the lag-40 linear squared correlation is 0.361; with `delay_taps=()` its total linear/quadratic capacities are 35.192/31.936 on this seed. State norms remained 1 and both initial-state trajectories converged on the three tested streams; these observations are empirical and the parameter choices were tuned on this benchmark.

## Simulated sensor blackout

`scripts/fig9_sensor_blackout.py` uses one seeded noisy Mackey-Glass stream, a 20-step input blackout and three signed amplitude-5 impulses. Both models receive the same corrupted input and one-pass Hebbian updates; clean next-step targets are revealed after each prediction, including during the blackout. This supervised simulation is not an unsupervised or physical-hardware demonstration. FD-PRC uses 32 complex state components, multi-timescale dynamics, and healing; the ESN uses 32 real components.

Post-blackout NRMSE covers the 200 targets following the first clean input; its denominator is the standard deviation of those clean targets. Recovery is the first completed 10-step window whose mean absolute error is at most 1.5 times that model's own clean 100-step pre-blackout MAE; timing starts at the target after the first restored input.

| Model | Baseline MAE (normalized input units) | Post-blackout NRMSE | Recovery |
|---|---:|---:|---:|
| FD-PRC + healing | 0.187 | 0.213 | 10 steps |
| Standard ESN | 0.149 | 0.217 | 20 steps |

These are single-seed results, not evidence that healing alone caused the difference or that the comparison generalizes.

## Blind 25-step sensor blackout

`scripts/fig10_blind_blackout.py` evaluates 20 seeded, shifted windows of a simulated Mackey–Glass trajectory. Each has sensor noise with standard deviation 0.02 and three seeded-sign amplitude-5 impulses before the outage. The sensor is zeroed for 25 steps; the outage is assumed **known**, and each estimator substitutes its own previous prediction for the missing measurement. Neither model receives ground-truth labels or blackout measurements during rollout. Ridge readouts and feature scalers are fitted once on the same initial 700 noisy observations, before the impulses, and remain frozen.

NRMSE is the blackout RMSE against the unperturbed signal divided by the training sensor's standard deviation. FD-PRC uses 32 complex components, `multi_timescale=True`, and `limit_cycle_feedback=0.1`; its ablation only disables healing. Adaptive healing observes the pre-blackout history, then is paused during the known outage so it neither changes the free-running states nor learns from self-generated predictions. The ESN column has 32 real components, so equal component counts do not imply equal real degrees of freedom; the added **equal-DOF** column uses a 64-real-state ESN, matching the 32 complex (64 real) FD coordinates. All estimators receive identical observations and use the same readout and feedback protocol.

| Model | NRMSE mean ± population SD | Healed FD wins / 20 | Paired p-value |
|---|---:|---:|---:|
| FD-PRC + adaptive healing | 0.726 ± 0.455 | — | — |
| FD-PRC without healing | 0.957 ± 0.493 | 15 | 0.003202 |
| ESN (32 real) | 0.709 ± 0.437 | — | — |
| ESN (64 real, equal DOF) | 0.686 ± 0.468 | 10 | 0.746273 |

The p-values are **two-sided exact paired sign-flip tests** on mean NRMSE differences, enumerating all 2²⁰ sign assignments, without multiple-comparison adjustment. Wins use strictly lower NRMSE; there were no ties. Seeds are 3, 11, 21, 42, 99, 0, 1, 2, 4–10 and 12–16; the first five are the previously reported trials, so this is not a preregistered independent replication. The input gate detects 60/60 injected impulses. Unlike the earlier five-seed result, the 20-seed comparison does **not** show an advantage over the equal-DOF ESN. The small p-value against the unhealed ablation is exploratory: shifted windows overlap, share one simulated dynamical system, and may not be independent or satisfy sign-exchangeability. Neither result establishes general or physical-hardware performance. The bounded feedback map is not by itself proof of a limit-cycle attractor. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/fig10_blind_blackout.py` to print per-seed scores and regenerate Figure 10.

## Adaptive shock recovery

Figure 3 uses a single noisy sine sequence and a +15 input impulse 20 steps after the split. The input gate detects the impulse and smoothly blends it toward the prior local-polynomial forecast in both delay paths. Using the same ridge protocol, mean absolute prediction error over the first 20 predictions starting at the shock is 0.1234 without healing and 0.0995 with adaptive healing. This single-sequence result does not establish a general advantage.

## Synthetic ECG illustration

`examples/ecg_denoising.py` generates a synthetic P-QRS-T-like waveform at 100 Hz with sinusoidal baseline wander, Gaussian noise and four signed motion spikes in the held-out portion. A multi-timescale FD reservoir and adaptive healer process the stream; the scaler and supervised one-pass Hebbian readouts fit only the first 1,000 paired clean/noisy samples. The input gate uses the prior feature row's one-step-ahead readout forecast, with local polynomial extrapolation as its fallback, and learns a robust EMA of absolute prediction innovations (`alpha=0.02`, `k=10`). For seed 42, all four injected spikes are detected, with no additional gate events on the normal waveform; one spike coincides with a normal QRS peak. Held-out RMSE is 0.1275 for the corrupted input and 0.0926 for the prediction (arbitrary amplitude units). This is a single synthetic, nonclinical illustration, not evidence of real-world or medical performance.

## MIT-BIH real ECG with injected faults

`experimental/mitbih_benchmark.py` uses record 100, lead MLII, first 10,000 samples at 360 Hz, from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) and its `atr` beat annotations. The first 5,000 samples are training, the remaining 5,000 held out. The original patient recording is the reference, not a proven noise-free signal. Seed 42 adds Gaussian noise (SD 0.035 mV) and 0.035 mV, 0.3 Hz baseline wander to the whole stream. Only the test set receives six signed three-sample `[1, 2, 1]` mV motion-like impulses (one centered on an annotated heartbeat) and three 15-sample zero flatlines (one centered on a heartbeat). These are simulated faults, not measured motion artifacts.

Each method receives the same corrupted stream and is trained with paired reference samples from the same patient, with no test labels or fault masks supplied to the model. The FD configurations use 32 complex components, multi-timescale and complex modes; the ESN has 32 real states. Both `collect` representations have 46 readout features (32 folded state features, ten causal input delays, four products), but equal feature count does not mean equal internal degrees of freedom. Feature scalers and ridge readouts are fitted only on training rows and frozen. Each healed model uses **one** continuously evolved FD reservoir with separate same-step and one-step-ahead ridge readouts. During training, the gate forecast is the previous accepted input; after training the forecast comes from the previous feature row. Both readouts and the scaler fit training rows only. The causal 10-tap ridge uses the same scaler and ridge regularization but no reservoir. None of the methods receives an outage flag or a reference value during an outage.

For the held-out portion, the innovation gate also requires a sufficiently large instantaneous change from the previous accepted input. The threshold is the 99.9th percentile of absolute successive differences in the 5,000 observed training samples (0.4470 mV here), frozen before test; the soft gate is the minimum of the original innovation sigmoid and the step-change sigmoid. Training uses the original gate; the flatline detector remains independent. This guard is opt-in in `HealingLayer` and can be exported to C as a fixed threshold. It may miss small or slowly developing faults and is sensitive to training contamination or distribution shifts. It is not a physiological classifier.

The original innovation-only gate flagged just **1/45** flatline samples. The opt-in detector compares raw samples to the start of a run with tolerance `1e-6` mV. After three consecutive nearly identical values, the hybrid matches the 64 accepted pre-outage samples against histories from the **training portion only** and averages the next 32 clean training targets from the 20 nearest histories. The appropriate sample of that training-derived template substitutes the sensor value and is also the reported output during detected flatlines; it drives the FD state, too. After the template horizon, the method falls back to a one-step reservoir forecast blended 25% with 75% of the forecast at the start of the flatline. The first two samples cannot be retrospectively recovered. The spike-only ablation uses the shared-state forecast protocol without flatline detection or template repair. Flatline detection is off by default in `HealingLayer`; constant physiological signals or quantization may cause false alarms, and this exact-flatline simulation does not assess noisy dropouts.

The template length and neighbor count were explored **only within the first 5,000 samples**, using an inner split at sample 2,800 and 61 regularly spaced validation windows. On idealized 15-sample windows (ignoring the detector's two-sample delay), 64-sample histories and 20 neighbors gave 0.0778 mV RMSE, versus 0.2347 mV for holding the previous sample. One neighbor scored 0.0745 mV; 20 were chosen to average noise rather than select the lowest validation score. Reproduce the study with `python -m experimental.mitbih_benchmark --offline --validate-templates`. This single-patient validation is not independent clinical evidence. The template is an additional supervised model, not an emergent property of FD healing; the ESN baseline does not receive this template prior. Thus the comparison measures a hybrid system against a plain ESN, not the isolated advantage of FD dynamics.

One offline run on a shared AMD EPYC 9V74 CPU, Python 3.12.3, NumPy 2.5.5 and Numba 0.68.1, with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1`:

| Model | Held-out RMSE (mV) | SNR improvement (dB) | Flatline RMSE (mV) | Total time (ms) |
|---|---:|---:|---:|---:|
| FD + healing + training templates | 0.0511 | 6.26 | 0.1757 | 20.1 |
| FD + healing, spike-only gate | 0.0667 | 3.95 | 0.4580 | 20.4 |
| FD without healing (Python) | 0.0718 | 3.31 | 0.4549 | 253.7 |
| Standard ESN (Numba) | 0.0667 | 3.94 | 0.4638 | 8.8 |
| Causal 10-tap ridge | 0.1158 | -0.84 | 0.4548 | 1.4 |
| Corrupted input | 0.1051 | 0.00 | 0.4740 | <0.1 |

SNR improvement is `10 log10(input error MSE / output error MSE)` on the held-out set. Flatline RMSE covers all 45 missing samples. The table shows one **warmed** wall-clock measurement including model setup, calibration, all 10,000 feature rows, training and inference; data loading, corruption, scoring, plotting and JIT compilation are excluded. Both healed FD and ESN use Numba kernels; unhealed FD uses Python. Compilation and startup are additional. The compiled FD is **not faster** than the equivalently compiled ESN. Timings vary with hardware, caching and threading.

The detector flags **39/45** outage samples (13 per outage), with **0** other held-out samples flagged. Per-outage RMSE is **0.2308 mV** for the flatline covering an annotated beat and **0.1198/0.1581 mV** for the other two. Aggregate flatline RMSE rises slightly versus the original gate (0.1757 versus 0.1720 mV); the training-template hybrid does not establish reliable recovery or beat preservation.

With the original gate, 18/67 flagged samples were spikes (precision **0.269**, recall **1.000**). Nine non-fault alarms clustered around steep QRS regions: a lagging forecast made the innovation large, and once rejected, subsequent normal samples could sustain the forecast error. The remaining non-spike flags included all 39 detected flatline samples and one other dropout sample. The calibrated gate flags 18/57 as spikes (precision **0.316**, recall **1.000**); the 39 remaining flags are the independently detected flatlines. If flatline detections are excluded from the spike-alarm denominator, spike precision changes from **18/28 = 0.643** to **18/18 = 1.000**. This is a separate metric, not a redefinition of the original precision. The guarded hybrid's held-out RMSE improves from **0.0586 to 0.0511 mV**. Of 15 annotated held-out beats with no spike or dropout within ±18 samples (50 ms), the innovation gate flags one with the original criterion and none with the guard. This beat-level measure is distinct from sample-level spike metrics. One patient, one seed, same-record supervised training and large simulated faults cannot establish generalization, arrhythmia preservation, or clinical safety.

Run `python -m pip install -e ".[realdata,accelerated]"` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python -m experimental.mitbih_benchmark --offline --backend numba`; add `--legacy-gate` for the original gate, or omit `--backend numba` for the NumPy/Python implementation. If WFDB or PhysioNet is unavailable, the script warns and uses the same 10,000 samples and annotations in `examples/mitbih_100_excerpt.npz` (SHA-256 `d07c673f02a2aaca51559463004628d91a8798aaebc99f757aa4a6d744f11f70`). This run used the offline excerpt.

The excerpt contains information from the MIT-BIH Arrhythmia Database, made available under the [Open Data Commons Attribution License 1.0](https://physionet.org/content/mitdb/view-license/1.0.0/). It was extracted from record 100's waveform and annotations, obtained through a [public mirror](https://github.com/Bala93/ECG_ArrhythmiaDetection/tree/master/data/mitdb); the authoritative source is PhysioNet. Cite Moody GB and Mark RG, “The impact of the MIT-BIH Arrhythmia Database,” *IEEE Engineering in Medicine and Biology* 20(3), 45–50 (2001), [doi:10.13026/C2F305](https://doi.org/10.13026/C2F305), and Goldberger et al., “PhysioBank, PhysioToolkit, and PhysioNet,” *Circulation* 101, e215–e220 (2000), [doi:10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215).

### Frozen-source cross-record protocol and offline controls

`python -m experimental.mitbih_benchmark --cross-record` fits the feature scaler, one-step and same-step ridge readouts, and step-change threshold using **only the first 5,000 observed/reference pairs of record 100**. With WFDB and network access, it loads the first 10,000 MLII samples of records 101, 103 and 105 as independent targets. Each starts a fresh reservoir and adaptive healer; frozen parameters are never fitted to target data, although reservoir normalization and healer statistics adapt causally to target observations. It uses no template bank or target labels in inference. The first 1,000 target samples warm the state; the remaining 9,000 are scored against the original recording after seeded synthetic faults are added. Beat annotations determine fault placement and are not input features. Spike precision below counts flatline alarms as non-spike flags. The protocol is a zero-retraining **state-adaptive** transfer, not a fully fixed-state or template-hybrid evaluation.

PhysioNet DNS and WFDB were unavailable in this run; **no independent-record or cross-subject result was obtained**. `--offline --cross-record` instead uses three deterministic amplitude/offset/time-shifted controls derived only from the held-out last 5,000 samples of record 100, repeated twice. These are not new patients or independent physiological recordings:

| Target control | Model RMSE (mV) | Corrupted input RMSE (mV) | Flatline RMSE (mV) | Spike precision / recall |
|---|---:|---:|---:|---:|
| Synthetic shift A, gain 0.8, offset +0.10 | 0.06312 | 0.07984 | 0.43278 | 18/58, 18/18 |
| Synthetic shift B, gain 1.2, offset −0.10 | 0.13379 | 0.08597 | 0.57227 | 18/57, 18/18 |
| Synthetic shift C, gain 1.0, offset +0.20 | 0.08313 | 0.08178 | 0.52981 | 17/56, 17/18 |

These controls show that the frozen model can perform worse than the corrupted input under a distribution shift; they do not measure cross-patient generalization, arrhythmia safety or confidence intervals. Actual records, multiple patients, varied artifacts and independently selected parameters are needed before making those claims.

## Quantum circuit simulation and IBM hardware run

`experimental/quantum_benchmark.py` uses four qubits. The original fresh-circuit models reset and re-encode qubit 0 and measure all four qubits per input; their output contains four measured Z expectations and 16 basis probabilities, and **no quantum state persists between inputs**. A matched two-readout fresh variant measures only qubits 0 and 1 and adds memory-to-readout CNOTs. The persistent variant uses the same two-readout gate layer in one time-ordered dynamic circuit: it measures qubits 0 and 1 at each step, resets those readout qubits before the next step, and leaves qubits 2 and 3 unmeasured and unreset. The latter can retain quantum coherence within each shot and influence later measurements, although measurement backaction and noise can destroy it. Both two-readout variants produce two Z expectations and four joint probabilities. All variants also receive classical delays 0–3; the comparison does not isolate a pure quantum-memory contribution.

Each condition uses **1,024 shots**, including the noise-free-gate reference. In fresh mode these are 1,024 shots for each separate input circuit; persistent mode uses 1,024 complete 240-step trajectories, marginalizing the recorded readout bits at each step. The noisy Aer model composes 0.1% one-qubit and 1% two-qubit depolarizing errors with T1 = 100 µs, T2 = 80 µs thermal relaxation for 50 ns / 300 ns gates, plus symmetric 2% readout errors. These are illustrative parameters, not measured device calibration. Adaptive healing screens classical inputs before submission and applies its state correction to square-root count frequencies after sampling; it does **not** act on the QPU, recover coherence, perform quantum error correction, or reconstruct phase information.

Both persistent comparisons explicitly insert a 1,000 ns memory idle after each measurement except the last, split into two 500 ns delays. Each delay has thermal relaxation and a coherent static Z rotation of 0.12 rad; the golden variant applies `X` after each half when `(t * phi) % 1 >= 1 / phi`, where `phi = (1 + sqrt(5)) / 2` and `t` is zero-based. This selects 91 of 239 windows. Two X pulses refocus ideal static Z rotation in a selected window, but do not cancel general T1/T2 relaxation or time-varying noise. They also incur modeled one-qubit gate errors and 50 ns gate duration per pulse, so total physical elapsed time is not equal to the no-pulse baseline. The window follows measurement; it is not a realistic synchronized measurement/reset latency model. Fresh circuits have no persistent-memory idle. The API defaults to no added idle without echo and 1,000 ns with echo; explicitly set the same `memory_idle_ns` for comparisons.

The target is the next sample of one simulated Mackey–Glass series, normalized using only the first 160 points. Sensor inputs have seeded Gaussian noise (SD 0.04), two held-out signed amplitude-4 spikes, and a five-sample zero flatline. A separate ridge readout and scaler per model fit features at indices 0–158 and clean targets 1–159 only; the 80 held-out predictions correspond to input indices 160–239 and targets 161–240. No test targets, fault masks, or future statistics are used in inference. The same deterministic input corruptions and simulator shot seeds are used across conditions.

| Model | Held-out RMSE (training-normalized) |
|---|---:|
| Ideal finite-shot | 0.45964 |
| Noisy | 0.60475 |
| Noisy + classical adaptive healing | 0.49017 |
| Noisy fresh, 2 readout qubits | 0.74247 |
| Noisy persistent, 2 readout qubits | 0.81745 |
| Noisy persistent + golden echo, 2 readout qubits | 0.82714 |
| Noisy persistent + classical adaptive healing, 2 readout qubits | 0.78220 |

In this single seeded simulation the original healed input gate flags 2/2 injected spike samples and 3/5 flatline samples. Golden echo is slightly worse than persistent memory without echo, and both perform worse than the fresh two-readout model; this is not evidence of a general disadvantage or advantage. Healing and no-healing receive identical raw inputs but encode different accepted inputs, so the comparison does not isolate a correction of quantum noise. These simulation results are not evidence of QPU performance, quantum advantage or general robustness.

### Live IBM Quantum run

`python -m experimental.quantum_benchmark --ibm` was run once on IBM Quantum backend `ibm_fez` (open-instance), using four qubits, 1,024 shots, 160 training input steps and 80 held-out test input steps. All 240 fresh-mode circuits were submitted in one SamplerV2 batch job.

| Model | Held-out RMSE (training-normalized) | Runtime |
|---|---:|---:|
| IBM QPU + classical adaptive healing (`ibm_fez`) | 0.46980 | 123.54 s total |

The classical input gate detected 2/2 injected spike samples and 3/5 flatline samples. This is a **single hardware run**, not a repeated or statistically characterized result. Healing gates classical inputs before submission and post-processes measured counts; it does not correct hardware errors. The result is not evidence of quantum advantage or general performance.

Persistent mode requires the whole input stream before circuit submission; it cannot retain quantum state across calls, and there is no measurement-driven classical feedback during execution. Its circuit depth and classical-bit count grow with stream length. Finite-shot estimates at earlier steps can change when a later circuit suffix changes because simulator sampling/transpilation depends on the whole circuit, even though the pre-measurement circuit prefix is causal. Reproduce the simulation with `python -m pip install -e ".[quantum]"` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experimental.quantum_benchmark`. The simulation used Qiskit 2.6.3, Aer 0.18.4 and IBM Runtime 0.52.1. The optional `--ibm [--backend NAME]` path requires `IBM_QUANTUM_TOKEN`, uses Runtime SamplerV2 and submits all 240 fresh-mode circuits in one job; it may incur queue delays or charges. Persistent-mode Runtime execution was exercised only on a local fake backend, **not on live hardware**; actual backend dynamic-circuit support, limits, hardware errors and results may differ.

## C99 edge export

`examples/edge_c_benchmark.py` uses the bundled record 100 excerpt and the same corruption and 5,000/5,000 split described above. A fresh complex FD reservoir and adaptive, flatline-aware healer generate training features; a feature scaler and same-step ridge readout are fitted only on the first 5,000 paired samples. The exported model is then reset and streamed from the beginning. The first variant uses the healer's local polynomial extrapolation; the other variants export a one-step-ahead ridge readout (row `t` predicts clean sample `t+1`, shared scaler, refit twice on its own closed-loop training features) whose previous-step forecast replaces the extrapolation in the C healer. They do not use the prior benchmark's external forecast or training-derived template bank. Their accuracy is consequently not interchangeable with that hybrid. No fault mask or held-out target is used in inference.

The guarded variant exports the 99.9th percentile of absolute successive changes in the first 5,000 float32-quantized observations (0.446992 mV). It uses the same scaler and readouts fitted for the unguarded model, isolating the guard's effect. Unlike the preceding MIT-BIH benchmark, which enables the guard only after training, this C model uses the frozen threshold from the first replayed input, as does its Python reference. This is offline calibration on the training segment, not online threshold estimation.

On a shared AMD EPYC 9V74, GCC 13.3, `-std=c99 -O3 -march=native`, Python 3.12 and single-threaded BLAS/Numba, one run yielded:

| Model | Held-out RMSE (mV) | Flatline RMSE (mV) | 10,000-sample inference (ms) |
|---|---:|---:|---:|
| C99 FD + local adaptive healing | 0.28635 | 0.45152 | 10.329 |
| C99 FD + ridge-forecast healing | 0.08240 | 0.50745 | 12.346 |
| C99 FD + ridge forecast + flatline damping (libm `tanh`) | 0.07108 | 0.46916 | 12.243 |
| C99 FD + ridge forecast + flatline damping (table `tanh`) | 0.07108 | 0.46916 | 7.609 |
| C99 FD + ridge forecast + damping + step guard (table `tanh`) | 0.06563 | 0.46912 | 7.557 |
| Numba ESN (32 real states) | 0.06674 | 0.46383 | 6.131 |
| Python FD + local adaptive healing | 0.28635 | 0.45152 | 415.525 |
| Python FD + ridge forecast + damping + step guard | 0.06563 | 0.46912 | 768.375 |

C and ESN times are medians of seven warmed runs; Python is one run. All three are inference-only with fitted weights and a fresh state, including feature scaling and readout. C timing includes bulk ctypes transfer; Python includes creation of fresh copies. Training, data loading, compilation, JIT compilation and scoring are excluded. The earlier **8.8 ms** ESN result includes setup and training and is not directly comparable. In this historical run the C engine was slower than the 32-real-state ESN, which is not an equal-DOF comparison; see the optimized measurements below. Its guarded flatline RMSE was slightly worse, although held-out RMSE was slightly lower on this single record. Of the samples flagged by the unguarded and guarded Python reference gates, 18/68 and 18/57 are spikes respectively; excluding independently detected flatlines these are 18/29 and 18/18, with 18/18 spike recall for both. These counts are from Python, not instrumented C. The guard may miss smaller or gradual faults; the benchmark does not establish a general advantage. Timings are host-specific and do not establish MCU performance.

With float32-quantized inputs, maximum absolute C/Python output difference over all 10,000 samples was **3.37e-7** for the guarded table model and **3.96e-7** for the unguarded table model, below 1e-4. This is numerical equivalence, not a claim of bitwise identity. The generated `FDPRCState` was **1,360 bytes** (1.33 KiB); the guarded host shared-library file was **27.98 KiB**, not an MCU firmware image. The state alone is not total RAM: caller stack, math-library usage, startup, ABI and other application data are excluded. Constants and code use additional flash. A microcontroller build and target-specific RAM, binary size and timing have not been measured.

The generated C source has no heap allocation and uses C99 plus `<math.h>`. It supports only fresh 32-component complex multi-timescale reservoirs with no limit-cycle feedback, positive nonempty input delays up to 256, a fresh adaptive healer, and fitted 46-feature scaler and scalar ridge readout. An optional fixed `input_step_threshold` uses the previous accepted input, while flatline detection remains independent. It fixes the Python step size at the `collect` default 0.1 and uses float I/O with double internal state. Unsupported configurations are rejected. Compile and test with your target's math library and compiler; `CRunner` is a host-only convenience. Reproduce the host comparison with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python examples/edge_c_benchmark.py`; install the optional `accelerated` extra for the ESN comparison, and pass `--output-dir model` to retain the generated source and header.

### Optimized host run (2026-12-18)

On the same shared AMD EPYC 9V74 host class, GCC 13.3 with `-O3
-march=native`, Python 3.12.3, NumPy 2.5.5 and Numba 0.68.1, the same
single-record protocol produced the following medians of seven warmed
inference runs:

| Model | 10,000 samples (ms) | Held-out RMSE (mV) | Flatline RMSE (mV) |
|---|---:|---:|---:|
| C99 FD, guarded forecast, before optimization | 7.527 | 0.06563 | 0.46912 |
| C99 FD, guarded forecast, optimized | 5.120 | 0.06563 | 0.46912 |
| Numba ESN, 32 real states | 6.416 | 0.06674 | 0.46383 |
| Numba ESN, 64 real states (equal state DOF) | 11.703 | 0.06706 | 0.43996 |

Both ESNs are ungated and use 46 collected features with a fitted scaler and
readout; the FD model additionally runs adaptive healing and a forecast
readout. These are different model implementations, and the 32-state result
is included only to compare with the historical timing. They are host
measurements, not MCU measurements or proof of a general speed advantage.
The 64-state ESN had lower flatline RMSE on this record.

The inner loop combines the two sigmoid gates, removes redundant
normalization and remainder operations, and uses precomputed cubic-Hermite
coefficients for the default bounded `tanh`. The guarded ECG model's maximum
absolute C/Python difference was **2.97e-8** over 10,000 float32 inputs.
Across the 180 selected multi-horizon model/seed combinations, the maximum
was **1.20e-7**; all were below 1e-6. This is a measurement on those streams,
not a universal error guarantee: float32 output rounding and sensitive
closed-loop threshold decisions can produce larger differences elsewhere.
To repeat the table-path check, run `benchmarks/03_multistep_ablation.py
--fast-tanh` for seeds 0–29 and again with `--seed-start 30` for seeds 30–59.

`FDPRCState` remains **1,360 bytes**; it is not total RAM. The interpolation
coefficients occupy **20 KiB** of read-only constants (previously 648 bytes
for the table); the guarded host shared library was **47.88 KiB** versus
27.98 KiB in the historical run. Actual flash/RAM placement, stack use,
latency and power must be measured on the target. Use `fast_tanh=False` for
libm `tanh` without the coefficient table, with a different speed tradeoff.

# Fault-recovery benchmark

## Memory-capacity replication

Run the 30-seed paired comparison from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python benchmarks/04_memory_capacity_replication.py --seeds 30 \
  --output memory-capacity.json
```

Seeds are the integers `0..seeds-1`. Each seed is used for both model
initializations and the shared Gaussian input. The fixed FD model has 32
complex components (64 real coordinates), with `n_qudits=8`, `d=4`,
`gamma=0.35`, `spectral_radius=0.95`, and complex multi-timescale dynamics.
Its comparison is a 64-real-state tanh ESN with `rho=0.9` and causal step
clipping. The clipping threshold is calibrated for each seed as the 0.999
quantile of absolute differences in the first 70% of the Gaussian input; the
clipped stream drives the ESN, while the original Gaussian signal remains the
capacity target. Both use 40 lags, 2,600 samples, 100 washout samples, a 70/30
chronological split, and ridge `alpha=1e-6`. There is no parameter tuning on
these 30 seeds.

The JSON contains each seed's model scores and paired differences, the
summary means and population standard deviations (`ddof=0`), ratios of model
means, and the complete protocol. The aggregate values are recorded in
[`../RESULTS.md`](../RESULTS.md); the earlier tuned Figure 8 single-pair
measurement is a separate protocol and is not part of this replication.

## Fault-recovery benchmark

Run the 30-seed benchmark from the repository root:

```bash
python -m pip install -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/02_fault_recovery.py --output fault-recovery.json
```

`--seeds` and `--permutations` can reduce the workload for a smoke test. The
default uses seeds 0–29 and 100,000 sign flips per comparison. JSON records
per-seed scores, event boundaries, recovery outcomes and test results.

## Protocol

Each seed chooses an offset into the repository's deterministic Mackey–Glass
trajectory and adds independent Gaussian sensor noise (SD 0.02 in original
units). The first 900 of 1,800 samples are fault-free training data. Training
sensor mean and standard deviation normalize both sensor and clean supervised
targets. In the test portion, six randomly jittered, separated events consist
of four single-sample signed spikes (3.5–5 training standard deviations) and
two 25-sample flatlines held at the preceding sensor value. Every model sees
the same corrupted stream and is not given the fault locations.

The FD model has 32 complex components (64 real state coordinates), complex
multi-timescale dynamics, adaptive healing, a three-sample flatline detector
and a step guard. Its one-step gate forecaster is trained on the training
prefix; the flatline forecast is damped by 0.25. Both the guard and the
clipped ESN use the 99.9th percentile of absolute training sensor steps as
their threshold. The 64-real-state ESN is run once on raw observations and
once with a simple causal step clip against the last accepted input; clipping
is not a flatline detector. All use the same 46-feature collection, a
training-only scaler and ridge regularization. FD also uses a separate
one-step ridge for its healer, so equal state DOF does not mean equal total
model complexity.

For each horizon, a separate direct ridge readout maps features after observing
time `t` to the clean supervised target at `t + H`. All training labels occur
before the test boundary. There is **no recursive H-step rollout**: new sensor
observations, including faults, continue to enter between forecast origins.
NRMSE is RMSE across all held-out origins with all three horizons available,
divided by the training sensor SD. Thus it includes healthy periods as well as
faults and is not an outage-only score.

For each event and horizon, recovery begins at the first forecast origin
after the fault ends. It is the first delay for which five consecutive
absolute forecast errors are at most 0.5 training SD. If no such run starts
within 60 post-fault origins, the event is right-censored at 60. The reported
restricted mean assigns 60 to censored events; recovered counts are shown
separately for spikes and flatlines. A delay of zero means the first five
post-fault forecasts satisfy the criterion, not instantaneous detection.

The statistical unit is the seed, not the individual fault. For each horizon
and ESN comparator, a two-sided paired Monte Carlo sign-flip test compares
per-seed NRMSE differences; p-values use the +1 correction and Holm adjustment
over all six comparisons. These are exploratory tests, not evidence of
general superiority. The trajectory segments can overlap because the source
series is deterministic; 30 seeded offsets, models and faults are not 30
independent physical systems or a broad distribution of chaotic signals.

## Example 30-seed run

Python 3.12.3, NumPy 2.5.5, 100,000 sign flips. NRMSE values are mean ±
population SD; recovery values are restricted mean steps after each event.
All 120 spikes and 60 flatlines per model and horizon recovered within the
60-step window under the criterion above. The
[full per-seed log](02_fault_recovery_results.txt) is included.

| H | Model | NRMSE | Spike recovery | Flatline recovery |
|---|---|---:|---:|---:|
| 5 | FD + healing | 0.4008 ± 0.0767 | 0.38 | 14.10 |
| 5 | ESN | 0.5320 ± 0.0804 | 9.14 | 10.00 |
| 5 | ESN + clipping | 0.4554 ± 0.0760 | 4.67 | 11.40 |
| 10 | FD + healing | 0.4016 ± 0.0730 | 0.53 | 15.97 |
| 10 | ESN | 0.6064 ± 0.0637 | 11.33 | 13.43 |
| 10 | ESN + clipping | 0.4979 ± 0.0559 | 6.52 | 13.00 |
| 20 | FD + healing | 0.4231 ± 0.1115 | 0.00 | 13.22 |
| 20 | ESN | 0.4222 ± 0.0949 | 5.36 | 6.70 |
| 20 | ESN + clipping | 0.3832 ± 0.1037 | 0.66 | 7.62 |

Holm-adjusted p-values for FD versus the raw/clipped ESN were
0.00006/0.00006 at H=5, 0.00006/0.00006 at H=10, and 0.95927/0.01800 at
H=20. At H=20 the clipped ESN had lower mean NRMSE. These Monte Carlo results
and their interpretation are subject to the dependence and protocol
limitations above.

## H=20 diagnosis and exportable ablation

The original benchmark used distinct scalers for the gate and output
readouts. The C99 exporter accepts only **one shared scaler**, so that
historical FD baseline cannot be exported exactly as written. The new
ablation uses a shared scaler for both readouts and checks the generated C
against Python. The original baseline is retained only for comparison.

On seeds 0–29, the original H=20 mean per-seed NRMSE was 0.160 on clean
origins and 0.149 in spike-plus-60-step-recovery windows, versus 0.171 and
0.182 for the clipped ESN. In flatline-plus-recovery windows it was 0.902
versus 0.788; within the flatlines alone it was 1.180 versus 1.251, but in
the 60 origins after flatlines it was 0.720 versus 0.461. These are separate
window RMSEs, not additive components. They implicate post-flatline
recovery rather than proving a particular physical cause.

Reproduce the exportable training-only search and both evaluations:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/03_multistep_ablation.py --output ablation.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/03_multistep_ablation.py --seed-start 30 --output ablation-extra.json
```

For each seed, normalization and the gate are fitted using only the first
600 training samples. Three separately fault-injected versions of samples
600–899 provide validation; each has two spikes and a 25-step flatline.
The same underlying training segment is reused, so these are not independent
time series. The H=20 readout is selected by mean validation NRMSE over all
origins with targets available; all target labels, guard calibration and
feature scaling used for selection remain inside the fit/validation prefix.
The model is then refitted on all 900 training samples and evaluated on the
unchanged held-out faults. Selection sees no held-out samples or labels.

The 54-setting grid crosses gamma `{0.08, 0.2, 0.35}`, spectral radius
`{0.7, 0.9, 0.95}`, horizon-readout ridge alpha `{0.05, 1, 10}`, and
flatline damping `{0.25, None}`. The gate's one-step ridge alpha stays at 1.
With `None`, the detected flatline feeds the previous one-step readout forecast
back into the reservoir without blending toward the start-of-flatline
forecast; this is recursive input recovery, not an H-step autonomous
forecast. A separate direct ridge still predicts each horizon. The ablation
does not independently measure phase preservation.

Across seeds 0–29, marginal validation H=20 NRMSE averaged 0.522 without
flatline damping versus 0.599 with 0.25 damping. Averaged over the other grid
dimensions, alpha 0.05/1/10 gave 0.565/0.561/0.555; gamma
0.08/0.2/0.35 gave 0.548/0.577/0.556; radius 0.7/0.9/0.95 gave
0.582/0.548/0.552. These marginal associations are not isolated causal
effects and do not show that stronger ridge regularization was over-damping
the dynamics.

| Seeds | H | Tuned FD NRMSE | Clipped ESN NRMSE | Holm-adjusted p |
|---|---:|---:|---:|---:|
| 0–29 | 5 | 0.4127 | 0.4554 | 0.0130 |
| 0–29 | 10 | 0.3999 | 0.4979 | 0.00003 |
| 0–29 | 20 | 0.3736 | 0.3832 | 0.6431 |
| 30–59 | 5 | 0.4196 | 0.4439 | 0.2669 |
| 30–59 | 10 | 0.4224 | 0.4844 | 0.0444 |
| 30–59 | 20 | 0.4011 | 0.3595 | 0.2353 |

The original-seed H=20 mean improved but its advantage was not significant,
and it did not persist on the additional seeds. Thus an across-horizon
advantage is **not established**. The first, single-validation-scenario
version of this search was evaluated on seeds 0–29 before the validation
protocol was revised; results on those seeds are exploratory even though
individual configuration selection used only training data. Seeds 30–59
were run after freezing the revised procedure, but their underlying
deterministic trajectory segments may overlap with earlier segments. Broader
independent time series are needed for a stronger conclusion.

Every selected configuration and horizon in both 30-seed runs was compiled
as C99 and replayed over the same float32 stream; the maximum absolute
Python/C prediction difference was 1.20e-7. The
[initial single-scenario log](03_single_validation_results.txt),
[revised original-seed log](03_multistep_seeds0_results.txt), and
[additional-seed log](03_multistep_seeds30_results.txt) include per-seed
choices, recovery summaries and paired tests. `--output` also saves the full
training-validation grid and per-event outcomes as JSON.

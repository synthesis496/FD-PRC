# Fault-recovery benchmark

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

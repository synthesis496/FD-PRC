# FD-PRC Benchmark Results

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

## Multi-timescale memory and stability

The opt-in `multi_timescale=True` uses `gamma=0.35`, `spectral_radius=0.95` and 16 four-level blocks (64 complex state components). Capacity uses 2,600 Gaussian inputs, 100 washout steps, lags 1–40 and held-out squared correlations; no explicit `collect` delay features are used. The conditional Lyapunov estimate uses 1,200 Gaussian inputs with a 200-step transient. Values are per step, not a proof of global stability.

| Reservoir seed / input seed | Mode | Linear capacity | Quadratic capacity | Conditional Lyapunov |
|---|---|---:|---:|---:|
| 7 / 11 | Legacy | 0.047 | 0.067 | -0.015 |
| 7 / 11 | Multi-timescale | 2.623 | 0.923 | -0.050 |
| 42 / 0 | Legacy | 0.057 | 0.044 | -0.013 |
| 42 / 0 | Multi-timescale | 2.650 | 0.628 | -0.051 |
| 123 / 13 | Legacy | 0.042 | 0.061 | -0.010 |
| 123 / 13 | Multi-timescale | 2.365 | 1.188 | -0.050 |

For the seed 7 / 11 protocol in Figure 8, the matched 64-real-state ESN yields linear capacity 9.724 and quadratic capacity 3.480. Equal component counts do not imply equal real degrees of freedom: FD states are complex. Multi-timescale state norms remained 1 and both initial-state trajectories converged on these three tested streams; these observations are empirical.

## Simulated sensor blackout

`scripts/fig9_sensor_blackout.py` uses one seeded noisy Mackey-Glass stream, a 20-step input blackout and three signed amplitude-5 impulses. Both models receive the same corrupted input and one-pass Hebbian updates; clean next-step targets are revealed after each prediction, including during the blackout. This supervised simulation is not an unsupervised or physical-hardware demonstration. FD-PRC uses 32 complex state components, multi-timescale dynamics, and healing; the ESN uses 32 real components.

Post-blackout NRMSE covers the 200 targets following the first clean input; its denominator is the standard deviation of those clean targets. Recovery is the first completed 10-step window whose mean absolute error is at most 1.5 times that model's own clean 100-step pre-blackout MAE; timing starts at the target after the first restored input.

| Model | Baseline MAE (normalized input units) | Post-blackout NRMSE | Recovery |
|---|---:|---:|---:|
| FD-PRC + healing | 0.187 | 0.213 | 10 steps |
| Standard ESN | 0.149 | 0.217 | 20 steps |

These are single-seed results, not evidence that healing alone caused the difference or that the comparison generalizes.

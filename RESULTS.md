# FD-PRC Benchmark Results

_Last regenerated with `scripts/benchmark_blueprint.py` on 2026-12-17 05:57:56 UTC. Feature standardization is fit on the training split only; both zero-shot readouts use the same seeded random projection._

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

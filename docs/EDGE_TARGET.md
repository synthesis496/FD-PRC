# Edge-streaming target and promotion protocol

This specification defines a constrained, strictly causal deployment target.
Its budgets and numerical agreement threshold are engineering acceptance
targets, not measurements of every supported microcontroller.

## Resource and numerical targets

| Resource | Target |
|---|---:|
| Streaming mutable state | ≤ 2,048 bytes |
| Existing `FDPRCState` baseline | 1,360 bytes |
| Heap allocation during `step` | 0 bytes |
| Flash / read-only constants | ≤ 24 KiB |
| Python/C99 maximum absolute difference, double arithmetic | ≤ 1e-7 |

The state and flash targets apply to the complete deployed candidate, including
its input gate and readout. Measure actual compiler layout and generated
constants for each build. The numerical agreement target is measured on the
same inputs and fitted parameters. MCUs without a native `double` FPU, such as
the RP2040, may have materially different latency; measure runtime and numeric
agreement on target hardware instead of inferring them from host results.

## Causal online contract

An edge inference step may use only the current sample and retained past
streaming state. The edge path must not use `symmetric_fib_window`, future
samples, or whole-stream preprocessing/statistics. A symmetric windowed
kernel is an offline/buffered tool and is prohibited in online edge inference.

Fit every scaler, readout, innovation-gate parameter, and other threshold on
the training prefix only. Freeze those parameters before evaluation. Any
adaptive online state update must be causal and bounded; it must not recompute
global statistics from the stream. Report the fit/evaluation boundary and the
state and flash accounting with each candidate.

## Promotion rule: “win to enter C99”

A candidate remains outside `export_to_c` unless a predeclared controlled
benchmark demonstrates improved per-fault NRMSE across at least 30 paired
seeds against **both** the current default FD-PRC baseline and an equal-real-DOF
baseline, while meeting the RAM and flash budgets above. Report each fault
separately, paired differences and uncertainty; do not promote based only on
an aggregate score or a smoke run. Passing this rule is evidence for the
specified protocol, not a universal robustness guarantee.

## Controlled fault-suite protocol

`benchmarks/03_edge_fault_suite.py` uses deterministic seeded Mackey–Glass
segments with training-prefix normalization. Faults are injected only after
the training/evaluation split: isolated spikes, stuck-value flatlines, an
additive slow-drift ramp, or a zero-valued blackout window. Models receive no
fault labels. Direct forecasts use horizons H=1, 5, 10, and 20; the score for
each fault covers its injection and up to 60 subsequent forecast origins.
NRMSE is normalized by the clean training-target standard deviation. Per-fault,
per-horizon means and paired differences are reported separately for each seed
and in aggregate.

The measured candidates are the exportable 32-complex-coordinate FD-PRC with
adaptive healing, two opt-in spectral-clock variants, a causal innovation
gate on FD-PRC, a 64-real-coordinate clipped ESN, and a causal rolling-median
+ direct AR baseline. This is a Python experiment protocol, not an MCU
resource measurement. The suite does not claim that any candidate meets the
RAM/flash budgets until separately measured in its target C99 build.

The prior controlled result on seeds 30–59 was H=20 NRMSE 0.4011 for tuned
FD-PRC and 0.3595 for the clipped equal-DOF ESN. The edge suite reports its
own protocol-specific measurements and does not overwrite that result or
change `RESULTS.md`.

All results are protocol-specific numerical measurements on synthetic
trajectories. They are not universal guarantees, physical-device results, or
clinical claims.

# Host-side edge-streaming target and promotion protocol

This specification applies strictly to the software implementation: the
Python library and standalone C99 library compiled and tested on a host with
GCC and Clang. It defines automated host-side acceptance checks only.

## Host-side resource and numerical targets

| Resource | Target |
|---|---:|
| C99 `FDPRCState` | ≤ 2,048 bytes (`sizeof`; current baseline: 1,360 bytes) |
| C99 heap allocation during `step` | 0 bytes |
| C99 object-file read-only constants | `.rodata` ≤ 24 KiB |
| Python/C99 maximum absolute difference (`double`) | ≤ 1e-7 |

Run these checks automatically for host builds with both GCC and Clang:

1. **Compile-time state bound:** compile a C99 assertion in the translation
   unit that sees `FDPRCState`, such as
   `typedef char fdprc_state_size_check[(sizeof(FDPRCState) <= 2048) ? 1 : -1];`.
   Compilation must fail if the state exceeds 2,048 bytes.
2. **Object constant bound:** run `size -A` on the standalone C99 object and
   sum `.rodata` and any `.rodata.*` sections; the sum must be at most
   `24 * 1024` bytes. Check the actual object produced by each compiler.
3. **Numerical parity:** replay identical training-fitted parameters and
   identical deterministic inputs through Python and the standalone C99
   library using `double` arithmetic. Across each of `spike`, `flatline`,
   `slow_drift`, and `blackout`, assert that the maximum absolute difference
   is at most `1e-7`; report the maximum for each fault and overall.

For the measured GCC 13.3.0 C99 size-optimized (`-Os`) build, `.rodata`
plus `.rodata.*` totaled **24,464 bytes**, leaving **112 bytes** under the
24,576-byte limit. `sizeof(FDPRCState)` was **1,360 bytes** with
`advance_gated_history=False` and **1,384 bytes** with it enabled. The
same model compiled with `-O3` (currently used by `CRunner`) totaled
**25,040 bytes**, or **464 bytes over** the limit. Use `-Os`, not `-O3`,
for this footprint verification, and remeasure each generated model and
compiler: these are host-specific measurements, not guarantees.

The state, allocation, and object-constant limits apply to the C99 library;
Python is not required to avoid Python-managed allocations. The parity bound
is a host software target for the specified compilers and `double` arithmetic.

## Causal online contract

An edge inference step may use only the current sample and retained past
streaming state. The edge path must not use `symmetric_fib_window`, future
samples, or whole-stream preprocessing/statistics. A symmetric windowed
kernel is an offline/buffered tool and is prohibited in online edge inference.

Fit every scaler, readout, innovation-gate parameter, and other threshold on
the training prefix only. Freeze those parameters before evaluation. Any
adaptive online state update must be causal and bounded; it must not recompute
global statistics from the stream. Report the fit/evaluation boundary and the
state and object-file `.rodata` accounting with each candidate.

## Promotion rule: “win to enter C99”

A candidate remains outside `export_to_c` unless a predeclared controlled
benchmark demonstrates improved per-fault NRMSE across at least 30 paired
seeds against **both** the current default FD-PRC baseline and an equal-real-DOF
baseline, while meeting the C99 state and `.rodata` budgets above. Report each
fault separately, paired differences and uncertainty; do not promote based
only on an aggregate score or a smoke run. Passing this rule is evidence for
the specified protocol, not a universal robustness guarantee.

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
+ direct AR baseline. This is a Python experiment protocol and does not by
itself measure C99 state size, allocation, object constants, or parity.
Candidates must pass the host-side checks above before they can be considered
for C99 promotion.

The prior controlled result on seeds 30–59 was H=20 NRMSE 0.4011 for tuned
FD-PRC and 0.3595 for the clipped equal-DOF ESN. The edge suite reports its
own protocol-specific measurements and does not overwrite that result or
change `RESULTS.md`.

All results are protocol-specific numerical measurements on synthetic
trajectories. They are not universal guarantees or clinical claims.

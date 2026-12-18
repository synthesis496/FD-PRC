# Architecture and API notes

FD-PRC is a numerical simulation of a reservoir, not a physical device. Its
bounded maps and empirical diagnostics do not prove an attractor, the echo
state property for every input, or clinical utility.

## Input and timing

`FDReservoir` maintains a complex state `psi` of dimension `n_qudits * d`.
At each step it standardizes the input using causal Welford running moments,
clips the standardized value to [-5, 5], and averages it with available
delayed values at taps `(1, 2, 3, 5, 8, 13)` using weights `1, 1/2, 1/3, ...`.
This conditioner includes the current accepted sample. Adaptive healing screens
the raw sample first and blends input outliers toward a causal prediction.
The bounded input drive is scaled by `input_scale`.

For integer `t`, let `phi=(1+sqrt(5))/2`, `f=(t*phi) mod 1`, and
`g=1` on even steps and `phi` on odd steps. The reservoir timing is
`tau = g * (1 - (f*phi mod 1)) * (0.5 + f)`. Timing and phase are
precomputed for steps 0–8191; other steps are computed directly.

## Reservoir dynamics

The legacy default constructs `drive = input_scale * conditioned_input *
w_in * exp(2*pi*i*tau)` and `M(psi) = 2*mu - reverse(psi)`. It applies
`candidate = mu - L(psi - i*dt*tau*M(psi)*psi + drive, tau)`, where
`L(z,tau) = tanh(abs(z))*exp(i*(arg(z)+beta*tau))`, and updates
`psi <- (1-leak)*psi + leak*candidate`, with
`leak = spectral_radius * exp(-gamma*dt)`. The state is normalized.

With `multi_timescale=True`, block rates are
`gamma_j = gamma * geomspace(1.5, 80, n_qudits)[j]` and
`r_j = spectral_radius * (1-exp(-gamma_j*dt))`. For
`v=tanh(input_scale*conditioned_input)`, the target is
`psi_initial + (w_in*v + 2*w_quadratic*v**2)/sqrt(dim)`. Optionally,
`limit_cycle_feedback * L(psi,tau)` is added to this target. Each block
interpolates toward its target with `r_j`, and the entire state is normalized.
Multi-timescale mode and limit-cycle feedback are opt-in.

With `multi_timescale=True, complex_modes=True`, block damping rates become
`gamma * geomspace(0.85, 2.0, n_qudits)`. Each block's deviation from the
initial reference is multiplied by a damped complex pole: its magnitude is
`1 - spectral_radius * (1-exp(-gamma_j*dt))` and its phase spans 0 to 3
radians per step at `gamma=0.35`, `spectral_radius=0.95`, `dt=0.1`. The
input-driven target deviation is added with gain
`3 * spectral_radius * (1-exp(-gamma*dt))`, followed by normalization and
healing. This provides distinct oscillatory memory modes with multiple decay
rates; it adds no state components. Its direct observables concatenate the
real part, imaginary part, and power of `sqrt(dim)*psi`, giving 3*dim real
features. The dimension scaling compensates for unit-norm state amplitudes.
These are separate readout features, not additional dynamical states. The
legacy modes and their observables remain unchanged unless this option is set.
`collect` still compresses direct observables to its usual 32 reservoir features.

The separate `experimental.reservoir.ExperimentalReservoir` supports
`mirror_folding=True`, which evolves a driven primary candidate and an undriven
mirror-frame candidate, projects opposite-index pairs, then reconstructs the
mirror after normalization and healing. `smooth_envelope=True` replaces the
clock with Gaussian Fibonacci pulses and modulates the multi-timescale input
drive. Both are experimental and unavailable in the C exporter. Their exact
equations and limitations are in [THEORY.md](THEORY.md).

## Healing and features

The legacy `HealingLayer` contracts toward its initial state, with
Fibonacci-step block jumps. `adaptive=True` instead keeps an exponentially
weighted reference `psi_ref`, running statistics for state innovation distance
`||psi - psi_ref||`, and a robust EMA baseline for absolute input prediction
error. Input prediction uses the preceding readout forecast when supplied to
`collect(..., input_predictions=...)`; otherwise it extrapolates recent
accepted inputs locally. During warmup the gate accepts samples and learns
prediction errors. Thereafter, it computes a sigmoid gate from the difference
between current prediction error and `mean + k*std`; `alpha` controls EMA
smoothing and `k` controls sensitivity. Winsorized inlier updates prevent rare
peaks from inflating the baseline. The soft gate blends the input toward its
prediction before the reservoir conditioner and explicit input-delay
features. State innovation healing remains independently thresholded by
`anomaly_threshold`. Both gates are heuristic; their behavior depends on
signal and forecast quality.

For adaptive healing, `flatline_window` optionally detects consecutive raw
samples within `flatline_tolerance` of the first sample in the run. After
warmup, a detected run forces the input gate to 1 and substitutes the supplied
prediction without updating the input-innovation statistics. Detection starts
at the configured sample count; earlier inputs cannot be changed
retroactively. A changed input ends detection. The detector is disabled by
default (`flatline_window=0`); it cannot distinguish a genuine constant signal
from an outage or know the outage length. Sustained
recovery requires a suitable causal prediction strategy, as in the MIT-BIH
example.

Input screening is performed before the reservoir update; state healing is
applied afterward. `apply(psi, t)` remains
available for state-only use and custom two-argument healers remain supported.
`apply_with_input(psi, t, u)` adds raw-input screening. For known outages,
`autonomous_predict(..., heal_during_rollout=False)` applies healing to the
observed seed, then pauses it while feeding predictions back; no automatic
blackout detection is implied.

Observables consist of amplitude, phase/pi and power after reverse-mirror
cancellation and within-block folding. `collect` further combines mirror
pairs by antisymmetric difference and bilinear products, pooling to at most
32 values. It appends ten causal input delays and four delay products, giving
46 columns with the default reservoir. `FeatureScaler` standardizes columns
and applies tanh. Use `collect(..., train_len=n)` or a separately fitted
`FeatureScaler` to avoid leaking validation/test statistics. Omitting both
retains legacy whole-stream scaling and is unsuitable for held-out evaluation.

## Readouts and diagnostics

`RidgeReadout` fits a standardized ridge regression with intercept.
`HebbianReadout.fit` is supervised, one-pass normalized LMS with running
feature moments; `predict` does not adapt. `ZeroShotReadout` uses an identical
seeded random projection for equal-width features and calibrates its moments
using training targets, rather than optimizing prediction error.
`autonomous_predict` copies its reservoir and healer, returns only future
predictions, and requires the fitted feature scaler when training used one.

`compute_lyapunov_exponent` estimates conditional divergence under a shared
input using repeated perturbation and renormalization. `verify_echo_state_property`
measures convergence from two initial states on a supplied stream.
`compute_memory_capacity` trains lag-specific linear and quadratic decoders
on direct reservoir observables and reports held-out squared correlations.
These are finite-stream measurements, not universal stability guarantees.
See [`RESULTS.md`](../RESULTS.md) for protocols and limitations.

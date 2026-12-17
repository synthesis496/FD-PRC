import numpy as np
import math

PHI = (1.0 + np.sqrt(5.0)) / 2.0


def _build_fibonacci_cache():
    """Build positive Fibonacci values that fit safely in int64."""
    values = [1, 1]
    int64_max = np.iinfo(np.int64).max
    while values[-1] + values[-2] <= int64_max:
        values.append(values[-1] + values[-2])
    return np.asarray(values, dtype=np.int64)


FIB_CACHE = _build_fibonacci_cache()
_FIB_CENTERS = np.unique(FIB_CACHE).astype(float)


def _compute_fib_time(t_idx):
    n = float(t_idx)
    fib_fraction = (n * PHI) % 1.0
    folded = (fib_fraction * PHI) % 1.0
    gate = 1.0 if int(np.floor(n)) % 2 == 0 else PHI
    return float(gate * (1.0 - folded) * (0.5 + fib_fraction))


_FIB_TABLE_SIZE = 8192
_FIB_TIMES = tuple(_compute_fib_time(i) for i in range(_FIB_TABLE_SIZE))
_FIB_PHASES = tuple(np.exp(1j * 2.0 * np.pi * t) for t in _FIB_TIMES)


def fibonacci_word(n, chars=("A", "B")):
    """Generate a Fibonacci word prefix of length n via A -> AB, B -> A."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return ""
    a, b = chars
    word = a
    while len(word) < n:
        word = "".join((a + b) if ch == a else a for ch in word)[:n]
    return word


class IdentityHeal:
    def apply(self, psi, t_idx):
        return psi


IDENTITY_HEAL = IdentityHeal()


class FDReservoir:
    """Fibonacci-driven physical reservoir with online-conditioned inputs.

    ``spectral_radius`` controls retained state amplitude, while the Fibonacci
    delay bank supplies compact multi-timescale input memory. The physical
    state is normalized after every update and observable values are bounded.

    With ``multi_timescale=True``, blocks relax at geometrically spaced rates
    ``gamma * geomspace(1.5, 80, n_qudits)`` toward an input-driven reference.
    The bounded linear and quadratic drives share the causal Fibonacci-tap
    conditioner. ``spectral_radius`` scales the block update rates in [0, 1].
    The default False preserves the original phase-driven dynamics.
    ``limit_cycle_feedback`` optionally mixes the bounded limit-cycle map into
    the multi-timescale target; zero preserves the original target.
    ``complex_modes=True`` opts into phase-diverse damped memory modes and
    exposes the real and imaginary state quadratures and their power.
    ``mirror_folding`` couples a driven strand to an undriven mirror strand.
    ``smooth_envelope`` replaces the timing signal with Gaussian Fibonacci pulses.
    """

    def __init__(self, n_qudits=8, d=4, gamma=0.35, a=-0.05, beta=PHI,
                 mu=0.0, seed=42, input_scale=0.25, spectral_radius=0.95,
                 delay_taps=(1, 2, 3, 5, 8, 13), multi_timescale=False,
                 limit_cycle_feedback=0.0, complex_modes=False,
                 mirror_folding=False, smooth_envelope=False):
        if not isinstance(n_qudits, (int, np.integer)) or n_qudits < 1:
            raise ValueError("n_qudits must be a positive integer")
        if not isinstance(d, (int, np.integer)) or d < 1:
            raise ValueError("d must be a positive integer")
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and non-negative")
        if not isinstance(multi_timescale, (bool, np.bool_)):
            raise ValueError("multi_timescale must be a boolean")
        if not isinstance(complex_modes, (bool, np.bool_)):
            raise ValueError("complex_modes must be a boolean")
        if not isinstance(mirror_folding, (bool, np.bool_)):
            raise ValueError("mirror_folding must be a boolean")
        if not isinstance(smooth_envelope, (bool, np.bool_)):
            raise ValueError("smooth_envelope must be a boolean")
        if complex_modes and not multi_timescale:
            raise ValueError("complex_modes requires multi_timescale=True")
        if multi_timescale and gamma > np.finfo(float).max / 80.0:
            raise ValueError("gamma is too large for multi-timescale rates")
        if not np.isfinite(input_scale) or input_scale < 0:
            raise ValueError("input_scale must be finite and non-negative")
        if not np.isfinite(spectral_radius) or not 0 <= spectral_radius <= 1:
            raise ValueError("spectral_radius must be finite and between 0 and 1")
        if not np.isfinite(limit_cycle_feedback) or not 0 <= limit_cycle_feedback <= 1:
            raise ValueError("limit_cycle_feedback must be finite and in [0, 1]")
        if limit_cycle_feedback and not multi_timescale:
            raise ValueError("limit_cycle_feedback requires multi_timescale=True")
        taps = tuple(int(tap) for tap in delay_taps)
        if any(tap < 1 for tap in taps):
            raise ValueError("delay_taps must contain positive integers")

        self.n = n_qudits
        self.d = d
        self.dim = n_qudits * d
        self.gamma = gamma
        self.a = a
        self.beta = beta
        self.mu = mu
        self.input_scale = float(input_scale)
        self.spectral_radius = float(spectral_radius)
        self.multi_timescale = bool(multi_timescale)
        self.complex_modes = bool(complex_modes)
        self.mirror_folding = bool(mirror_folding)
        self.smooth_envelope = bool(smooth_envelope)
        self.limit_cycle_feedback = float(limit_cycle_feedback)
        rate_bounds = (0.85, 2.0) if self.complex_modes else (1.5, 80.0)
        self.block_gammas = (
            self.gamma * np.geomspace(*rate_bounds, self.n)
            if self.multi_timescale else np.full(self.n, self.gamma)
        )
        self._mode_phases = np.repeat(np.linspace(0.0, 3.0, self.n), self.d)
        self._kinetics_key = None
        self._kinetics = None
        self.delay_taps = taps
        self._delay_weights = tuple(1.0 / (rank + 1)
                                    for rank in range(1, len(taps) + 1))
        self._input_count = 0
        self._input_mean = 0.0
        self._input_m2 = 0.0
        self._input_history = []
        self.last_input_value = None
        indices = np.arange(self.dim)
        starts = (indices // self.d) * self.d
        self._fold_indices = starts + self.d - 1 - (indices - starts)

        rng = np.random.default_rng(seed)
        self.w_in = (rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)) * 0.5

        psi = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
        self.psi = psi / (np.linalg.norm(psi) + 1e-12)
        self._reference = self.psi.copy()
        self.mirror_psi = self._mirror_op(self.psi) if self.mirror_folding else None
        self._quadratic_input_weights = (
            rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
        ) * 0.5

    def _condition_input(self, u):
        """Causally standardize an input and combine Fibonacci delay taps."""
        u = float(u)
        if not np.isfinite(u):
            raise ValueError("u must be finite")
        self._input_count += 1
        delta = u - self._input_mean
        self._input_mean += delta / self._input_count
        self._input_m2 += delta * (u - self._input_mean)
        variance = self._input_m2 / max(self._input_count - 1, 1)
        z = (u - self._input_mean) / math.sqrt(max(variance, 1e-8))
        z = max(-5.0, min(5.0, z))
        self._input_history.append(z)

        total, weight_sum = z, 1.0
        for delay, weight in zip(self.delay_taps, self._delay_weights):
            if len(self._input_history) > delay:
                total += self._input_history[-1 - delay] * weight
                weight_sum += weight
        return total / weight_sum

    def _fib_time(self, t_idx):
        """Quasi-periodic Fibonacci-word timing with golden-ratio folding."""
        if self.smooth_envelope:
            distances = float(t_idx) - _FIB_CENTERS
            nearby = distances[np.abs(distances) < 27.0]
            return float(np.exp(-(nearby * nearby)).sum())
        if isinstance(t_idx, (int, np.integer)) and 0 <= t_idx < _FIB_TABLE_SIZE:
            return _FIB_TIMES[t_idx]
        return _compute_fib_time(t_idx)

    def _mirror_op(self, s):
        """M S(x) = C - S(-x), represented by the configured mirror center."""
        return (2.0 * self.mu) - np.flip(s)

    def _dimensional_fold(self, s):
        """Fold |k> tensor |N-k> structure within each QuDit block."""
        folded = np.asarray(s, dtype=complex).copy()
        if folded.size == self.dim:
            mirror_indices = self._fold_indices
        else:
            indices = np.arange(folded.size)
            starts = (indices // self.d) * self.d
            sizes = np.minimum(self.d, folded.size - starts)
            mirror_indices = starts + sizes - 1 - (indices - starts)
        return 0.5 * (folded + folded[mirror_indices])

    def _structural_cancel(self, s):
        """Apply (I + M) cancellation and remove the symmetric component."""
        return s + self._mirror_op(s)

    def _couple_strands(self, primary, mirror):
        """Project opposite-index pairs onto the affine antisymmetric strand."""
        return 0.5 * (primary + self._mirror_op(mirror))

    def _limit_cycle_map(self, z, t_self_similar):
        mag = np.tanh(np.abs(z))
        phase = np.angle(z) + self.beta * t_self_similar
        return mag * np.exp(1j * phase)

    def _multiscale_kinetics(self, dt):
        key = (dt, self.spectral_radius, self.gamma, self.d, self.complex_modes,
               tuple(self.block_gammas), tuple(self._mode_phases))
        if key != self._kinetics_key:
            rate = np.repeat(self.spectral_radius * -np.expm1(-self.block_gammas * dt),
                             self.d)
            if self.complex_modes:
                phase = (self._mode_phases * dt * self.gamma
                         * self.spectral_radius / (0.035 * 0.95))
                pole = (1.0 - rate) * np.exp(1j * phase)
                gain = 3.0 * self.spectral_radius * -np.expm1(-self.gamma * dt)
                self._kinetics = (rate, pole, gain)
            else:
                self._kinetics = (rate, None, None)
            self._kinetics_key = key
        return self._kinetics

    def observables(self):
        """Return finite, bounded physical observables for the current state."""
        if self.complex_modes:
            state = self.psi * np.sqrt(self.dim)
            return np.concatenate((state.real, state.imag, np.abs(state) ** 2))
        canceled = self._structural_cancel(self.psi)
        canceled = self._dimensional_fold(canceled)
        amp = np.abs(canceled)
        phase = np.angle(canceled)
        power = amp ** 2
        # psi is normalized, but retain explicit clipping as a guard against
        # custom healing layers or future changes that produce extreme values.
        return np.concatenate((np.clip(amp, 0.0, 1.0),
                               np.clip(phase / np.pi, -1.0, 1.0),
                               np.clip(power, 0.0, 1.0)))

    def _advance_state(self, state, conditioned_u, t_idx, t_sim, dt):
        if self.multi_timescale:
            drive = np.tanh(conditioned_u)
            if self.smooth_envelope:
                drive *= 0.5 + 0.5 * -np.expm1(-t_sim)
            target = self._reference + (
                self.w_in * drive + 2.0 * self._quadratic_input_weights * drive**2
            ) / np.sqrt(self.dim)
            if self.limit_cycle_feedback:
                target = target + self.limit_cycle_feedback * self._limit_cycle_map(
                    state, t_sim
                )
            rate, pole, input_gain = self._multiscale_kinetics(dt)
            if self.complex_modes:
                return (self._reference + pole * (state - self._reference)
                        + input_gain * (target - self._reference))
            else:
                return (1.0 - rate) * state + rate * target
        else:
            if (isinstance(t_idx, (int, np.integer)) and 0 <= t_idx < _FIB_TABLE_SIZE
                    and t_sim == _FIB_TIMES[t_idx]):
                phase = _FIB_PHASES[t_idx]
            else:
                phase = np.exp(1j * 2.0 * np.pi * t_sim)
            drive = conditioned_u * self.w_in * phase
            m_op = self._mirror_op(state)
            d_psi = -1j * dt * (t_sim * m_op * state) + drive
            psi_bound = self._limit_cycle_map(state + d_psi, t_sim)
            psi_cand = self.mu - psi_bound
            leak = np.exp(-self.gamma * dt) * self.spectral_radius
            return (1.0 - leak) * state + leak * psi_cand

    def step(self, u, t_idx, dt=0.1, heal=IDENTITY_HEAL,
             input_prediction=None):
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and non-negative")
        t_sim = self._fib_time(t_idx)
        prepare_input = getattr(heal, "prepare_input", None)
        accepted_u = (prepare_input(u, t_idx, input_prediction)
                      if prepare_input is not None else u)
        conditioned_u = self._condition_input(accepted_u) * self.input_scale
        self.last_input_value = float(accepted_u)
        candidate = self._advance_state(self.psi, conditioned_u, t_idx, t_sim, dt)
        if self.mirror_folding:
            mirror_frame = self._mirror_op(self.mirror_psi)
            mirror_frame = self._advance_state(mirror_frame, 0.0, t_idx, t_sim, dt)
            candidate = self._couple_strands(candidate, self._mirror_op(mirror_frame))
        self.psi = candidate
        norm = np.linalg.norm(self.psi)
        self.psi = self.psi / norm if norm > 1e-12 else np.ones_like(self.psi) / np.sqrt(self.dim)
        apply_with_input = getattr(heal, "apply_with_input", None)
        self.psi = (apply_with_input(self.psi, t_idx, u)
                    if apply_with_input is not None else heal.apply(self.psi, t_idx))
        norm = np.linalg.norm(self.psi)
        if not np.isfinite(norm) or norm <= 1e-12:
            self.psi = np.ones_like(self.psi) / np.sqrt(self.dim)
        else:
            self.psi = self.psi / norm
        if self.mirror_folding:
            self.mirror_psi = self._mirror_op(self.psi)
        return self.observables()


class FDNoFib(FDReservoir):
    def _fib_time(self, t_idx):
        return 0.5


class FDNoMirror(FDReservoir):
    def _mirror_op(self, s):
        return np.zeros_like(s)

    def _structural_cancel(self, s):
        return s


class FDNoLimitCycle(FDReservoir):
    def _limit_cycle_map(self, z, t_self_similar):
        return z

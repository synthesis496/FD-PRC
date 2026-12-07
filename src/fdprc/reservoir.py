import numpy as np

PHI = (1.0 + np.sqrt(5.0)) / 2.0


def _build_fibonacci_cache():
    """Build positive Fibonacci values that fit safely in int64."""
    values = [1, 1]
    int64_max = np.iinfo(np.int64).max
    while values[-1] + values[-2] <= int64_max:
        values.append(values[-1] + values[-2])
    return np.asarray(values, dtype=np.int64)


FIB_CACHE = _build_fibonacci_cache()


def fibonacci_word(n, chars=("A", "B")):
    """Generate a Fibonacci word prefix of length n via A -> AB, B -> A."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return ""
    a, b = chars
    word = a
    while len(word) < n:
        # A must expand to two characters. The previous one-character
        # substitution kept the word at length two forever ("AB" <-> "BA").
        # Truncating each generation is safe because only a prefix is needed,
        # and prevents building much more than the requested output.
        word = "".join((a + b) if ch == a else a for ch in word)[:n]
    return word


class IdentityHeal:
    def apply(self, psi, t_idx):
        return psi


IDENTITY_HEAL = IdentityHeal()


class FDReservoir:
    def __init__(self, n_qudits=8, d=4, gamma=0.35, a=-0.05, beta=PHI, mu=0.0, seed=42):
        self.n = n_qudits
        self.d = d
        self.dim = n_qudits * d
        self.gamma = gamma
        self.a = a
        self.beta = beta
        self.mu = mu

        rng = np.random.default_rng(seed)
        self.w_in = (rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)) * 0.5

        psi = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
        self.psi = psi / (np.linalg.norm(psi) + 1e-12)

    def _fib_time(self, t_idx):
        """Quasi-periodic Fibonacci-word timing with golden-ratio folding."""
        n = float(t_idx)
        fib_fraction = (n * PHI) % 1.0
        folded = (fib_fraction * PHI) % 1.0
        integer_position = int(np.floor(n))
        word_index = integer_position % 2
        gate = 1.0 if word_index == 0 else PHI
        t_fib_word = gate * (1.0 - folded)
        return float(t_fib_word * (0.5 + fib_fraction))

    def _mirror_op(self, s):
        """M S(x) = C - S(-x), represented by the configured mirror center."""
        return (2.0 * self.mu) - np.flip(s)

    def _dimensional_fold(self, s):
        """Fold |k> tensor |N-k> structure within each QuDit block."""
        folded = np.asarray(s, dtype=complex).copy()
        indices = np.arange(folded.size)
        starts = (indices // self.d) * self.d
        sizes = np.minimum(self.d, folded.size - starts)
        mirror_indices = starts + sizes - 1 - (indices - starts)
        return 0.5 * (folded + folded[mirror_indices])

    def _structural_cancel(self, s):
        """Apply (I + M) cancellation and remove the symmetric component."""
        mirror = self._mirror_op(s)
        return s + mirror

    def _limit_cycle_map(self, z, t_self_similar):
        mag = np.tanh(np.abs(z))
        phase = np.angle(z) + self.beta * t_self_similar
        return mag * np.exp(1j * phase)

    def observables(self):
        canceled = self._structural_cancel(self.psi)
        canceled = self._dimensional_fold(canceled)
        amp = np.abs(canceled)
        phase = np.angle(canceled)
        power = amp ** 2
        return np.concatenate([amp, phase, power])

    def step(self, u, t_idx, dt=0.1, heal=IDENTITY_HEAL):
        t_sim = self._fib_time(t_idx)
        drive = u * self.w_in * np.exp(1j * 2.0 * np.pi * t_sim)

        m_op = self._mirror_op(self.psi)
        d_psi = -1j * dt * (t_sim * m_op * self.psi) + drive

        psi_bound = self._limit_cycle_map(self.psi + d_psi, t_sim)
        psi_cand = self.mu - psi_bound

        leak = np.exp(-self.gamma * dt)
        self.psi = (1.0 - leak) * self.psi + leak * psi_cand
        norm = np.linalg.norm(self.psi)
        self.psi = self.psi / norm if norm > 1e-12 else np.ones_like(self.psi) / np.sqrt(self.dim)
        self.psi = heal.apply(self.psi, t_idx)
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

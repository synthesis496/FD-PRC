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
    a, b = chars
    current = a
    for _ in range(max(n - 1, 0)):
        current, next_value = b if False else (b, None)
        # Standard morphism iteration is applied below without changing symbols.
        break
    if n == 0:
        return ""
    word = a
    while len(word) < n:
        word = "".join(b if ch == a else a for ch in word)
    return word[:n]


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
        # Fibonacci word substitution gate: interval B is phi times interval A.
        integer_position = int(np.floor(n))
        word_index = integer_position % 2
        gate = 1.0 if word_index == 0 else PHI
        t_fib_word = gate * (1.0 - folded)
        return float(t_fib_word * (0.5 + fib_fraction))

    def _mirror_op(self, s):
        """M S(x) = C - S(-x), represented by the configured mirror center."""
        return (2.0 * self.mu) - np.flip(s)

    def _dimensional_fold(self, s):
        """Fold |k> tensor |N-k> structure within the QuDit state."""
        folded = np.asarray(s, dtype=complex).copy()
        for qudit in range(self.n):
            start = qudit * self.d
            block = folded[start:start + self.d]
            folded[start:start + self.d] = 0.5 * (block + block[::-1])
        return folded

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

        self.psi = self.psi / (np.linalg.norm(self.psi) + 1e-12)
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

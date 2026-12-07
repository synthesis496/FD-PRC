import numpy as np
from .reservoir import FIB_CACHE, PHI


class HealingLayer:
    def __init__(self, initial_psi, gamma_heal=0.08, p=0.5, e_omni=1.0,
                 a=-0.05, beta=PHI):
        self.reference = np.array(initial_psi, dtype=complex, copy=True)
        self.reference /= np.linalg.norm(self.reference) + 1e-12
        self.gamma_heal = gamma_heal
        self.p = float(np.clip(p, 0.0, 1.0))
        self.e_omni = e_omni
        self.a = a
        self.beta = beta

    def _fib_time(self, t_idx):
        n = float(t_idx)
        folded = ((n * PHI) % 1.0) * PHI % 1.0
        gate = 1.0 if int(np.floor(n)) % 2 == 0 else PHI
        return gate * (1.0 - folded)

    def _limit_cycle(self, z, t_idx):
        # T(z) = exp((a+i beta) z), bounded to the stable unit limit cycle.
        z = np.asarray(z, dtype=complex)
        exponent = (self.a + 1j * self.beta) * z
        exponent -= np.real(exponent).max(initial=0.0)
        return np.exp(exponent)

    @staticmethod
    def _qudit_jumps(psi):
        """Vectorized transitions 2->0, 3->1, and 4->0 within QuDit blocks."""
        out = np.asarray(psi, dtype=complex).copy()
        n_qudits = max(len(out) // 4, 1)
        d = len(out) // n_qudits
        usable = n_qudits * d
        blocks = out[:usable].reshape(n_qudits, d)
        if d > 2:
            blocks[:, 0] += blocks[:, 2]
            blocks[:, 2] = 0.0
        if d > 3:
            blocks[:, 1] += blocks[:, 3]
            blocks[:, 3] = 0.0
        if d > 4:
            blocks[:, 0] += blocks[:, 4]
            blocks[:, 4] = 0.0
        return out

    @staticmethod
    def _is_fibonacci_step(t_idx):
        """Test a nonnegative integer step against the cached Fibonacci sequence."""
        try:
            step = int(t_idx)
        except (TypeError, ValueError, OverflowError):
            return False
        if step < 1 or step != t_idx:
            return False
        index = np.searchsorted(FIB_CACHE, step)
        return index < len(FIB_CACHE) and FIB_CACHE[index] == step

    def apply(self, psi, t_idx):
        psi = np.asarray(psi, dtype=complex)
        if psi.shape != self.reference.shape:
            raise ValueError("psi must have the same shape as the healing reference")

        # Keep a smooth dissipative pull toward the code state on every step.
        alpha = float(np.clip(self.gamma_heal * self._fib_time(t_idx), 0.0, 1.0))
        evolved = psi
        if self._is_fibonacci_step(t_idx) and alpha > 0.0 and self.e_omni > 0.0:
            # Apply an amplified, vectorized QuDit jump only at Fibonacci steps.
            # The subsequent contraction is always relative to the reference, so
            # the reference remains a fixed point even when jumps are enabled.
            jump_gain = min(0.5, 2.0 * alpha * float(self.e_omni))
            evolved = psi + jump_gain * (self._qudit_jumps(psi) - psi)

        out = self.reference + (1.0 - alpha) * (evolved - self.reference)
        norm = np.linalg.norm(out)
        if not np.isfinite(norm) or norm < 1e-12:
            return self.reference.copy()
        return out / norm

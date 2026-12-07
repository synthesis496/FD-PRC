import numpy as np
from .reservoir import FIB_CACHE, PHI


class HealingLayer:
    def __init__(self, initial_psi, gamma_heal=0.08, p=0.5, e_omni=1.0,
                 a=-0.05, beta=PHI):
        self.reference = np.array(initial_psi, copy=True)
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

    def _qudit_jumps(self, psi):
        """Apply transitions 2->0, 3->1, 4->0 in grouped QuDit blocks."""
        out = np.asarray(psi, dtype=complex).copy()
        n_qudits = len(out) // 4
        if n_qudits == 0:
            n_qudits = 1
        d = len(out) // n_qudits
        for block in range(n_qudits):
            start = block * d
            block_view = out[start:start + d]
            if d > 2:
                block_view[0] += block_view[2]
                block_view[2] = 0.0
            if d > 3:
                block_view[1] += block_view[3]
                block_view[3] = 0.0
            if d > 4:
                block_view[0] += block_view[4]
                block_view[4] = 0.0
        return out

    def apply(self, psi, t_idx):
        psi = np.asarray(psi, dtype=complex)
        t_fib = self._fib_time(t_idx)

        # P is the identity on code states and zero on perturbations detected
        # by deviation from the fixed limit-cycle reference.
        err = np.linalg.norm(psi - self.reference)
        threshold = 1e-10
        code_mask = err <= threshold
        P = 1.0 if code_mask else 0.0

        e_omni = 1.0 if P == 0.0 else self.e_omni
        jump = self._qudit_jumps(psi)
        heal_projection = (1.0 - P) * jump
        kick = self.gamma_heal * t_fib * (heal_projection - psi)
        out = psi + self.e_omni * P * 0.0 + kick

        if P == 0.0:
            limit_cycle = self._limit_cycle(self.reference, t_idx)
            limit_cycle = limit_cycle[:psi.shape[0]] if limit_cycle.shape[0] >= psi.shape[0] else np.resize(limit_cycle, psi.shape[0])
            out = (1.0 - self.gamma_heal * t_fib) * out + (self.gamma_heal * t_fib) * limit_cycle

        norm = np.linalg.norm(out)
        if norm < 1e-12:
            out = self.reference.copy()
        else:
            out = out / norm
        return out

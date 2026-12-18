"""Experimental paired-strand and Gaussian-envelope reservoir variants."""

import numpy as np

from fdprc.reservoir import FDReservoir, FIB_CACHE, IDENTITY_HEAL


_FIB_CENTERS = np.unique(FIB_CACHE).astype(float)


class ExperimentalReservoir(FDReservoir):
    def __init__(self, *args, mirror_folding=False, smooth_envelope=False, **kwargs):
        for name, value in (("mirror_folding", mirror_folding),
                            ("smooth_envelope", smooth_envelope)):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")
        super().__init__(*args, **kwargs)
        self.mirror_folding = bool(mirror_folding)
        self.smooth_envelope = bool(smooth_envelope)
        self.mirror_psi = self._mirror_op(self.psi) if self.mirror_folding else None

    def _fib_time(self, t_idx):
        if self.smooth_envelope:
            distances = float(t_idx) - _FIB_CENTERS
            nearby = distances[np.abs(distances) < 27.0]
            return float(np.exp(-(nearby * nearby)).sum())
        return super()._fib_time(t_idx)

    def _couple_strands(self, primary, mirror):
        return 0.5 * (primary + self._mirror_op(mirror))

    def _advance_state(self, state, conditioned_u, t_idx, t_sim, dt):
        if self.multi_timescale and self.smooth_envelope:
            drive = np.tanh(conditioned_u) * (0.5 + 0.5 * -np.expm1(-t_sim))
            target = self._reference + (
                self.w_in * drive + 2.0 * self._quadratic_input_weights * drive**2
            ) / np.sqrt(self.dim)
            if self.limit_cycle_feedback:
                target += self.limit_cycle_feedback * self._limit_cycle_map(state, t_sim)
            rate, pole, input_gain = self._multiscale_kinetics(dt)
            if self.complex_modes:
                return (self._reference + pole * (state - self._reference)
                        + input_gain * (target - self._reference))
            return (1.0 - rate) * state + rate * target
        return super()._advance_state(state, conditioned_u, t_idx, t_sim, dt)

    def step(self, u, t_idx, dt=0.1, heal=IDENTITY_HEAL, input_prediction=None):
        if not self.mirror_folding:
            return super().step(u, t_idx, dt, heal, input_prediction)
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and non-negative")
        t_sim = self._fib_time(t_idx)
        prepare_input = getattr(heal, "prepare_input", None)
        accepted_u = (prepare_input(u, t_idx, input_prediction)
                      if prepare_input is not None else u)
        conditioned_u = self._condition_input(accepted_u) * self.input_scale
        self.last_input_value = float(accepted_u)
        candidate = self._advance_state(self.psi, conditioned_u, t_idx, t_sim, dt)
        mirror_frame = self._mirror_op(self.mirror_psi)
        mirror_frame = self._advance_state(mirror_frame, 0.0, t_idx, t_sim, dt)
        self.psi = self._couple_strands(candidate, self._mirror_op(mirror_frame))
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
        self.mirror_psi = self._mirror_op(self.psi)
        return self.observables()

"""Experimental numerical reservoir variants."""

import numpy as np

from fdprc.reservoir import FDReservoir, FIB_CACHE, IDENTITY_HEAL, PHI


_FIB_CENTERS = np.unique(FIB_CACHE).astype(float)


class ExperimentalReservoir(FDReservoir):
    def __init__(self, *args, mirror_folding=False, smooth_envelope=False,
                 spectral_clock=False, clock_k=6, clock_alpha=1.0, clock_omega=1.0,
                 innovation_gate=False, gate_channels=None, gate_scale=0.1,
                 gate_threshold=3.0, gate_alpha=0.01, **kwargs):
        for name, value in (("mirror_folding", mirror_folding),
                            ("smooth_envelope", smooth_envelope),
                            ("spectral_clock", spectral_clock),
                            ("innovation_gate", innovation_gate)):
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")
        if smooth_envelope and spectral_clock:
            raise ValueError("smooth_envelope and spectral_clock are alternatives")
        if spectral_clock:
            if (isinstance(clock_k, (bool, np.bool_))
                    or not isinstance(clock_k, (int, np.integer)) or not 0 <= clock_k <= 100):
                raise ValueError("clock_k must be an integer in [0, 100]")
            if not np.isfinite(clock_alpha) or clock_alpha <= 0:
                raise ValueError("clock_alpha must be finite and positive")
            if not np.isfinite(clock_omega) or clock_omega <= 0:
                raise ValueError("clock_omega must be finite and positive")
            if clock_omega > np.finfo(float).max / PHI ** clock_k:
                raise ValueError("clock_omega is too large for clock_k")
        if innovation_gate:
            if (isinstance(gate_channels, (bool, np.bool_))
                    or not isinstance(gate_channels, (int, np.integer))
                    or gate_channels < 2):
                raise ValueError("gate_channels must be an explicit integer of at least 2")
            if not np.isfinite(gate_scale) or gate_scale <= 0:
                raise ValueError("gate_scale must be finite and positive")
            if not np.isfinite(gate_threshold) or gate_threshold <= 0:
                raise ValueError("gate_threshold must be finite and positive")
            if not np.isfinite(gate_alpha) or not 0 < gate_alpha <= 1:
                raise ValueError("gate_alpha must be finite and in (0, 1]")
        super().__init__(*args, **kwargs)
        self.mirror_folding = bool(mirror_folding)
        self.smooth_envelope = bool(smooth_envelope)
        self.spectral_clock = bool(spectral_clock)
        if self.spectral_clock:
            modes = np.arange(-clock_k, clock_k + 1)
            self._clock_weights = PHI ** (-clock_alpha * np.abs(modes))
            self._clock_frequencies = (PHI ** modes.astype(float)) * clock_omega
        self.innovation_gate = bool(innovation_gate)
        if self.innovation_gate:
            self.gate_channels = int(gate_channels)
            self.gate_scale = float(gate_scale)
            self.gate_threshold = float(gate_threshold)
            self.gate_alpha = float(gate_alpha)
            self._gate_reference = None
            self.last_channel_weights = None
        self.mirror_psi = self._mirror_op(self.psi) if self.mirror_folding else None

    def _fib_time(self, t_idx):
        if self.spectral_clock:
            with np.errstate(over="ignore", invalid="ignore"):
                phases = self._clock_frequencies * float(t_idx)
            if not np.isfinite(phases).all():
                raise ValueError("spectral clock phases must be finite")
            weighted = np.dot(self._clock_weights, np.cos(phases))
            return float(np.clip(0.5 + 0.5 * weighted / self._clock_weights.sum(), 0, 1))
        if self.smooth_envelope:
            distances = float(t_idx) - _FIB_CENTERS
            nearby = distances[np.abs(distances) < 27.0]
            return float(np.exp(-(nearby * nearby)).sum())
        return super()._fib_time(t_idx)

    def _couple_strands(self, primary, mirror):
        return 0.5 * (primary + self._mirror_op(mirror))

    def _advance_state(self, state, conditioned_u, t_idx, t_sim, dt):
        if self.multi_timescale and (self.smooth_envelope or self.spectral_clock):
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
        if self.innovation_gate:
            if not np.isfinite(dt) or dt < 0:
                raise ValueError("dt must be finite and non-negative")
            values = np.asarray(u, dtype=float)
            if values.shape != (self.gate_channels,) or not np.isfinite(values).all():
                raise ValueError("u must contain the configured number of finite channels")
            reference = values if self._gate_reference is None else self._gate_reference
            with np.errstate(over="ignore"):
                delta = values - reference
                logits = np.abs(delta) / self.gate_scale - self.gate_threshold
            if not np.isfinite(delta).all():
                raise ValueError("channel innovations must be finite")
            weights = np.exp(-np.logaddexp(0.0, logits))
            accepted = reference + weights * delta
            self._gate_reference = reference + self.gate_alpha * (accepted - reference)
            self.last_channel_weights = weights.copy()
            u = float((accepted / self.gate_channels).sum())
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

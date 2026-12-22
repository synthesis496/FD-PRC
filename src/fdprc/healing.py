import numpy as np
import math
from .reservoir import FIB_CACHE, PHI


class HealingLayer:
    """Static reference contraction or opt-in anomaly-gated state tracking.

    Adaptive mode accepts a warmup of states, then tracks inliers with a
    Fibonacci-weighted exponential state and input-innovation statistics.
    State excursions trigger contraction toward the learned state reference;
    input innovations are soft-gated against a robust EMA baseline. Detected
    inputs are blended toward their prediction before entering delay features
    and the reservoir's input conditioner.
    ``flatline_window`` optionally replaces repeated raw samples with the
    supplied prediction after that many samples; zero disables this detector.
    ``input_step_threshold``, when positive, also requires a sufficiently
    large change from the previous accepted input for an innovation alarm.
    It must be calibrated in the input's units using training data only.
    ``advance_gated_history`` advances a bounded local predictor after three
    consecutive gated samples. On leaving a flatline it can accept a sample
    near the last ungated value. It does not alter externally supplied forecasts.
    The C exporter supports this option with adaptive healing.
    ``slow_drift=True`` enables an experimental causal baseline subtraction;
    call ``fit_slow_drift`` on a training-only prefix before streaming.
    """
    def __init__(self, initial_psi, gamma_heal=0.08, p=0.5, e_omni=1.0,
                 a=-0.05, beta=PHI, adaptive=False, anomaly_threshold=3.0,
                 warmup=30, alpha=0.02, k=10.0, flatline_window=0,
                 flatline_tolerance=1e-6, input_step_threshold=0.0,
                 decoupled_healing=False, block_size=None,
                 advance_gated_history=False, slow_drift=False):
        if not isinstance(adaptive, (bool, np.bool_)):
            raise ValueError("adaptive must be a boolean")
        if not isinstance(advance_gated_history, (bool, np.bool_)):
            raise ValueError("advance_gated_history must be a boolean")
        if not isinstance(slow_drift, (bool, np.bool_)):
            raise ValueError("slow_drift must be a boolean")
        if slow_drift and not adaptive:
            raise ValueError("slow_drift requires adaptive=True")
        if advance_gated_history and not adaptive:
            raise ValueError("advance_gated_history requires adaptive=True")
        if not isinstance(decoupled_healing, (bool, np.bool_)):
            raise ValueError("decoupled_healing must be a boolean")
        if decoupled_healing:
            if adaptive:
                raise ValueError("decoupled_healing is not supported with adaptive healing")
            if (isinstance(block_size, (bool, np.bool_))
                    or not isinstance(block_size, (int, np.integer)) or block_size < 5):
                raise ValueError("decoupled_healing requires an explicit block_size of at least 5")
            initial = np.asarray(initial_psi)
            if (initial.ndim != 1 or initial.size == 0 or initial.size % block_size
                    or not np.isfinite(initial).all()
                    or not np.isfinite(np.linalg.norm(initial))
                    or np.linalg.norm(initial) < 1e-12):
                raise ValueError("initial_psi must be finite, nonzero, and contain complete blocks")
            if not np.isfinite(e_omni) or e_omni < 0:
                raise ValueError("e_omni must be finite and non-negative")
        if not np.isfinite(gamma_heal) or gamma_heal < 0:
            raise ValueError("gamma_heal must be finite and non-negative")
        if not np.isfinite(anomaly_threshold) or anomaly_threshold <= 0:
            raise ValueError("anomaly_threshold must be finite and positive")
        if not isinstance(warmup, (int, np.integer)) or warmup < 2:
            raise ValueError("warmup must be an integer of at least 2")
        if not np.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be finite and in (0, 1]")
        if not np.isfinite(k) or k <= 0:
            raise ValueError("k must be finite and positive")
        if (isinstance(flatline_window, (bool, np.bool_))
                or not isinstance(flatline_window, (int, np.integer))
                or flatline_window == 1 or flatline_window < 0):
            raise ValueError("flatline_window must be zero or an integer of at least 2")
        if not np.isfinite(flatline_tolerance) or flatline_tolerance < 0:
            raise ValueError("flatline_tolerance must be finite and non-negative")
        if not np.isfinite(input_step_threshold) or input_step_threshold < 0:
            raise ValueError("input_step_threshold must be finite and non-negative")
        self.reference = np.array(initial_psi, dtype=complex, copy=True)
        self.reference /= np.linalg.norm(self.reference) + 1e-12
        self.gamma_heal = gamma_heal
        self.p = float(np.clip(p, 0.0, 1.0))
        self.e_omni = e_omni
        self.a = a
        self.beta = beta
        self.adaptive = bool(adaptive)
        self.advance_gated_history = bool(advance_gated_history)
        self.slow_drift = bool(slow_drift)
        self._drift_reference = None
        self._drift_baseline = None
        self._gated_streak = 0
        self._gated_anchor = None
        self.decoupled_healing = bool(decoupled_healing)
        self.block_size = int(block_size) if decoupled_healing else None
        self.anomaly_threshold = float(anomaly_threshold)
        self.warmup = int(warmup)
        self.alpha = float(alpha)
        self.k = float(k)
        self.flatline_window = int(flatline_window)
        self.flatline_tolerance = float(flatline_tolerance)
        self.input_step_threshold = float(input_step_threshold)
        self._flatline_anchor = None
        self._flatline_count = 0
        self.last_flatline = False
        self.flatline_history = []
        self.psi_ref = self.reference.copy()
        self._innovation_mean = 0.0
        self._innovation_var = 0.0
        self._observations = 0
        self._input_mean = 0.0
        self._input_var = 0.0
        self._input_observations = 0
        self.last_input_anomaly = False
        self.input_anomaly_count = 0
        self.last_input_value = None
        self._pending_input = None
        self._accepted_inputs = []
        self.last_input_prediction = None
        self.last_input_innovation = 0.0
        self.last_input_gate = 0.0
        self.input_gate_history = []

    def _weight(self, count, t_idx):
        return (1.0 / count if count <= self.warmup
                else 0.05 * (0.5 + 0.5 * self._fib_time(t_idx) / PHI))

    def _predict_input(self):
        history = self._accepted_inputs[-3:]
        if not history:
            return 0.0
        if len(history) == 1:
            return history[-1]
        if len(history) == 2:
            return 2.0 * history[-1] - history[-2]
        return 3.0 * history[-1] - 3.0 * history[-2] + history[-3]

    @staticmethod
    def _sigmoid(value):
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))

    def _input_excess(self, value, t_idx, prediction=None):
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("input must be finite")
        if prediction is None:
            prediction = self._predict_input()
        prediction = float(prediction)
        if not np.isfinite(prediction):
            raise ValueError("input prediction must be finite")
        self.last_input_prediction = prediction
        innovation = abs(value - prediction)
        self.last_input_innovation = innovation
        scale = max(np.sqrt(max(self._input_var, 0.0)), 0.02)
        threshold = self._input_mean + self.k * scale
        self.last_input_gate = (
            self._sigmoid((innovation - threshold) / scale)
            if self._input_observations >= self.warmup else 0.0
        )
        if self.input_step_threshold > 0 and self.last_input_value is not None:
            step_gate = self._sigmoid(
                (abs(value - self.last_input_value) - self.input_step_threshold) / scale)
            self.last_input_gate = min(self.last_input_gate, step_gate)
        self.last_input_anomaly = self.last_input_gate >= 0.5
        if self.last_input_anomaly:
            self.input_anomaly_count += 1
        else:
            # Winsorize accepted innovations so periodic peaks cannot inflate
            # the baseline and make later anomalies harder to detect.
            bounded = min(innovation, self._input_mean + 3.0 * scale)
            delta = bounded - self._input_mean
            self._input_mean += self.alpha * delta
            self._input_var = (1.0 - self.alpha) * (
                self._input_var + self.alpha * delta * delta
            )
            self._input_observations += 1
        return self.last_input_gate

    def _apply_adaptive(self, psi, t_idx, input_excess=0.0):
        """Track accepted states; outliers do not contaminate the statistics."""
        distance = float(np.linalg.norm(psi - self.psi_ref))
        std = np.sqrt(max(self._innovation_var, 0.0))
        scale = max(std, 0.02)
        threshold = self._innovation_mean + self.anomaly_threshold * scale
        state_excess = ((distance - threshold) / scale
                        if self._observations >= self.warmup else 0.0)
        excess = max(input_excess, state_excess)
        if excess > 0:
            strength = -np.expm1(-self.gamma_heal * excess)
            corrected = psi + strength * (self.psi_ref - psi)
            norm = np.linalg.norm(corrected)
            if not np.isfinite(norm) or norm < 1e-12:
                raise ValueError("adaptive healing produced an invalid state")
            return corrected / norm

        self._observations += 1
        weight = self._weight(self._observations, t_idx)
        delta = distance - self._innovation_mean
        self._innovation_mean += weight * delta
        self._innovation_var = (1.0 - weight) * (
            self._innovation_var + weight * delta * delta
        )
        self.psi_ref += weight * (psi - self.psi_ref)
        return psi

    def prepare_input(self, value, t_idx, prediction=None):
        """Screen one input before it enters any delay line."""
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("input must be finite")
        if self.slow_drift and self._drift_reference is None:
            raise ValueError("fit_slow_drift must be called before streaming")
        if not self.adaptive:
            self.last_input_value = value
            return value
        was_flatline = self.last_flatline
        if self.flatline_window:
            if (self._flatline_anchor is not None
                    and abs(value - self._flatline_anchor) <= self.flatline_tolerance):
                self._flatline_count += 1
            else:
                self._flatline_anchor = value
                self._flatline_count = 1
        self.last_flatline = (
            self.flatline_window > 0
            and self._flatline_count >= self.flatline_window
            and self._input_observations >= self.warmup
        )
        self.flatline_history.append(self.last_flatline)
        if self.last_flatline:
            predicted = self._predict_input() if prediction is None else float(prediction)
            if not np.isfinite(predicted):
                raise ValueError("input prediction must be finite")
            self.last_input_prediction = predicted
            self.last_input_innovation = abs(value - predicted)
            self.last_input_gate = gate = 1.0
            self.last_input_anomaly = True
            self.input_anomaly_count += 1
        else:
            gate = self._input_excess(value, t_idx, prediction)
            if (self.advance_gated_history and prediction is None
                    and was_flatline and self._gated_streak >= 3
                    and self._gated_anchor is not None and gate >= 0.5
                    and abs(value - self._gated_anchor) <= self._gated_history_bound()):
                self.input_anomaly_count -= 1
                self.last_input_anomaly = False
                self.last_input_gate = gate = 0.0
        self.input_gate_history.append(gate)
        predicted = self.last_input_prediction
        if self.advance_gated_history:
            self._gated_streak = min(3, self._gated_streak + 1) if gate >= 0.5 else 0
            if self._gated_streak >= 3 and prediction is None and self._gated_anchor is not None:
                history = self._accepted_inputs
                if len(history) >= 2:
                    predicted = history[-1] + 0.5 * (history[-1] - history[-2])
                bound = self._gated_history_bound()
                predicted = max(self._gated_anchor - bound,
                                min(self._gated_anchor + bound, predicted))
                self.last_input_prediction = predicted
                self.last_input_innovation = abs(value - predicted)
        accepted = value * (1.0 - gate) + predicted * gate
        self.last_input_value = accepted
        if gate < 0.5:
            if self.advance_gated_history:
                self._gated_anchor = value
                self._record_gated_history(value)
            else:
                self._accepted_inputs.append(value)
        elif self.advance_gated_history and self._gated_streak >= 3 and prediction is None:
            self._record_gated_history(predicted)
        self._pending_input = (t_idx, value, gate)
        if self.slow_drift:
            if gate == 0.0 and not was_flatline and not self.last_flatline:
                self._drift_baseline += 0.02 * (accepted - self._drift_baseline)
            return accepted - (self._drift_baseline - self._drift_reference)
        return self.last_input_value

    def fit_slow_drift(self, training):
        """Calibrate a fixed reference from a finite training-only prefix."""
        if not self.slow_drift:
            raise ValueError("fit_slow_drift requires slow_drift=True")
        if self._input_observations or self.last_input_value is not None:
            raise ValueError("fit_slow_drift requires a fresh healer")
        values = np.asarray(training, dtype=float)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("training must be a nonempty finite one-dimensional sequence")
        mean = float(values.mean())
        if not np.isfinite(mean):
            raise ValueError("training mean must be finite")
        self._drift_reference = mean
        self._drift_baseline = mean
        return self

    def _record_gated_history(self, value):
        if len(self._accepted_inputs) < 3:
            self._accepted_inputs.append(value)
        else:
            self._accepted_inputs[0] = self._accepted_inputs[1]
            self._accepted_inputs[1] = self._accepted_inputs[2]
            self._accepted_inputs[2] = value

    def _gated_history_bound(self):
        return max(self.input_step_threshold,
                   self._input_mean + 3 * max(np.sqrt(max(self._input_var, 0.0)), 0.02))

    def apply_with_input(self, psi, t_idx, value):
        """Apply healing while screening the current raw sensor input."""
        if not self.adaptive:
            return self.apply(psi, t_idx)
        psi = np.asarray(psi, dtype=complex)
        if psi.shape != self.reference.shape or not np.isfinite(psi).all() or np.linalg.norm(psi) < 1e-12:
            raise ValueError("psi must be finite, nonzero, and match the reference shape")
        if self._pending_input is None or self._pending_input[:2] != (t_idx, value):
            self.prepare_input(value, t_idx)
        excess = self._pending_input[2]
        self._pending_input = None
        return self._apply_adaptive(psi, t_idx, excess)

    def _fib_time(self, t_idx):
        n = float(t_idx)
        folded = ((n * PHI) % 1.0) * PHI % 1.0
        gate = 1.0 if int(np.floor(n)) % 2 == 0 else PHI
        return gate * (1.0 - folded)

    def _limit_cycle(self, z, t_idx):
        # Stabilize the real exponent to avoid overflow.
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

    def _decoupled_jumps(self, psi, gain):
        """Relax independent slot deviations and transfer them to reference slots."""
        blocks = np.asarray(psi, dtype=complex).reshape(-1, self.block_size)
        reference = self.reference.reshape(-1, self.block_size)
        out = blocks.copy()
        for source, target in ((2, 0), (3, 1), (4, 0)):
            deviation = blocks[:, source] - reference[:, source]
            out[:, source] -= gain * deviation
            out[:, target] += gain * deviation
        return out.reshape(-1)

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
        if self.decoupled_healing and (
                not np.isfinite(psi).all() or not np.isfinite(np.linalg.norm(psi))
                or np.linalg.norm(psi) < 1e-12):
            raise ValueError("psi must be finite and nonzero")
        if self.adaptive:
            if not np.isfinite(psi).all() or np.linalg.norm(psi) < 1e-12:
                raise ValueError("psi must be finite and nonzero")
            return self._apply_adaptive(psi, t_idx)

        # Keep a smooth dissipative pull toward the code state on every step.
        alpha = float(np.clip(self.gamma_heal * self._fib_time(t_idx), 0.0, 1.0))
        evolved = psi
        if self._is_fibonacci_step(t_idx) and alpha > 0.0 and self.e_omni > 0.0:
            # Apply the selected numerical channel update on Fibonacci steps.
            jump_gain = min(0.5, 2.0 * alpha * float(self.e_omni))
            if self.decoupled_healing:
                evolved = self._decoupled_jumps(psi, jump_gain)
            else:
                evolved = psi + jump_gain * (self._qudit_jumps(psi) - psi)

        out = self.reference + (1.0 - alpha) * (evolved - self.reference)
        norm = np.linalg.norm(out)
        if not np.isfinite(norm) or norm < 1e-12:
            if self.decoupled_healing:
                raise ValueError("decoupled healing produced an invalid state")
            return self.reference.copy()
        return out / norm

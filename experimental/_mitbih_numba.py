"""Optional compiled streaming kernels for the MIT-BIH example."""

import math
import numpy as np
from numba import njit

PHI = (1.0 + math.sqrt(5.0)) / 2.0
TAPS = (1, 2, 3, 5, 8, 13)


@njit(cache=True)
def esn_features(observed, weights, win):
    """Collect 46 features from a 32- or 64-real-state ESN."""
    dim = len(win)
    if dim != 32 and dim != 64:
        raise ValueError("ESN dimension must be 32 or 64")
    raw = np.empty((len(observed), 46))
    state = np.zeros(dim)
    delays = np.zeros(10)
    obs = np.empty(3 * dim)
    for i in range(len(observed)):
        state = np.tanh(weights @ state + win * observed[i])
        for j in range(dim):
            obs[j] = state[j]
            obs[dim + j] = abs(state[j])
            obs[2*dim + j] = state[j] * state[j]
        for j in range(16):
            antisym, product = 0.0, 0.0
            for k in range(3 * dim // 32):
                index = (3 * dim // 32) * j + k
                x, y = obs[index], obs[3*dim - 1 - index]
                antisym += 0.5 * (x - y)
                product += x * y
            raw[i, j], raw[i, 16+j] = antisym / (3 * dim // 32), product / (3 * dim // 32)
        for j in range(9, 0, -1):
            delays[j] = delays[j - 1]
        delays[0] = observed[i]
        for j in range(10):
            raw[i, 32+j] = delays[j]
        for j, delay in enumerate((1, 3, 5, 9)):
            raw[i, 42+j] = delays[0] * delays[delay]
    return raw


@njit(cache=True)
def healed_segment(observed, start, stop, train_len, flatline_window, psi, reference,
                   psi_ref, pole, win, wquad, gain, z_history, stats, delays,
                   raw, forecasts, gates, flatlines, mean, scale, weights, bias, damping,
                   train_reference, template, step_threshold):
    """Evaluate the fixed 32-component complex benchmark reservoir and adaptive gate."""
    for i in range(start, stop):
        value = observed[i]
        prediction = stats[12]
        if flatline_window:
            if stats[11] > 0 and abs(value - stats[10]) <= 1e-6:
                stats[11] += 1
            else:
                stats[10], stats[11] = value, 1
                stats[13] = prediction
        flat = flatline_window > 0 and stats[11] >= flatline_window and stats[3] >= 50
        if flat:
            prediction = damping * prediction + (1.0 - damping) * stats[13]
            run_start = i - int(stats[11]) + 1
            if stats[11] == flatline_window and run_start >= 64 and i >= train_len:
                # Nearest training histories supply a supervised prior for the outage.
                best_dist = np.full(20, np.inf)
                best_index = np.zeros(20, dtype=np.int64)
                for end in range(64, train_len - 32 + 1):
                    dist = 0.0
                    for j in range(64):
                        delta = observed[end - 64 + j] - raw[run_start - 64 + j, 32]
                        dist += delta * delta
                    worst = 0
                    for k in range(1, 20):
                        if (best_dist[k] > best_dist[worst]
                                or (best_dist[k] == best_dist[worst]
                                    and best_index[k] > best_index[worst])):
                            worst = k
                    if dist < best_dist[worst]:
                        best_dist[worst] = dist
                        best_index[worst] = end
                if math.isfinite(np.max(best_dist)) and train_len >= 115:
                    for j in range(32):
                        template[j] = 0.0
                        for k in range(20):
                            template[j] += train_reference[best_index[k] + j] / 20
                    stats[14] = 1.0
                else:
                    stats[14] = 0.0
            horizon = i - run_start
            if stats[14] and 0 <= horizon < 32:
                prediction = template[horizon]
        else:
            stats[14] = 0.0
        forecasts[i] = prediction
        flatlines[i] = flat
        innovation = abs(value - prediction)
        if flat:
            gate = 1.0
        else:
            input_scale = max(math.sqrt(max(stats[5], 0.0)), 0.02)
            threshold = stats[4] + 10.0 * input_scale
            gate = (1.0 / (1.0 + math.exp(-max(-60.0, min(60.0,
                    (innovation - threshold) / input_scale))))) if stats[3] >= 50 else 0.0
            if step_threshold > 0.0 and stats[0] > 0:
                step_gate = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0,
                    (abs(value - stats[15]) - step_threshold) / input_scale))))
                gate = min(gate, step_gate)
            if gate < 0.5:
                bounded = min(innovation, stats[4] + 3.0 * input_scale)
                delta = bounded - stats[4]
                stats[4] += 0.02 * delta
                stats[5] = 0.98 * (stats[5] + 0.02 * delta * delta)
                stats[3] += 1
        gates[i] = gate
        accepted = value * (1.0 - gate) + prediction * gate
        stats[15] = accepted
        stats[0] += 1
        delta = accepted - stats[1]
        stats[1] += delta / stats[0]
        stats[2] += delta * (accepted - stats[1])
        variance = stats[2] / max(stats[0] - 1.0, 1.0)
        z = max(-5.0, min(5.0, (accepted - stats[1]) / math.sqrt(max(variance, 1e-8))))
        z_history[i] = z
        total, weight_sum = z, 1.0
        for rank, delay in enumerate(TAPS):
            if i >= delay:
                weight = 1.0 / (rank + 2.0)
                total += z_history[i - delay] * weight
                weight_sum += weight
        drive = math.tanh(total / weight_sum * 0.25)
        norm2 = 0.0
        for j in range(32):
            target = reference[j] + (win[j] * drive + 2.0 * wquad[j] * drive**2) / math.sqrt(32.0)
            psi[j] = reference[j] + pole[j] * (psi[j] - reference[j]) + gain * (target - reference[j])
            norm2 += psi[j].real**2 + psi[j].imag**2
        norm = math.sqrt(norm2)
        if norm <= 1e-12:
            psi[:] = 1.0 / math.sqrt(32.0)
        else:
            for j in range(32):
                psi[j] /= norm

        distance2 = 0.0
        for j in range(32):
            delta_state = psi[j] - psi_ref[j]
            distance2 += delta_state.real**2 + delta_state.imag**2
        distance = math.sqrt(distance2)
        state_scale = max(math.sqrt(max(stats[8], 0.0)), 0.02)
        threshold = stats[7] + 3.0 * state_scale
        excess = max(gate, (distance - threshold) / state_scale if stats[6] >= 50 else 0.0)
        if excess > 0.0:
            strength = -math.expm1(-0.08 * excess)
            norm2 = 0.0
            for j in range(32):
                psi[j] += strength * (psi_ref[j] - psi[j])
                norm2 += psi[j].real**2 + psi[j].imag**2
            norm = math.sqrt(norm2)
            if not math.isfinite(norm) or norm < 1e-12:
                raise ValueError("adaptive healing produced an invalid state")
            for j in range(32):
                psi[j] /= norm
        else:
            stats[6] += 1
            if stats[6] <= 50:
                weight = 1.0 / stats[6]
            else:
                folded = ((i * PHI) % 1.0) * PHI % 1.0
                fib = (1.0 if i % 2 == 0 else PHI) * (1.0 - folded)
                weight = 0.05 * (0.5 + 0.5 * fib / PHI)
            delta = distance - stats[7]
            stats[7] += weight * delta
            stats[8] = (1.0 - weight) * (stats[8] + weight * delta * delta)
            for j in range(32):
                psi_ref[j] += weight * (psi[j] - psi_ref[j])
        norm2 = 0.0
        for j in range(32):
            norm2 += psi[j].real**2 + psi[j].imag**2
        norm = math.sqrt(norm2)
        if not math.isfinite(norm) or norm <= 1e-12:
            psi[:] = 1.0 / math.sqrt(32.0)
        else:
            for j in range(32):
                psi[j] /= norm

        obs = np.empty(96)
        for j in range(32):
            real = psi[j].real * math.sqrt(32.0)
            imag = psi[j].imag * math.sqrt(32.0)
            obs[j], obs[32 + j] = real, imag
            obs[64 + j] = real * real + imag * imag
        for j in range(16):
            antisym, product = 0.0, 0.0
            for k in range(3):
                x, y = obs[3*j + k], obs[95 - 3*j - k]
                antisym += 0.5 * (x - y)
                product += x * y
            raw[i, j], raw[i, 16+j] = antisym / 3.0, product / 3.0
        for j in range(9, 0, -1):
            delays[j] = delays[j - 1]
        delays[0] = accepted
        for j in range(10):
            raw[i, 32+j] = delays[j]
        for j, delay in enumerate((1, 3, 5, 9)):
            raw[i, 42+j] = accepted * delays[delay]
        if i < train_len:
            stats[12] = accepted
        else:
            forecast = bias
            for j in range(46):
                standardized = max(-5.0, min(5.0, (raw[i, j] - mean[j]) / scale[j]))
                forecast += math.tanh(standardized) * weights[j]
            stats[12] = forecast

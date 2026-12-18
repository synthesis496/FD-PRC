"""Reproducible, supervised shock-recovery experiment for the demos."""

import numpy as np

from fdprc.data import collect, mackey_glass, narma10, sine_signal
from fdprc.healing import HealingLayer
from fdprc.readout import HebbianReadout
from fdprc.reservoir import FDReservoir, IDENTITY_HEAL


SIGNALS = {
    "sine_signal": sine_signal,
    "mackey_glass": mackey_glass,
    "narma10": narma10,
}


class _RecordingReservoir(FDReservoir):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.trajectory = []

    def step(self, *args, **kwargs):
        result = super().step(*args, **kwargs)
        self.trajectory.append(self.psi[0])
        return result


def simulate_demo(signal_type="sine_signal", noise=0.03, shock_amplitude=8.0,
                  shock_at=400, gamma=0.35, spectral_radius=0.95,
                  healing=True, n_steps=800, train_len=240, seed=42, eta=0.4):
    """Predict an unperturbed stream from a once-shocked input.

    Feature statistics and initial readout are fit on the prefix only. Each
    subsequent prediction is made before its target is revealed and used for
    one normalized LMS update, as in the benchmark's online readout.
    """
    if signal_type not in SIGNALS:
        raise ValueError(f"unknown signal type: {signal_type}")
    if not 10 <= train_len < shock_at < n_steps - 1:
        raise ValueError("shock must occur after training and before the last input")
    target = SIGNALS[signal_type](T=n_steps, noise=noise, seed=seed)
    observed = target.copy()
    observed[shock_at] += shock_amplitude

    reservoir = _RecordingReservoir(gamma=gamma, spectral_radius=spectral_radius,
                                    seed=seed)
    layer = HealingLayer(reservoir.psi) if healing else IDENTITY_HEAL
    features = collect(reservoir, observed, heal=layer, train_len=train_len)
    model = HebbianReadout(eta=eta).fit(features[:train_len], target[1:train_len + 1])

    train_features = features[:train_len]
    center = train_features.mean(axis=0)
    scale = train_features.std(axis=0)
    scale = np.where(scale > 0.05, scale, 1.0)
    w, bias = model.w.copy(), float(model.bias)
    predictions = np.full(n_steps, np.nan)
    for t in range(train_len, n_steps - 1):
        x = features[t]
        prediction = float(x @ w + bias)
        predictions[t + 1] = prediction
        error = target[t + 1] - prediction
        normalized = np.clip((x - center) / scale, -5.0, 5.0)
        step = eta * error / (float(normalized @ normalized) + 1.0)
        w += step * normalized / scale
        bias += step

    return {
        "target": target,
        "observed": observed,
        "prediction": predictions,
        "error": np.abs(predictions - target),
        "trajectory": np.asarray(reservoir.trajectory),
        "shock_at": shock_at,
        "train_len": train_len,
    }

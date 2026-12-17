"""Synthetic, nonclinical ECG denoising with supervised one-pass training."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdprc import FDReservoir, FeatureScaler, HealingLayer, HebbianReadout, collect


ROOT = Path(__file__).resolve().parents[1]


def synthetic_ecg(seed=42, samples=2400, sample_rate=100):
    """Generate an illustrative P-QRS-T waveform and corrupted sensor stream."""
    rng = np.random.default_rng(seed)
    time = np.arange(samples) / sample_rate
    phase = (time % (60 / 72)) / (60 / 72)
    clean = np.zeros_like(time)
    for center, width, amplitude in (
        (0.18, 0.035, 0.12), (0.37, 0.012, -0.15),
        (0.40, 0.009, 1.0), (0.43, 0.014, -0.25),
        (0.68, 0.065, 0.28),
    ):
        clean += amplitude * np.exp(-0.5 * ((phase - center) / width) ** 2)
    observed = clean + 0.12 * np.sin(2 * np.pi * 0.28 * time)
    observed += 0.06 * rng.standard_normal(samples)
    spikes = np.arange(1150, samples, 317)
    observed[spikes] += rng.choice([-1.0, 1.0], len(spikes)) * 1.5
    return time, clean, observed, spikes


def denoise(observed, clean, train_len=1000):
    """Train on paired clean samples and gate innovations from prior-step forecasts."""
    observed = np.asarray(observed, dtype=float)
    clean = np.asarray(clean, dtype=float)
    if (observed.ndim != 1 or clean.shape != observed.shape
            or not 1 <= train_len < len(clean)):
        raise ValueError("signals must match and train_len must leave a held-out split")
    reservoir = FDReservoir(seed=42, multi_timescale=True)
    raw = collect(reservoir, observed, standardize=False)
    forecast_scaler = FeatureScaler().fit(raw[:train_len])
    forecast_features = forecast_scaler.transform(raw)
    forecast_readout = HebbianReadout().fit(
        forecast_features[:train_len - 1], clean[1:train_len],
    )
    input_predictions = np.empty_like(observed)
    input_predictions[0] = observed[0]
    input_predictions[1:] = forecast_readout.predict(forecast_features[:-1])

    reservoir = FDReservoir(seed=42, multi_timescale=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=50)
    raw = collect(reservoir, observed, heal=healing, standardize=False,
                  input_predictions=input_predictions)
    scaler = FeatureScaler().fit(raw[:train_len])
    features = scaler.transform(raw)
    readout = HebbianReadout().fit(features[:train_len], clean[:train_len])
    prediction = readout.predict(features)
    return prediction, np.flatnonzero(np.asarray(healing.input_gate_history) >= 0.5)


def main():
    time, clean, observed, spikes = synthetic_ecg()
    train_len = 1000
    prediction, gate_steps = denoise(observed, clean, train_len)
    heldout = slice(train_len, None)
    noisy_rmse = np.sqrt(np.mean((observed[heldout] - clean[heldout]) ** 2))
    model_rmse = np.sqrt(np.mean((prediction[heldout] - clean[heldout]) ** 2))
    print(f"Held-out RMSE: noisy={noisy_rmse:.6f}, FD-PRC={model_rmse:.6f}")
    print(f"Input gate events: {len(gate_steps)} at {gate_steps.tolist()}")

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)
    for ax, sl in zip(axes, (slice(train_len, None), slice(1100, 1370))):
        ax.plot(time[sl], observed[sl], color="#a9b2bf", lw=0.8, label="Corrupted sensor")
        ax.plot(time[sl], clean[sl], color="#152e4d", lw=1.2, label="Synthetic clean target")
        ax.plot(time[sl], prediction[sl], color="#e4572e", lw=1, label="FD-PRC prediction")
        for index in spikes:
            if sl.start <= index < (sl.stop or len(time)):
                ax.axvline(time[index], color="#b73732", ls=":", lw=0.8)
        ax.set_ylabel("Amplitude (a.u.)")
        ax.grid(alpha=0.2)
    axes[0].set_title("Synthetic ECG denoising — held-out samples (not clinical data)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].set_title("Detail: motion-artifact spike (dotted line)")
    axes[1].set_xlabel("Time (s)")
    path = ROOT / "docs" / "figures" / "fig11_ecg_application.svg"
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

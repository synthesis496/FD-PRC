"""Run a small next-step prediction benchmark using the installed package."""

import numpy as np

from fdprc.data import collect, sine_signal
from fdprc.readout import RidgeReadout, rmse
from fdprc.reservoir import FDReservoir


def run_benchmark(n_steps=500, dim=20):
    """Return test RMSE; ``dim`` controls reservoir size for compatibility."""
    if n_steps < 3 or dim < 1:
        raise ValueError("n_steps must be at least 3 and dim must be positive")
    signal = sine_signal(T=n_steps, noise=0.0, seed=0)
    reservoir = FDReservoir(n_qudits=max(1, dim // 4), d=4, seed=0)
    split = int((n_steps - 1) * 0.8)
    features = collect(reservoir, signal, train_len=split)
    X_train, y_train = features[:split], signal[1:split + 1]
    X_test, y_test = features[split:-1], signal[split + 1:]
    model = RidgeReadout().fit(X_train, y_train)
    predictions = model.predict(X_test)
    return rmse(y_test, predictions)


if __name__ == "__main__":
    print(f"FD-PRC Benchmark RMSE: {run_benchmark():.6f}")

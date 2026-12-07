import numpy as np

from fdprc.data import collect, sine_signal
from fdprc.reservoir import FDReservoir


def test_signal_and_collected_reservoir_tensor_shapes_are_finite():
    signal = sine_signal(T=32, noise=0.1, seed=3)
    features = collect(FDReservoir(seed=4), signal)
    assert signal.shape == (32,)
    assert features.shape == (32, 3 * FDReservoir(seed=4).dim)
    assert np.isfinite(signal).all()
    assert np.isfinite(features).all()

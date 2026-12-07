import numpy as np

from fdprc.data import collect, mackey_glass, narma10, sine_signal
from fdprc.reservoir import FDReservoir


def test_signal_and_collected_reservoir_tensor_shapes_are_finite():
    signal = sine_signal(T=32, noise=0.1, seed=3)
    features = collect(FDReservoir(seed=4), signal)
    assert signal.shape == (32,) 
    assert features.shape == (32, 3 * FDReservoir(seed=4).dim)
    assert np.isfinite(signal).all()
    assert np.isfinite(features).all()


def test_mackey_glass_generator():
    series = mackey_glass(T=256, tau=17, noise=0.01, seed=7)
    assert series.shape == (256,) 
    assert np.isfinite(series).all()
    assert np.std(series) > 0.0


def test_narma10_generator():
    series = narma10(T=256, noise=0.01, seed=7)
    assert series.shape == (256,) 
    assert np.isfinite(series).all()
    assert np.std(series) > 0.0

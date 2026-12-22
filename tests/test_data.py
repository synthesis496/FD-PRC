import warnings

import numpy as np
import pytest

from fdprc.data import FeatureScaler, collect, mackey_glass, narma10, sine_signal
from fdprc.reservoir import FDReservoir


def test_signal_and_collected_reservoir_tensor_shapes_are_finite():
    signal = sine_signal(T=32, noise=0.1, seed=3)
    with pytest.warns(UserWarning, match="whole-stream standardization"):
        features = collect(FDReservoir(seed=4), signal)
    assert signal.shape == (32,) 
    assert features.shape == (32, 46)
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


def test_collect_train_len_ignores_future_statistics():
    signal = sine_signal(T=120, noise=0.05, seed=1)
    n_train = 80
    base = collect(FDReservoir(seed=2), signal, train_len=n_train)

    changed = signal.copy()
    changed[n_train:] += 50.0
    altered = collect(FDReservoir(seed=2), changed, train_len=n_train)

    np.testing.assert_allclose(altered[:n_train], base[:n_train])
    assert not np.allclose(altered[n_train:], base[n_train:])


def test_collect_default_standardizes_over_whole_sequence():
    signal = sine_signal(T=120, noise=0.05, seed=1)
    changed = signal.copy()
    changed[80:] += 50.0
    with pytest.warns(UserWarning, match="whole-stream standardization"):
        leaky = collect(FDReservoir(seed=2), signal)
    with pytest.warns(UserWarning, match="whole-stream standardization"):
        leaky_changed = collect(FDReservoir(seed=2), changed)
    assert not np.allclose(leaky[:80], leaky_changed[:80])


def test_collect_warns_only_for_legacy_whole_stream_standardization():
    signal = sine_signal(T=60, seed=3)
    with pytest.warns(UserWarning, match="train_len=<n>"):
        collect(FDReservoir(seed=4), signal)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        collect(FDReservoir(seed=4), signal, train_len=40)
        collect(FDReservoir(seed=4), signal, standardize=False)
    assert not caught


def test_symmetric_fibonacci_window_is_buffered_only():
    signal = np.zeros(40)
    changed = signal.copy()
    changed[22] = 10
    online = collect(FDReservoir(seed=2), signal, standardize=False)
    online_changed = collect(FDReservoir(seed=2), changed, standardize=False)
    np.testing.assert_array_equal(online[:22], online_changed[:22])
    with pytest.raises(ValueError, match="buffered"):
        collect(FDReservoir(seed=2), changed, standardize=False, symmetric_fib_window=True)
    windowed = collect(FDReservoir(seed=2), changed, standardize=False, buffered=True,
                       symmetric_fib_window=True, window_radius=5)
    # The future impulse at t=22 contributes at t=17, five samples earlier.
    assert windowed[17, -14] == pytest.approx(10 / 9)
    assert windowed[27, -14] == pytest.approx(10 / 9)
    with pytest.raises(ValueError, match="forecasts"):
        collect(FDReservoir(seed=2), signal, buffered=True, symmetric_fib_window=True,
                input_predictions=signal)


def test_feature_scaler_uses_only_fitted_statistics():
    train = np.random.default_rng(0).standard_normal((50, 3))
    scaler = FeatureScaler().fit(train)
    np.testing.assert_allclose(scaler.mean, train.mean(axis=0))
    shifted = scaler.transform(train + 100.0)
    assert np.all(shifted > 0.99)


def test_folded_pooling_matches_split_for_uneven_feature_counts():
    from fdprc.data import _apply_ufold_mirror_compression

    rng = np.random.default_rng(42)
    for width in (31, 64, 77, 96, 129):
        state = rng.normal(size=(5, width))
        half = width // 2
        first = state[:, :half]
        mirror = state[:, width - 1:width - 1 - half:-1]
        folded = np.column_stack((0.5 * (first - mirror), first * mirror))
        expected = (np.column_stack([part.mean(axis=1)
                                     for part in np.array_split(folded, 32, axis=1)])
                    if folded.shape[1] >= 32 else folded)
        np.testing.assert_allclose(_apply_ufold_mirror_compression(state), expected)

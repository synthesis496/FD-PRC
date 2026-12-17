import numpy as np
import pytest

from fdprc.readout import (
    HebbianReadout,
    RidgeReadout,
    ZeroShotReadout,
    mae,
    r2,
    recovery_time,
    ridge_fit,
    ridge_predict,
    rmse,
)


@pytest.fixture
def dataset():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 8))
    weights = rng.normal(size=8)
    y = X @ weights + 0.01 * rng.normal(size=64)
    return X, y


def test_ridge_readout_fit_predict_shapes_and_finite_values(dataset):
    X, y = dataset
    model = RidgeReadout(alpha=1e-5).fit(X[:48], y[:48])
    prediction = model.predict(X[48:])

    assert model.w.shape == (X.shape[1],)
    assert prediction.shape == y[48:].shape
    assert np.isfinite(model.w).all()
    assert np.isfinite(prediction).all()
    assert rmse(y[48:], prediction) < 0.1
    assert mae(y[48:], prediction) < 0.1
    assert r2(y[48:], prediction) > 0.99


def test_readout_helpers_support_multiple_outputs(dataset):
    X, y = dataset
    targets = np.column_stack((y, -y))
    weights = ridge_fit(X, targets)
    prediction = ridge_predict(X, weights)
    assert weights.shape == (X.shape[1], 2)
    assert prediction.shape == targets.shape
    assert np.isfinite(prediction).all()


def test_hebbian_and_zero_shot_predictions_are_finite_and_correctly_shaped(dataset):
    X, y = dataset
    for model in (HebbianReadout(eta=1e-4), ZeroShotReadout(seed=13)):
        model.fit(X[:48], y[:48])
        predictions = model.predict(X[48:])
        assert model.w.shape == (X.shape[1],)
        assert predictions.shape == (16,)
        assert np.isfinite(model.w).all()
        assert np.isfinite(predictions).all()


def test_constant_target_r2_does_not_emit_nan_or_inf():
    score = r2(np.ones(5), np.ones(5))
    assert score == 0.0
    assert np.isfinite(score)


def test_recovery_time_returns_first_recovered_index_or_series_length():
    assert recovery_time([2.0, 1.2, 1.05, 0.9], 1.0) == 2
    assert recovery_time([3.0, 2.0], 1.0) == 2


def test_invalid_readout_shapes_are_rejected(dataset):
    X, y = dataset
    with pytest.raises(ValueError):
        ridge_fit(X, y[:-1])
    with pytest.raises(ValueError):
        RidgeReadout().predict(X)


def test_zero_shot_projection_is_layout_independent():
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((60, 20)), rng.standard_normal(60)
    model = ZeroShotReadout(seed=5).fit(X, y)
    expected = np.random.default_rng(5).standard_normal(20)
    gain = model.w[0] / expected[0]
    np.testing.assert_allclose(model.w, expected * gain)

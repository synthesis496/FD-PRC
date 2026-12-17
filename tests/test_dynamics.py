from copy import deepcopy

import numpy as np
import pytest

from fdprc.data import FeatureScaler, collect, sine_signal
from fdprc.dynamics import (
    compute_lyapunov_exponent,
    compute_memory_capacity,
    verify_echo_state_property,
)
from fdprc.readout import RidgeReadout, autonomous_predict
from fdprc.reservoir import FDReservoir


class ContractiveReservoir:
    def __init__(self, state=0.0, rate=0.5):
        self.state = np.asarray([state], dtype=float)
        self.rate = rate

    def step(self, value, t_idx, heal=None):
        del t_idx, heal
        self.state = self.rate * self.state + 0.1 * value
        return self.state.copy()


class LogisticReservoir:
    def __init__(self, state=0.2):
        self.state = np.asarray([state], dtype=float)

    def step(self, value, t_idx, heal=None):
        del value, t_idx, heal
        self.state = 4.0 * self.state * (1.0 - self.state)
        return self.state.copy()


class DelayedInputReservoir:
    def __init__(self):
        self.previous = 0.0
        self.state = np.zeros(3)

    def step(self, value, t_idx, heal=None):
        del t_idx, heal
        self.state = np.asarray([value, self.previous, self.previous ** 2])
        self.previous = value
        return self.state.copy()


def test_lyapunov_estimate_detects_expanding_trajectory_and_checks_bounds():
    signal = np.zeros(1500)
    result = compute_lyapunov_exponent(
        LogisticReservoir(), signal, transient=200, delta=1e-8,
        return_details=True,
    )
    assert result["exponent"] == pytest.approx(np.log(2), abs=0.15)
    assert result["steps"] == len(signal) - 200
    assert result["states_bounded"]
    assert result["max_state_norm"] <= 1.0
    assert np.isfinite(compute_lyapunov_exponent(
        FDReservoir(seed=4), sine_signal(T=100, seed=2), transient=10,
    ))


def test_lyapunov_validates_input_and_does_not_mutate_reservoir():
    reservoir = FDReservoir(seed=4)
    state = reservoir.psi.copy()
    with pytest.raises(ValueError, match="transient"):
        compute_lyapunov_exponent(reservoir, np.arange(10), transient=9)
    with pytest.raises(ValueError, match="signal"):
        compute_lyapunov_exponent(reservoir, [[1.0, 2.0]])
    compute_lyapunov_exponent(reservoir, np.linspace(-1, 1, 50), transient=5)
    np.testing.assert_array_equal(reservoir.psi, state)


def test_echo_state_diagnostics_detect_contractive_convergence():
    result = verify_echo_state_property(
        ContractiveReservoir(state=0.7), np.ones(30), tolerance=1e-4,
    )
    assert result["converged"]
    assert result["final_distance"] < result["initial_distance"]
    assert result["convergence_ratio"] < 1e-4
    assert result["states_bounded"]
    assert result["distances"].shape == (30,)


def test_echo_state_diagnostics_validate_and_preserve_reservoir():
    reservoir = FDReservoir(seed=8)
    state = reservoir.psi.copy()
    with pytest.raises(ValueError, match="tolerance"):
        verify_echo_state_property(reservoir, np.arange(10), tolerance=0)
    result = verify_echo_state_property(reservoir, np.arange(30, dtype=float))
    assert result["distances"].shape == (30,)
    np.testing.assert_array_equal(reservoir.psi, state)


def test_diagnostics_do_not_mutate_adaptive_healing():
    from fdprc.healing import HealingLayer

    reservoir = FDReservoir(seed=8)
    healing = HealingLayer(reservoir.psi, adaptive=True)
    signal = np.sin(np.arange(120) * 0.1)
    compute_lyapunov_exponent(reservoir, signal, transient=10, heal=healing)
    verify_echo_state_property(reservoir, signal, heal=healing)
    compute_memory_capacity(reservoir, max_lag=3, signal=signal, washout=5,
                            heal=healing)
    assert healing._observations == 0


def test_memory_capacity_returns_heldout_per_lag_scores_and_preserves_input():
    reservoir = FDReservoir(n_qudits=2, d=4, seed=3)
    state = reservoir.psi.copy()
    result = compute_memory_capacity(
        reservoir, max_lag=8, n_samples=700, washout=30, seed=9,
    )
    np.testing.assert_array_equal(result["lags"], np.arange(1, 9))
    assert result["linear"].shape == (8,)
    assert result["nonlinear"].shape == (8,)
    assert np.all((result["linear"] >= 0) & (result["linear"] <= 1))
    assert np.all((result["nonlinear"] >= 0) & (result["nonlinear"] <= 1))
    assert result["linear_total"] == pytest.approx(np.sum(result["linear"]))
    assert result["nonlinear_total"] == pytest.approx(np.sum(result["nonlinear"]))
    assert result["total"] == pytest.approx(
        result["linear_total"] + result["nonlinear_total"]
    )
    np.testing.assert_array_equal(reservoir.psi, state)


def test_memory_capacity_recovers_known_linear_and_quadratic_delay():
    result = compute_memory_capacity(
        DelayedInputReservoir(), max_lag=3, n_samples=1200, washout=30, seed=3,
    )
    assert result["linear"][0] > 0.99
    assert result["nonlinear"][0] > 0.99


def test_multitimescale_improves_heldout_memory_and_remains_stable():
    legacy = FDReservoir(n_qudits=16, seed=7)
    multiscale = FDReservoir(n_qudits=16, seed=7, multi_timescale=True)
    kwargs = dict(max_lag=40, n_samples=2600, seed=11)
    old = compute_memory_capacity(legacy, **kwargs)
    new = compute_memory_capacity(multiscale, **kwargs)
    assert new["linear_total"] > old["linear_total"] + 1.0
    assert new["nonlinear_total"] > old["nonlinear_total"] + 0.3
    signal = np.random.default_rng(11).standard_normal(1200)
    lyapunov = compute_lyapunov_exponent(multiscale, signal, transient=200,
                                          return_details=True)
    assert lyapunov["exponent"] < 0
    assert lyapunov["max_state_norm"] == pytest.approx(1.0)
    assert verify_echo_state_property(multiscale, signal)["converged"]


def test_complex_modes_improve_heldout_memory():
    reservoir = FDReservoir(n_qudits=16, seed=7, multi_timescale=True,
                            complex_modes=True)
    capacity = compute_memory_capacity(reservoir, max_lag=40, n_samples=2600,
                                       washout=100, seed=11)
    assert capacity["linear_total"] > 9.724
    assert capacity["nonlinear_total"] > 3.480
    assert capacity["linear"][-1] > 0.2


@pytest.mark.parametrize("kwargs", [
    {"max_lag": 0}, {"max_lag": 40, "n_samples": 50},
    {"train_fraction": 0.99}, {"alpha": -1},
])
def test_memory_capacity_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        compute_memory_capacity(FDReservoir(seed=1), **kwargs)


class ConstantReadout:
    def __init__(self, value):
        self.value = value
        self.inputs = []

    def predict(self, features):
        self.inputs.append(np.array(features, copy=True))
        return np.asarray([self.value])


def test_autonomous_rollout_feeds_predictions_back_and_preserves_reservoir():
    reservoir = FDReservoir(n_qudits=2, d=4, seed=5)
    initial_state = reservoir.psi.copy()
    readout = ConstantReadout(0.25)
    prediction = autonomous_predict(
        reservoir, readout, np.linspace(-1, 1, 20), steps=7,
    )
    np.testing.assert_allclose(prediction, 0.25)
    assert prediction.shape == (7,)
    assert len(readout.inputs) == 7
    assert readout.inputs[0].shape[0] == 1
    assert readout.inputs[0].shape[1] == collect(
        FDReservoir(n_qudits=2, d=4, seed=5),
        np.linspace(-1, 1, 20), standardize=False,
    ).shape[1]
    assert not np.allclose(readout.inputs[0], readout.inputs[1])
    np.testing.assert_array_equal(reservoir.psi, initial_state)


def test_autonomous_rollout_uses_fitted_training_scaler():
    seed = sine_signal(T=80, seed=3)
    reservoir = FDReservoir(n_qudits=2, d=4, seed=6)
    raw = collect(deepcopy(reservoir), seed, standardize=False)
    scaler = FeatureScaler().fit(raw[:60])
    model = RidgeReadout(alpha=1e-3).fit(
        scaler.transform(raw[:59]), seed[1:60],
    )
    result = autonomous_predict(reservoir, model, seed[:60], steps=12,
                                scaler=scaler)
    assert result.shape == (12,)
    assert np.isfinite(result).all()


def test_autonomous_rollout_validates_shapes_and_readout_output():
    with pytest.raises(ValueError, match="seed_signal"):
        autonomous_predict(FDReservoir(), ConstantReadout(1), [], 1)
    with pytest.raises(ValueError, match="steps"):
        autonomous_predict(FDReservoir(), ConstantReadout(1), [1, 2], -1)
    with pytest.raises(ValueError, match="scalar"):
        autonomous_predict(FDReservoir(), ConstantReadout([1, 2]), [1, 2], 1)

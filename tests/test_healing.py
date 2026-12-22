from copy import deepcopy

import numpy as np
import pytest

from fdprc import FDReservoir, HealingLayer, autonomous_predict


def test_slow_drift_default_is_unchanged():
    options = dict(adaptive=True, advance_gated_history=True, flatline_window=3)
    implicit = HealingLayer(np.ones(4), **options)
    explicit = HealingLayer(np.ones(4), slow_drift=False, **options)
    for i, value in enumerate([0.0, 0.1, 0.3, 5.0, 0.3, 0.3, 0.3, 0.4]):
        assert implicit.prepare_input(value, i) == explicit.prepare_input(value, i)


def test_slow_drift_calibration_and_causality():
    first = HealingLayer(np.ones(4), adaptive=True, slow_drift=True)
    second = HealingLayer(np.ones(4), adaptive=True, slow_drift=True)
    with pytest.raises(ValueError, match="fit_slow_drift"):
        first.prepare_input(0.0, 0)
    for bad in ([], [0.0, np.nan], [np.inf], [[1.0]]):
        with pytest.raises(ValueError, match="training"):
            first.fit_slow_drift(bad)
    first.fit_slow_drift([0.0, 0.0])
    second.fit_slow_drift([0.0, 0.0])
    prefix = np.linspace(0.0, 0.2, 200)
    a = [first.prepare_input(v, i) for i, v in enumerate(prefix)]
    b = [second.prepare_input(v, i) for i, v in enumerate(prefix)]
    assert a == b
    assert a[-1] < prefix[-1]
    with pytest.raises(ValueError, match="fresh"):
        first.fit_slow_drift([0.0])
    first.prepare_input(0.21, 200)
    second.prepare_input(-0.2, 200)
    assert a == b


def test_slow_drift_does_not_change_healer_gate_or_predictor():
    options = dict(adaptive=True, warmup=4, flatline_window=3,
                   advance_gated_history=True, input_step_threshold=0.5)
    baseline = HealingLayer(np.ones(4), **options)
    candidate = HealingLayer(np.ones(4), slow_drift=True, **options)
    candidate.fit_slow_drift([0.0, 0.1, -0.1])
    values = list(np.sin(np.arange(20) * 0.1)) + [5.0] + [0.8] * 8 + [0.9]
    for i, value in enumerate(values):
        previous = candidate._drift_baseline
        baseline.prepare_input(value, i)
        candidate.prepare_input(value, i)
        assert candidate.last_input_gate == baseline.last_input_gate
        assert candidate._accepted_inputs == baseline._accepted_inputs
        if candidate.last_input_gate >= 0.5:
            assert candidate._drift_baseline == previous


def test_slow_drift_freezes_only_for_heavily_gated_inputs():
    healer = HealingLayer(np.ones(4), adaptive=True, slow_drift=True, warmup=2)
    healer.fit_slow_drift([0.0])
    healer.prepare_input(0.1, 0)
    before_second = healer._drift_baseline
    healer.prepare_input(0.2, 1)
    assert healer.last_input_gate == 0
    assert healer._drift_baseline != before_second
    previous = healer._drift_baseline
    healer.prepare_input(0.3, 2)
    assert 0 < healer.last_input_gate < 0.5
    assert healer._drift_baseline != previous
    previous = healer._drift_baseline
    healer.prepare_input(2.0, 3)
    assert healer.last_input_gate >= 0.5
    assert healer._drift_baseline == previous


@pytest.mark.parametrize("kwargs", [
    {"slow_drift": 1}, {"slow_drift": True},
])
def test_invalid_slow_drift_options(kwargs):
    with pytest.raises(ValueError):
        HealingLayer(np.ones(4), **kwargs)
from fdprc.data import collect


def _oscillating_state(index):
    return np.asarray([np.cos(index * 0.08), np.sin(index * 0.08), 0.0], dtype=complex)


def test_decoupled_healing_damps_antisymmetric_deviation():
    reference = np.array([1., 0, 0, 0, 0])
    state = reference.copy()
    state[2], state[4] = 0.2, -0.2
    state /= np.linalg.norm(state)
    independent = HealingLayer(reference, decoupled_healing=True, block_size=5)
    no_jumps = HealingLayer(reference, e_omni=0)
    healed = independent.apply(state, 1)
    baseline = no_jumps.apply(state, 1)
    assert abs(healed[2] - healed[4]) < 0.9 * abs(baseline[2] - baseline[4])
    np.testing.assert_allclose(independent.apply(reference, 1), reference)
    # Independent slots decay even though their transfers to slot 0 cancel.
    jump = independent._decoupled_jumps(state, 0.25)
    assert abs(jump[2] - jump[4]) == pytest.approx(0.75 * abs(state[2] - state[4]))
    assert jump[0] == pytest.approx(state[0])


def test_decoupled_healing_requires_complete_explicit_blocks():
    for options in ({}, {"block_size": 4}, {"block_size": 6},
                    {"block_size": 5, "adaptive": True}):
        with pytest.raises(ValueError):
            HealingLayer(np.ones(5), decoupled_healing=True, **options)
    healer = HealingLayer(np.ones(10), decoupled_healing=True, block_size=5)
    assert healer.apply(np.ones(10), 1).shape == (10,)
    with pytest.raises(ValueError, match="finite and nonzero"):
        healer.apply(np.full(10, np.nan), 1)
    from fdprc.config import ExperimentConfig, HealingConfig, build_healing
    config = ExperimentConfig(healing=HealingConfig(decoupled_healing=True, block_size=5))
    configured = build_healing(FDReservoir(n_qudits=2, d=5), config)
    assert configured.decoupled_healing and configured.block_size == 5


def test_adaptive_healing_preserves_clean_oscillation_and_tracks_manifold():
    initial = _oscillating_state(0)
    adaptive = HealingLayer(initial, adaptive=True)
    for index in range(500):
        state = _oscillating_state(index)
        np.testing.assert_array_equal(adaptive.apply(state, index), state)
    assert adaptive._observations == 500
    assert np.linalg.norm(adaptive.psi_ref - initial) > 0.1


def test_adaptive_healing_suppresses_shock_without_learning_it():
    adaptive = HealingLayer(_oscillating_state(0), adaptive=True)
    for index in range(500):
        adaptive.apply(_oscillating_state(index), index)
    reference = adaptive.psi_ref.copy()
    before_stats = (adaptive._innovation_mean, adaptive._innovation_var,
                    adaptive._observations)
    shock = np.asarray([0, 0, 1], dtype=complex)
    corrected = adaptive.apply(shock, 500)
    assert np.linalg.norm(corrected - reference) < np.linalg.norm(shock - reference)
    assert np.linalg.norm(corrected) == pytest.approx(1.0)
    np.testing.assert_array_equal(adaptive.psi_ref, reference)
    assert (adaptive._innovation_mean, adaptive._innovation_var,
            adaptive._observations) == before_stats
    clean = _oscillating_state(500)
    np.testing.assert_array_equal(adaptive.apply(clean, 501), clean)


def test_adaptive_healing_config_is_applied():
    from fdprc.config import ExperimentConfig, HealingConfig, build_healing

    reservoir = FDReservoir()
    config = ExperimentConfig(healing=HealingConfig(adaptive=True, warmup=12))
    healing = build_healing(reservoir, config)
    assert healing.adaptive
    assert healing.warmup == 12
    assert healing.alpha == config.healing.alpha
    assert healing.k == config.healing.k


class _CurrentInputReadout:
    def predict(self, features):
        return features[:, -14] * 0.5


def test_blind_rollout_pauses_healing_and_does_not_mutate_caller(monkeypatch):
    reservoir = FDReservoir(seed=4, multi_timescale=True)
    healing = HealingLayer(reservoir.psi, adaptive=True)
    seed = np.sin(np.arange(100) * 0.1)
    before = healing.psi_ref.copy()
    calls = []
    original = HealingLayer.apply_with_input

    def record(self, state, index, value):
        calls.append(index)
        return original(self, state, index, value)

    monkeypatch.setattr(HealingLayer, "apply_with_input", record)
    result = autonomous_predict(
        reservoir, _CurrentInputReadout(), seed, 8, heal=healing,
        heal_during_rollout=False,
    )
    assert calls == list(range(len(seed)))
    reference = autonomous_predict(reservoir, _CurrentInputReadout(), seed, 8)
    np.testing.assert_allclose(result, reference)
    np.testing.assert_array_equal(healing.psi_ref, before)
    assert healing._observations == 0


def test_input_spike_triggers_gate_and_is_excluded_from_statistics():
    reservoir = FDReservoir(seed=4, multi_timescale=True)
    healing = HealingLayer(reservoir.psi, adaptive=True)
    for i in range(120):
        reservoir.step(0.1 * np.sin(i * 0.1), i, heal=healing)
    state_count = healing._observations
    before = (healing._input_mean, healing._input_var, healing._input_observations)
    reservoir.step(15.0, 120, heal=healing)
    assert healing.last_input_anomaly
    assert healing.input_anomaly_count >= 1
    assert (healing._input_mean, healing._input_var, healing._input_observations) == before
    assert healing._observations == state_count
    reservoir.step(0.0, 121, heal=healing)
    assert not healing.last_input_anomaly


def test_input_gate_warmup_and_normalized_state_contraction():
    initial = np.array([1.0, 0.0], dtype=complex)
    healing = HealingLayer(initial, adaptive=True, warmup=10)
    state = np.array([0.98, 0.2], dtype=complex)
    state /= np.linalg.norm(state)
    for index in range(10):
        np.testing.assert_array_equal(healing.apply_with_input(state, index, 0.1), state)
    reference = healing.psi_ref.copy()
    before = (healing._input_mean, healing._input_var, healing._input_observations)
    candidate = np.array([0.977, 0.213], dtype=complex)
    candidate /= np.linalg.norm(candidate)
    np.testing.assert_array_equal(deepcopy(healing).apply(candidate, 10), candidate)
    corrected = healing.apply_with_input(candidate, 10, 5.0)
    assert healing.last_input_anomaly
    assert (healing._input_mean, healing._input_var, healing._input_observations) == before
    assert np.linalg.norm(corrected) == pytest.approx(1.0)
    assert np.linalg.norm(corrected - reference) < np.linalg.norm(candidate - reference)
    np.testing.assert_array_equal(healing.apply_with_input(state, 11, 0.1), state)


def test_innovation_gate_uses_ema_and_smoothly_blends_to_prediction():
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4,
                           alpha=0.1, k=1.5)
    for index, value in enumerate([0.0, 0.1, 0.0, -0.1, 0.05]):
        healing.prepare_input(value, index, prediction=value)
    baseline = healing._input_mean
    before_var = healing._input_var
    accepted = healing.prepare_input(0.2, 5, prediction=0.0)
    assert 0.0 < healing.last_input_gate < 1.0
    assert accepted == pytest.approx(0.2 * (1.0 - healing.last_input_gate))
    assert healing._input_mean == pytest.approx(baseline)
    assert healing._input_var == pytest.approx(before_var)
    assert healing.last_input_anomaly
    assert healing.last_input_innovation == pytest.approx(0.2)


def test_innovation_gate_uses_local_polynomial_prediction_when_missing():
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=3)
    for index, value in enumerate([0.0, 1.0, 4.0]):
        healing.prepare_input(value, index)
    prediction = healing._predict_input()
    assert prediction == pytest.approx(9.0)


def test_step_guard_suppresses_forecast_lag_but_not_impulse_or_flatline():
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4,
                           input_step_threshold=0.5, flatline_window=3)
    for i, value in enumerate([0.0, 0.1, 0.0, 0.1]):
        healing.prepare_input(value, i, prediction=value)
    healing.prepare_input(0.2, 4, prediction=-1.0)
    assert not healing.last_input_anomaly
    healing.prepare_input(2.0, 5, prediction=0.2)
    assert healing.last_input_anomaly
    assert healing.last_input_value == pytest.approx(0.2, abs=1e-5)
    for i in range(6, 9):
        healing.prepare_input(0.0, i, prediction=0.2)
    assert healing.last_flatline and healing.last_input_gate == 1.0


def test_periodic_innovation_baseline_does_not_learn_shocks():
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=10, alpha=0.05, k=5)
    clean = np.sin(np.arange(100) * 2 * np.pi / 40)
    for index, value in enumerate(clean):
        prediction = clean[index - 1] if index else value
        healing.prepare_input(value, index, prediction)
    baseline = healing._input_mean
    variance = healing._input_var
    for index in range(100, 103):
        healing.prepare_input(15.0, index, prediction=0.0)
    assert healing.input_anomaly_count == 3
    assert healing._input_mean == pytest.approx(baseline)
    assert healing._input_var == pytest.approx(variance)


@pytest.mark.parametrize("flat_value", [0.0, 0.35])
def test_opt_in_flatline_substitution_is_causal_and_stops_at_recovery(flat_value):
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4,
                           flatline_window=3, flatline_tolerance=1e-4)
    for i, value in enumerate([0.1, 0.2, 0.1, 0.2]):
        healing.prepare_input(value, i, prediction=value)
    for i, value in enumerate([flat_value, flat_value + 0.00005], start=4):
        healing.prepare_input(value, i, prediction=value)
        assert not healing.last_flatline
    before = (healing._input_mean, healing._input_var, healing._input_observations)
    for i in range(6, 19):
        assert healing.prepare_input(flat_value, i, prediction=0.7) == pytest.approx(0.7)
        assert healing.last_flatline and healing.last_input_gate == 1.0
    assert (healing._input_mean, healing._input_var, healing._input_observations) == before
    healing.prepare_input(flat_value + 0.2, 19, prediction=flat_value + 0.2)
    assert not healing.last_flatline
    assert not healing.last_input_anomaly
    assert healing.input_gate_history[-1] < 0.5


def test_flatline_detection_is_disabled_by_default():
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4)
    for i in range(20):
        assert healing.prepare_input(0.25, i, prediction=0.25) == pytest.approx(0.25)
    assert not any(healing.flatline_history)


def test_gated_history_default_is_exactly_legacy_behavior():
    options = dict(adaptive=True, warmup=4, flatline_window=3)
    original = HealingLayer(np.ones(4), **options)
    explicit = HealingLayer(np.ones(4), advance_gated_history=False, **options)
    values = np.r_[np.sin(np.arange(25) * 0.1), np.zeros(20),
                   np.sin(np.arange(25, 45) * 0.1)]
    for i, value in enumerate(values):
        assert original.prepare_input(value, i) == explicit.prepare_input(value, i)
        assert original.last_input_gate == explicit.last_input_gate
    assert original._accepted_inputs == explicit._accepted_inputs


@pytest.mark.parametrize("flat_value", [0.0, 0.75])
def test_gated_history_advances_and_recovers_from_sustained_dropout(flat_value):
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4,
                           flatline_window=3, input_step_threshold=0.5,
                           advance_gated_history=True)
    for i, value in enumerate(np.linspace(0.1, 0.5, 12)):
        healing.prepare_input(value, i)
    values = [healing.prepare_input(flat_value, i) for i in range(12, 32)]
    assert sum(healing.flatline_history[12:32]) >= 18
    assert np.ptp(values[3:]) > 1e-4
    assert np.isfinite(values).all()
    assert max(abs(value - healing._gated_anchor) for value in values[4:]) <= 0.5 + 1e-12
    assert len(healing._accepted_inputs) == 3
    resumed = 0.4
    recovered = healing.prepare_input(resumed, 32)
    assert not healing.last_flatline
    assert recovered == pytest.approx(resumed, abs=0.05)


@pytest.mark.parametrize("length", [1, 2])
def test_gated_history_does_not_change_isolated_spikes(length):
    options = dict(adaptive=True, warmup=10, input_step_threshold=0.5)
    default = HealingLayer(np.ones(4), **options)
    advanced = HealingLayer(np.ones(4), advance_gated_history=True, **options)
    inputs = [0.1 * np.sin(i * 0.1) for i in range(30)] + [15.] * length + [0.1, 0.15]
    for i, value in enumerate(inputs):
        assert advanced.prepare_input(value, i) == default.prepare_input(value, i)
        assert advanced.last_input_gate == default.last_input_gate


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_gated_history_rejects_nonfinite_input_without_corrupting_history(invalid):
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4,
                           advance_gated_history=True)
    for i, value in enumerate([0.0, 0.1, 0.2, 0.3]):
        healing.prepare_input(value, i)
    history = healing._accepted_inputs.copy()
    with pytest.raises(ValueError, match="finite"):
        healing.prepare_input(invalid, 4)
    assert healing._accepted_inputs == history
    assert np.isfinite(healing.prepare_input(0.4, 4))


def test_gated_history_does_not_clamp_external_forecasts():
    healing = HealingLayer(np.ones(4), adaptive=True, warmup=4, flatline_window=3,
                           advance_gated_history=True)
    for i in range(10):
        healing.prepare_input(0.0, i, prediction=10.0)
    assert healing.last_flatline
    assert healing.last_input_value == pytest.approx(10.0)


def test_flatline_substitution_reaches_reservoir_and_delay_features():
    signal = np.r_[0.5 + 0.1 * np.sin(np.arange(20)), np.zeros(15), 0.4]
    predictions = signal.copy()
    predictions[20:35] = 0.7
    reservoir = FDReservoir(seed=4, multi_timescale=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=10, flatline_window=3)
    raw = collect(reservoir, signal, heal=healing, standardize=False,
                  input_predictions=predictions)
    accepted = raw[:, -14]
    np.testing.assert_array_equal(accepted[22:35], np.full(13, 0.7))
    for delay in range(10):
        np.testing.assert_array_equal(raw[delay:, -14 + delay], accepted[:len(signal) - delay])
    assert reservoir._input_mean == pytest.approx(accepted.mean())
    assert not healing.last_flatline


def test_collect_sanitizes_consecutive_input_outliers_in_all_delay_lines():
    signal = np.full(30, 0.1)
    signal[12:14] = [15.1, -14.9]
    reservoir = FDReservoir(seed=4)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=10)
    raw = collect(reservoir, signal, heal=healing, standardize=False)
    control = FDReservoir(seed=4)
    collect(control, np.full(30, 0.1), standardize=False)

    assert healing.input_anomaly_count == 2
    np.testing.assert_allclose(raw[:, -14], 0.1)
    for delay in range(10):
        np.testing.assert_allclose(raw[delay:, -14 + delay], 0.1)
    np.testing.assert_allclose(raw[9:, -4:], 0.01)
    np.testing.assert_allclose(reservoir._input_history, control._input_history,
                               atol=1e-10)
    assert reservoir._input_mean == pytest.approx(control._input_mean)
    assert reservoir._input_m2 == pytest.approx(control._input_m2)
    unhealed = collect(FDReservoir(seed=4), signal, standardize=False)
    np.testing.assert_array_equal(unhealed[12:14, -14], signal[12:14])
    assert unhealed[13, -13] == signal[12]


def test_collect_warmup_and_future_independence():
    signal = np.full(45, 0.1)
    signal[3] = 15.0
    signal[30] = -15.0
    reservoir = FDReservoir(seed=4)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=10)
    raw = collect(reservoir, signal, heal=healing, train_len=25)
    assert raw[3, -14] > 0.99

    changed = signal.copy()
    changed[35:] += 100.0
    other = FDReservoir(seed=4)
    changed_raw = collect(other, changed,
                          heal=HealingLayer(other.psi, adaptive=True, warmup=10),
                          train_len=25)
    np.testing.assert_array_equal(raw[:35], changed_raw[:35])


def test_autonomous_seed_uses_sanitized_delay_features():
    signal = np.full(16, 0.1)
    signal[-1] = 15.0
    reservoir = FDReservoir(seed=4)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=10)
    result = autonomous_predict(reservoir, _CurrentInputReadout(), signal, 1,
                                heal=healing)
    np.testing.assert_allclose(result, [0.05])


@pytest.mark.parametrize("kwargs", [
    {"adaptive": "yes"}, {"warmup": 1}, {"anomaly_threshold": 0},
    {"gamma_heal": -1}, {"alpha": 0}, {"alpha": 1.1}, {"k": 0},
    {"flatline_window": 1}, {"flatline_window": -1}, {"flatline_window": True},
    {"flatline_window": 2.5}, {"flatline_tolerance": -1},
    {"flatline_tolerance": np.nan},
    {"input_step_threshold": -1}, {"input_step_threshold": np.nan},
    {"advance_gated_history": 1}, {"advance_gated_history": True},
])
def test_invalid_adaptive_configuration(kwargs):
    with pytest.raises(ValueError):
        HealingLayer(np.ones(4), **kwargs)

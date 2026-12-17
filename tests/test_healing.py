import numpy as np
import pytest

from fdprc import FDReservoir, HealingLayer, autonomous_predict


def _oscillating_state(index):
    return np.asarray([np.cos(index * 0.08), np.sin(index * 0.08), 0.0], dtype=complex)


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


class _CurrentInputReadout:
    def predict(self, features):
        return features[:, -14] * 0.5


def test_blind_rollout_pauses_healing_and_does_not_mutate_caller(monkeypatch):
    reservoir = FDReservoir(seed=4, multi_timescale=True)
    healing = HealingLayer(reservoir.psi, adaptive=True)
    seed = np.sin(np.arange(100) * 0.1)
    before = healing.psi_ref.copy()
    calls = []
    original = HealingLayer.apply

    def record(self, state, index):
        calls.append(index)
        return original(self, state, index)

    monkeypatch.setattr(HealingLayer, "apply", record)
    result = autonomous_predict(
        reservoir, _CurrentInputReadout(), seed, 8, heal=healing,
        heal_during_rollout=False,
    )
    assert calls == list(range(len(seed)))
    reference = autonomous_predict(reservoir, _CurrentInputReadout(), seed, 8)
    np.testing.assert_allclose(result, reference)
    np.testing.assert_array_equal(healing.psi_ref, before)
    assert healing._observations == 0


@pytest.mark.parametrize("kwargs", [
    {"adaptive": "yes"}, {"warmup": 1}, {"anomaly_threshold": 0},
    {"gamma_heal": -1},
])
def test_invalid_adaptive_configuration(kwargs):
    with pytest.raises(ValueError):
        HealingLayer(np.ones(4), **kwargs)

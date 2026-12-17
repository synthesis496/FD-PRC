import numpy as np
import pytest

from fdprc.healing import HealingLayer
from fdprc.reservoir import (
    FIB_CACHE, FDNoFib, FDNoLimitCycle, FDNoMirror,
    FDReservoir, PHI, fibonacci_word,
)


def test_fibonacci_word_substitution():
    assert fibonacci_word(1) == "A"
    assert fibonacci_word(8) == "ABAABABA"


def test_fibonacci_cache_is_valid_and_converges_to_phi():
    assert FIB_CACHE.ndim == 1
    assert len(FIB_CACHE) > 10
    assert np.all(FIB_CACHE > 0)
    assert FIB_CACHE[0] == FIB_CACHE[1] == 1
    assert np.all(np.diff(FIB_CACHE)[1:] > 0)
    assert np.array_equal(FIB_CACHE[2:], FIB_CACHE[:-2] + FIB_CACHE[1:-1])
    ratios = FIB_CACHE[1:].astype(float) / FIB_CACHE[:-1].astype(float)
    assert np.isclose(ratios[-1], PHI, atol=1e-3)


@pytest.mark.parametrize("reservoir_type", [FDReservoir, FDNoFib, FDNoMirror, FDNoLimitCycle])
def test_step_returns_finite_nonconstant_observables(reservoir_type):
    reservoir = reservoir_type(seed=42)
    outputs = np.asarray([
        reservoir.step(float(value), index)
        for index, value in enumerate(np.linspace(-1.0, 1.0, 50))
    ])
    assert outputs.shape[1] == 3 * reservoir.dim
    assert np.isfinite(outputs).all()
    assert not np.allclose(outputs, 0.0)


def test_structural_cancellation_and_dimensional_fold():
    reservoir = FDReservoir(seed=42)
    state = reservoir.psi.copy()
    canceled = reservoir._structural_cancel(state)
    folded = reservoir._dimensional_fold(state)
    assert canceled.shape == state.shape
    assert folded.shape == state.shape


def test_mirror_folding_is_an_involution():
    reservoir = FDReservoir(seed=42, mu=0.25)
    state = reservoir.psi.copy()
    folded = reservoir._mirror_op(state)
    restored = 2.0 * reservoir.mu - np.flip(folded)
    assert np.allclose(restored, state)


def test_reservoir_state_remains_normalized_after_steps():
    reservoir = FDReservoir(seed=42)
    for index, value in enumerate(np.linspace(-1.0, 1.0, 100)):
        reservoir.step(float(value), index)
        assert np.isclose(np.linalg.norm(reservoir.psi), 1.0, atol=1e-9)


def test_same_seed_and_inputs_produce_same_outputs():
    first, second = FDReservoir(seed=123), FDReservoir(seed=123)
    inputs = np.linspace(-0.5, 0.5, 20)
    first_outputs = np.asarray([first.step(float(value), i) for i, value in enumerate(inputs)])
    second_outputs = np.asarray([second.step(float(value), i) for i, value in enumerate(inputs)])
    assert np.allclose(first_outputs, second_outputs)


def test_healing_output_is_finite_and_normalized():
    reservoir = FDReservoir(seed=42)
    healing = HealingLayer(reservoir.psi.copy())
    healed = healing.apply(reservoir.psi + (0.1 + 0.2j), t_idx=5)
    assert np.isfinite(healed).all()
    assert np.isclose(np.linalg.norm(healed), 1.0, atol=1e-9)


def test_multitimescale_rates_are_geometric_and_states_remain_bounded():
    reservoir = FDReservoir(seed=4, multi_timescale=True)
    assert np.all(np.diff(reservoir.block_gammas) > 0)
    np.testing.assert_allclose(
        reservoir.block_gammas[1:] / reservoir.block_gammas[:-1],
        reservoir.block_gammas[1] / reservoir.block_gammas[0],
    )
    for index, value in enumerate(np.random.default_rng(4).normal(size=500)):
        assert np.isfinite(reservoir.step(value, index)).all()
        assert np.linalg.norm(reservoir.psi) == pytest.approx(1.0)


def test_multitimescale_is_opt_in_and_zero_gamma_freezes_state():
    original = FDReservoir(seed=7)
    explicit = FDReservoir(seed=7, multi_timescale=False)
    for i, value in enumerate(np.linspace(-1, 1, 20)):
        np.testing.assert_array_equal(original.step(value, i), explicit.step(value, i))
    frozen = FDReservoir(seed=7, gamma=0, multi_timescale=True)
    initial = frozen.psi.copy()
    for i in range(10):
        frozen.step(1, i)
    np.testing.assert_allclose(frozen.psi, initial, atol=1e-11)
    frozen = FDReservoir(seed=7, spectral_radius=0, multi_timescale=True)
    initial = frozen.psi.copy()
    frozen.step(1, 0)
    np.testing.assert_allclose(frozen.psi, initial, atol=1e-11)


@pytest.mark.parametrize("kwargs", [
    {"gamma": -1}, {"gamma": np.nan}, {"multi_timescale": "yes"},
    {"n_qudits": 0}, {"d": 0},
    {"gamma": 1e308, "multi_timescale": True},
])
def test_invalid_multitimescale_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FDReservoir(**kwargs)

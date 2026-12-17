import numpy as np

from fdprc.healing import HealingLayer
from fdprc.reservoir import FDReservoir, FIB_CACHE


def test_fibonacci_time_injection_is_bounded_and_nonconstant():
    reservoir = FDReservoir(seed=42)
    times = np.asarray([reservoir._fib_time(i) for i in range(100)])

    assert times.shape == (100,)
    assert np.isfinite(times).all()
    assert np.all((times >= 0.0) & (times < 2.0))
    assert np.ptp(times) > 0.1
    ratios = FIB_CACHE[1:].astype(float) / FIB_CACHE[:-1].astype(float)
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    assert np.isclose(ratios[-1], phi, atol=1e-3)


def test_dissipative_evolution_keeps_state_finite_and_normalized():
    """The discrete dissipative update must remain bounded over long runs."""
    reservoir = FDReservoir(seed=42)
    outputs = [reservoir.step(0.0, i) for i in range(500)]

    assert np.isfinite(reservoir.psi).all()
    assert np.isclose(np.linalg.norm(reservoir.psi), 1.0, atol=1e-9)
    assert np.isfinite(outputs).all()
    assert np.asarray(outputs).shape == (500, 3 * reservoir.dim)


def test_complex_mode_dynamics_are_stable():
    from fdprc.dynamics import compute_lyapunov_exponent, verify_echo_state_property

    reservoir = FDReservoir(n_qudits=16, seed=7, multi_timescale=True,
                            complex_modes=True)
    signal = np.random.default_rng(11).standard_normal(1200)
    result = compute_lyapunov_exponent(reservoir, signal, transient=200,
                                       return_details=True)
    assert result["exponent"] < 0
    assert np.isclose(result["max_state_norm"], 1.0, atol=1e-9)
    assert verify_echo_state_property(reservoir, signal)["converged"]


def test_mirror_folding_is_an_involution():
    reservoir = FDReservoir(seed=42, mu=0.25)
    state = reservoir.psi.copy()
    folded = reservoir._mirror_op(state)
    restored = reservoir._mirror_op(folded)
    assert np.allclose(restored, state)


def test_limit_cycle_map_is_bounded():
    reservoir = FDReservoir(seed=42)
    z = np.asarray([1e6 + 1e6j, -1e6 + 0.5j, 0.25 - 0.75j])
    mapped = reservoir._limit_cycle_map(z, t_self_similar=0.8)
    assert np.isfinite(mapped).all()
    assert np.all(np.abs(mapped) <= 1.0 + 1e-12)


def test_healing_converges_toward_reference_and_stays_normalized():
    reservoir = FDReservoir(seed=42)
    reference = reservoir.psi.copy()
    healing = HealingLayer(reference)
    perturbed = reference + (0.1 + 0.2j)
    initial_error = np.linalg.norm(perturbed - reference)

    state = perturbed
    for index in range(50):
        state = healing.apply(state, index)

    assert np.isfinite(state).all()
    assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-9)
    assert np.linalg.norm(state - reference) < initial_error

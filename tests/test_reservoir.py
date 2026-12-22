import numpy as np
import pytest

from fdprc.healing import HealingLayer
from fdprc.reservoir import (
    FIB_CACHE, FDNoFib, FDNoLimitCycle, FDNoMirror,
    FDReservoir, PHI, fibonacci_word,
)
from experimental.reservoir import ExperimentalReservoir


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


@pytest.mark.parametrize("dim", [4, 5])
def test_dual_strand_projection_cancels_paired_common_mode(dim):
    reservoir = ExperimentalReservoir(n_qudits=1, d=dim, mu=0.25, mirror_folding=True)
    primary = np.arange(dim) + 1j * np.arange(dim)[::-1]
    mirror = np.arange(dim)[::-1] * (1 + 2j)
    disturbance = np.linspace(-1, 1, dim) + 0.3j
    expected = reservoir._couple_strands(primary, mirror)
    np.testing.assert_allclose(
        reservoir._couple_strands(primary + disturbance, mirror + disturbance[::-1]),
        expected,
    )
    mirror_result = reservoir._mirror_op(expected)
    np.testing.assert_allclose(expected + mirror_result[::-1], 2 * reservoir.mu)
    np.testing.assert_allclose(reservoir._mirror_op(mirror_result), expected)
    parity_residual = primary + reservoir._mirror_op(primary) - 2 * reservoir.mu
    np.testing.assert_allclose(parity_residual, -parity_residual[::-1])
    assert abs(parity_residual.sum()) < 1e-12


@pytest.mark.parametrize("options", [{}, {"multi_timescale": True},
                                     {"multi_timescale": True, "complex_modes": True}])
def test_mirror_strand_follows_dynamics_and_stays_folded(options):
    folded = ExperimentalReservoir(seed=4, mirror_folding=True, **options)
    ordinary = FDReservoir(seed=4, **options)
    for t, u in enumerate(np.linspace(-1, 1, 40)):
        folded.step(u, t)
        ordinary.step(u, t)
        np.testing.assert_allclose(folded.mirror_psi, folded._mirror_op(folded.psi))
        assert np.isclose(np.linalg.norm(folded.psi), 1)
    assert not np.allclose(folded.psi, ordinary.psi)


def test_smooth_fibonacci_envelope_and_multiscale_drive():
    reservoir = ExperimentalReservoir(smooth_envelope=True, multi_timescale=True)
    expected = sum(np.exp(-((2.5 - f) ** 2)) for f in np.unique(FIB_CACHE[:10]))
    assert reservoir._fib_time(2.5) == pytest.approx(expected)
    smooth = ExperimentalReservoir(seed=9, smooth_envelope=True, multi_timescale=True)
    ordinary = FDReservoir(seed=9, multi_timescale=True)
    for t, u in enumerate(np.linspace(-1, 1, 20)):
        smooth.step(u, t)
        ordinary.step(u, t)
    assert not np.allclose(smooth.psi, ordinary.psi)
    for option in ("mirror_folding", "smooth_envelope"):
        with pytest.raises(ValueError, match=option):
            ExperimentalReservoir(**{option: 1})


def test_spectral_clock_has_persistent_bounded_variance():
    spectral = ExperimentalReservoir(spectral_clock=True)
    repeat = ExperimentalReservoir(spectral_clock=True)
    smooth = ExperimentalReservoir(smooth_envelope=True)
    variances = []
    for start in (100_000, 1_000_000, 10_000_000):
        samples = np.array([spectral._fib_time(t) for t in range(start, start + 2000)])
        np.testing.assert_array_equal(
            samples[:10], [repeat._fib_time(t) for t in range(start, start + 10)])
        assert np.all((0 <= samples) & (samples <= 1))
        variances.append(samples.var())
        assert np.var([smooth._fib_time(t) for t in range(start, start + 2000)]) < 1e-8
    assert min(variances) > 0.01
    assert max(variances) / min(variances) < 1.1


def test_spectral_clock_changes_multiscale_drive_and_validates_options():
    spectral = ExperimentalReservoir(seed=4, multi_timescale=True, spectral_clock=True)
    ordinary = ExperimentalReservoir(seed=4, multi_timescale=True)
    for t, u in enumerate(np.linspace(-1, 1, 30)):
        spectral.step(u, t)
        ordinary.step(u, t)
    assert not np.allclose(spectral.psi, ordinary.psi)
    for options in ({"smooth_envelope": True}, {"clock_k": -1},
                    {"clock_alpha": 0}, {"clock_omega": 0},
                    {"clock_omega": 1e308}):
        with pytest.raises(ValueError):
            ExperimentalReservoir(spectral_clock=True, **options)
    with pytest.raises(ValueError, match="phases"):
        spectral._fib_time(float("inf"))


def test_multichannel_gate_attenuates_shock_and_asymmetric_drift():
    options = dict(seed=9, mirror_folding=True, multi_timescale=True)
    gated = ExperimentalReservoir(**options, innovation_gate=True, gate_channels=2,
                                  gate_scale=0.1)
    ungated = ExperimentalReservoir(**options)
    clean = ExperimentalReservoir(**options)
    for t in range(10):
        gated.step([0, 0], t)
        ungated.step(0, t)
        clean.step(0, t)
    gated.step([5, 0], 10)
    ungated.step(2.5, 10)
    clean.step(0, 10)
    assert gated.last_channel_weights[0] < 0.01
    assert abs(gated.last_input_value) < 0.01
    assert np.linalg.norm(gated.psi - clean.psi) < np.linalg.norm(ungated.psi - clean.psi)
    for t in range(11, 31):
        gated.step([0.2 * (t - 10), 0], t)
    assert abs(gated.last_input_value) < 0.1
    assert gated.last_channel_weights[0] < 0.01

    p = np.arange(gated.dim, dtype=float)
    m = gated._mirror_op(p)
    e = np.linspace(-1, 1, gated.dim)
    np.testing.assert_allclose(gated._couple_strands(p + e, m + e[::-1]),
                               gated._couple_strands(p, m))
    assert not np.allclose(gated._couple_strands(p + e, m),
                           gated._couple_strands(p, m))


def test_multichannel_gate_requires_explicit_shape():
    with pytest.raises(ValueError, match="gate_channels"):
        ExperimentalReservoir(innovation_gate=True)
    gated = ExperimentalReservoir(innovation_gate=True, gate_channels=2)
    for value in ([1], [1, np.nan], 1):
        with pytest.raises(ValueError, match="channels"):
            gated.step(value, 0)
    assert gated._gate_reference is None
    gated.step([0, 0], 0)
    gated.step([1e100, 0], 1)
    assert abs(gated.last_input_value) < 1e-10


@pytest.mark.parametrize("options", [{}, {"multi_timescale": True},
                                     {"multi_timescale": True, "complex_modes": True}])
def test_experimental_defaults_match_core(options):
    core = FDReservoir(seed=4, **options)
    experimental = ExperimentalReservoir(seed=4, **options)
    for t, u in enumerate(np.linspace(-1, 1, 40)):
        np.testing.assert_allclose(experimental.step(u, t), core.step(u, t))


@pytest.mark.parametrize("option", ["mirror_folding", "smooth_envelope"])
def test_core_rejects_experimental_options(option):
    with pytest.raises(TypeError, match=option):
        FDReservoir(**{option: True})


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


def test_complex_mode_observables_preserve_both_quadratures():
    reservoir = FDReservoir(n_qudits=2, d=2, multi_timescale=True,
                            complex_modes=True)
    state = np.array([1 + 2j, 2 - 1j, -1 + 0.5j, 0.2 - 3j])
    reservoir.psi = state / np.linalg.norm(state)
    scaled = reservoir.psi * np.sqrt(reservoir.dim)
    np.testing.assert_allclose(reservoir.observables(),
                               np.r_[scaled.real, scaled.imag, abs(scaled) ** 2])
    changed = reservoir.psi.copy()
    changed[0] = changed[0].conjugate()
    reservoir.psi = changed
    assert reservoir.observables()[reservoir.dim] == pytest.approx(-scaled.imag[0])


def test_complex_modes_can_be_selected_through_config():
    from fdprc.config import ExperimentConfig, ReservoirConfig, build_reservoir

    config = ExperimentConfig(reservoir=ReservoirConfig(
        multi_timescale=True, complex_modes=True,
    ))
    reservoir = build_reservoir(config)
    assert reservoir.complex_modes
    assert reservoir.multi_timescale


@pytest.mark.parametrize("kwargs", [{"gamma": 0}, {"spectral_radius": 0}])
def test_complex_modes_freeze_without_evolution(kwargs):
    reservoir = FDReservoir(seed=7, multi_timescale=True, complex_modes=True,
                            **kwargs)
    before = reservoir.psi.copy()
    for i in range(10):
        reservoir.step(1, i)
    np.testing.assert_allclose(reservoir.psi, before, atol=1e-11)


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
    {"complex_modes": "yes"}, {"complex_modes": True},
])
def test_invalid_multitimescale_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FDReservoir(**kwargs)


class _OriginalReservoir(FDReservoir):
    """Reference implementation of the pre-optimization state update."""

    def _fib_time(self, t_idx):
        n = float(t_idx)
        fraction = (n * PHI) % 1.0
        folded = (fraction * PHI) % 1.0
        gate = 1.0 if int(np.floor(n)) % 2 == 0 else PHI
        return float(gate * (1.0 - folded) * (0.5 + fraction))

    def _dimensional_fold(self, s):
        folded = np.asarray(s, dtype=complex).copy()
        indices = np.arange(folded.size)
        starts = (indices // self.d) * self.d
        sizes = np.minimum(self.d, folded.size - starts)
        return 0.5 * (folded + folded[starts + sizes - 1 - (indices - starts)])

    def step(self, u, t_idx, dt=0.1, heal=None):
        from fdprc.reservoir import IDENTITY_HEAL

        if heal is None:
            heal = IDENTITY_HEAL
        t_sim = self._fib_time(t_idx)
        conditioned_u = self._condition_input(u) * self.input_scale
        if self.multi_timescale:
            drive = np.tanh(conditioned_u)
            target = self._reference + (
                self.w_in * drive + 2.0 * self._quadratic_input_weights * drive**2
            ) / np.sqrt(self.dim)
            rate = self.spectral_radius * -np.expm1(-self.block_gammas * dt)
            rate = np.repeat(rate, self.d)
            self.psi = (1.0 - rate) * self.psi + rate * target
        else:
            drive = conditioned_u * self.w_in * np.exp(1j * 2.0 * np.pi * t_sim)
            d_psi = -1j * dt * (t_sim * self._mirror_op(self.psi) * self.psi) + drive
            psi_cand = self.mu - self._limit_cycle_map(self.psi + d_psi, t_sim)
            leak = np.exp(-self.gamma * dt) * self.spectral_radius
            self.psi = (1.0 - leak) * self.psi + leak * psi_cand
        norm = np.linalg.norm(self.psi)
        self.psi = self.psi / norm if norm > 1e-12 else np.ones_like(self.psi) / np.sqrt(self.dim)
        self.psi = heal.apply(self.psi, t_idx)
        norm = np.linalg.norm(self.psi)
        if not np.isfinite(norm) or norm <= 1e-12:
            self.psi = np.ones_like(self.psi) / np.sqrt(self.dim)
        else:
            self.psi = self.psi / norm
        return self.observables()


@pytest.mark.parametrize("multi_timescale", [False, True])
@pytest.mark.parametrize("healing", [False, True])
def test_optimized_steps_match_original_exactly(multi_timescale, healing):
    options = dict(seed=19, n_qudits=3, d=3, multi_timescale=multi_timescale)
    original, optimized = _OriginalReservoir(**options), FDReservoir(**options)
    heal_original = HealingLayer(original.psi) if healing else None
    heal_optimized = HealingLayer(optimized.psi) if healing else None
    indices = list(range(80)) + [-1, 0.5, 8191, 8192, 10000, np.int64(5)]
    for index, value in zip(indices, np.random.default_rng(5).normal(size=len(indices))):
        kwargs = {"dt": 0.05} if index == 40 else {}
        if healing:
            expected = original.step(value, index, heal=heal_original, **kwargs)
            actual = optimized.step(value, index, heal=heal_optimized, **kwargs)
        else:
            expected = original.step(value, index, **kwargs)
            actual = optimized.step(value, index, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(optimized.psi, original.psi)
    np.testing.assert_array_equal(
        optimized._dimensional_fold(np.arange(7)),
        original._dimensional_fold(np.arange(7)),
    )


@pytest.mark.parametrize("multi_timescale", [False, True])
def test_optimized_collect_matches_original_exactly(multi_timescale):
    from fdprc.data import collect

    options = dict(seed=4, multi_timescale=multi_timescale)
    signal = np.random.default_rng(4).normal(size=100)
    expected = collect(_OriginalReservoir(**options), signal, train_len=60)
    actual = collect(FDReservoir(**options), signal, train_len=60)
    np.testing.assert_array_equal(actual, expected)


def test_cached_multiscale_coefficients_follow_parameter_and_timestep_changes():
    reservoir = FDReservoir(seed=4, multi_timescale=True, complex_modes=True)
    for dt, radius, gamma in [(0.1, 0.95, 0.35), (0.2, 0.95, 0.35),
                              (0.2, 0.8, 0.25), (0.1, 0.8, 0.25)]:
        reservoir.spectral_radius = radius
        reservoir.gamma = gamma
        reservoir.block_gammas[0] += 0.01
        reservoir._mode_phases[0] += 0.01
        rate, pole, gain = reservoir._multiscale_kinetics(dt)
        expected_rate = np.repeat(radius * -np.expm1(-reservoir.block_gammas * dt),
                                  reservoir.d)
        phase = reservoir._mode_phases * dt * gamma * radius / (0.035 * 0.95)
        np.testing.assert_array_equal(rate, expected_rate)
        np.testing.assert_array_equal(pole, (1.0 - expected_rate) * np.exp(1j * phase))
        assert gain == 3.0 * radius * -np.expm1(-gamma * dt)


def test_multitimescale_limit_cycle_feedback_is_explicit_and_bounded():
    reservoir = FDReservoir(seed=4, multi_timescale=True, limit_cycle_feedback=0.1)
    without = FDReservoir(seed=4, multi_timescale=True)
    no_map = FDNoLimitCycle(seed=4, multi_timescale=True, limit_cycle_feedback=0.1)
    for i, value in enumerate(np.linspace(-1, 1, 30)):
        reservoir.step(value, i)
        without.step(value, i)
        no_map.step(value, i)
        assert np.linalg.norm(reservoir.psi) == pytest.approx(1.0)
    assert not np.allclose(reservoir.psi, without.psi)
    assert not np.allclose(reservoir.psi, no_map.psi)
    with pytest.raises(ValueError, match="requires multi_timescale"):
        FDReservoir(limit_cycle_feedback=0.1)
    with pytest.raises(ValueError, match="limit_cycle_feedback"):
        FDReservoir(multi_timescale=True, limit_cycle_feedback=1.1)

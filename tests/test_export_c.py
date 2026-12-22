from copy import deepcopy
import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from fdprc import CRunner, FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect, export_to_c
from experimental.reservoir import ExperimentalReservoir


def pipeline(seed=42, **healing_options):
    reservoir = FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, **healing_options)
    t = np.arange(600)
    train = (0.25 * np.sin(t * 0.1) + 0.1 * np.sin(t * 0.023)).astype(np.float32)
    raw = collect(deepcopy(reservoir), train, heal=deepcopy(healing), standardize=False)
    scaler = FeatureScaler().fit(raw)
    readout = RidgeReadout(alpha=1.0).fit(scaler.transform(raw), train)
    return reservoir, healing, scaler, readout


def test_export_rejects_slow_drift(tmp_path):
    reservoir, _, scaler, readout = pipeline()
    healing = HealingLayer(reservoir.psi, adaptive=True, slow_drift=True)
    healing.fit_slow_drift([0.0, 1.0])
    with pytest.raises(ValueError, match="C99 export does not support slow_drift"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path)


@pytest.mark.parametrize("seed,flatline_window", [(42, 3), (9, 0), (13, 5)])
def test_compiled_stream_matches_python_and_resets(tmp_path, seed, flatline_window):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    reservoir, healing, scaler, readout = pipeline(seed, flatline_window=flatline_window)
    export_to_c(reservoir, healing, scaler, readout, tmp_path)
    runner = CRunner(tmp_path)
    t = np.arange(1600)
    inputs = (0.25*np.sin(t*0.1) + 0.1*np.sin(t*0.023)).astype(np.float32)
    inputs[700] += 3
    inputs[900:915] = 0
    raw = collect(deepcopy(reservoir), inputs, heal=deepcopy(healing), standardize=False)
    expected = readout.predict(scaler.transform(raw))
    actual = runner.process(inputs)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    assert runner.state_size < 10 * 1024
    runner.reset()
    chunks = np.concatenate((runner.process(inputs[:911]),
                             np.array([runner.step(inputs[911])]),
                             runner.process(inputs[912:])))
    np.testing.assert_array_equal(chunks, actual)
    runner.reset()
    np.testing.assert_array_equal(runner.process(inputs), actual)
    with pytest.raises(ValueError, match="finite"):
        runner.step(float("inf"))
    with pytest.raises(ValueError, match="finite"):
        runner.process([1, np.nan])
    with pytest.raises(ValueError, match="finite"):
        runner.process([1e100])


def test_forecast_readout_stream_matches_python(tmp_path):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    reservoir, healing, scaler, readout = pipeline(flatline_window=3)
    t = np.arange(1600)
    inputs = (0.25*np.sin(t*0.1) + 0.1*np.sin(t*0.023)).astype(np.float32)
    inputs[700] += 3
    inputs[900:915] = 0
    raw = collect(deepcopy(reservoir), inputs[:600], heal=deepcopy(healing), standardize=False)
    forecast = RidgeReadout(alpha=1.0).fit(scaler.transform(raw)[:-1], inputs[1:600])
    export_to_c(reservoir, healing, scaler, readout, tmp_path, forecast_readout=forecast,
                flatline_damping=0.25)
    raw = collect(deepcopy(reservoir), inputs, heal=deepcopy(healing), standardize=False,
                  forecaster=(scaler, forecast), flatline_damping=0.25)
    expected = readout.predict(scaler.transform(raw))
    np.testing.assert_allclose(CRunner(tmp_path).process(inputs), expected, rtol=0, atol=1e-6)
    initial_flatline = np.zeros(100, dtype=np.float32)
    raw = collect(deepcopy(reservoir), initial_flatline, heal=deepcopy(healing),
                  standardize=False, forecaster=(scaler, forecast), flatline_damping=0.25)
    expected = readout.predict(scaler.transform(raw))
    np.testing.assert_allclose(CRunner(tmp_path).process(initial_flatline), expected,
                               rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="flatline_damping"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path, flatline_damping=0.25)
    with pytest.raises(ValueError, match="forecast_readout"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path, forecast_readout=RidgeReadout())


@pytest.mark.parametrize("input_scale", [0.25, 50.0])
@pytest.mark.parametrize("fast_tanh", [False, True])
def test_export_matches_python_with_large_drives_and_forecast(tmp_path, input_scale, fast_tanh):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    reservoir = FDReservoir(seed=17, multi_timescale=True, complex_modes=True,
                            input_scale=input_scale, delay_taps=(1, 5, 13))
    healing = HealingLayer(reservoir.psi, adaptive=True, flatline_window=3,
                           input_step_threshold=0.5)
    t = np.arange(1200)
    inputs = (0.25 * np.sin(t * 0.1) + 0.1 * np.cos(t * 0.023)).astype(np.float32)
    inputs[700] += 3
    inputs[900:925] = inputs[899]
    train_raw = collect(deepcopy(reservoir), inputs[:600], heal=deepcopy(healing),
                        standardize=False)
    scaler = FeatureScaler().fit(train_raw)
    train = scaler.transform(train_raw)
    readout = RidgeReadout(alpha=1).fit(train, inputs[:600])
    forecast = RidgeReadout(alpha=1).fit(train[:-1], inputs[1:600])
    raw = collect(deepcopy(reservoir), inputs, heal=deepcopy(healing),
                  standardize=False, forecaster=(scaler, forecast), flatline_damping=0.25)
    export_to_c(reservoir, healing, scaler, readout, tmp_path, forecast_readout=forecast,
                flatline_damping=0.25, fast_tanh=fast_tanh)
    np.testing.assert_allclose(CRunner(tmp_path).process(inputs),
                               readout.predict(scaler.transform(raw)), rtol=0, atol=1e-6)


@pytest.mark.parametrize("use_forecast", [False, True])
@pytest.mark.parametrize("flatline_window", [0, 3])
@pytest.mark.parametrize("fast_tanh", [False, True])
def test_step_guard_matches_python_stream_and_reset(tmp_path, use_forecast,
                                                    flatline_window, fast_tanh):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    reservoir = FDReservoir(seed=42, multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=4, k=2,
                           flatline_window=flatline_window, input_step_threshold=0.5)
    scaler = FeatureScaler(mean=np.zeros(46), std=np.ones(46))
    readout = RidgeReadout()
    readout.w = np.zeros(46)
    readout.w[32] = 1.0
    readout.bias = 0.0
    forecast = RidgeReadout()
    forecast.w = np.zeros(46)
    forecast.bias = -0.5
    options = {"forecaster": (scaler, forecast), "flatline_damping": 0.25} if use_forecast else {}
    export_options = {"forecast_readout": forecast, "flatline_damping": 0.25} if use_forecast else {}
    export_to_c(reservoir, healing, scaler, readout, tmp_path,
                fast_tanh=fast_tanh, **export_options)
    inputs = (0.1 + 0.06 * np.sin(np.arange(200) * 0.13)).astype(np.float32)
    inputs[70:73] += np.array([1.0, 2.0, 1.0], dtype=np.float32)
    inputs[120:135] = 0.0
    python_healing = deepcopy(healing)
    raw = collect(deepcopy(reservoir), inputs, heal=python_healing,
                  standardize=False, **options)
    expected = readout.predict(scaler.transform(raw))
    runner = CRunner(tmp_path)
    actual = runner.process(inputs)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    assert any(python_healing.input_gate_history[i] >= 0.5 for i in range(70, 73))
    if flatline_window:
        assert all(python_healing.flatline_history[122:135])
    runner.reset()
    chunks = np.concatenate((runner.process(inputs[:71]),
                             [runner.step(inputs[71])], runner.process(inputs[72:])))
    np.testing.assert_array_equal(chunks, actual)
    unguarded = deepcopy(healing)
    unguarded.input_step_threshold = 0
    unguarded_raw = collect(deepcopy(reservoir), inputs, heal=unguarded,
                            standardize=False, **options)
    assert np.max(np.abs(raw[:, 32] - unguarded_raw[:, 32])) > 1e-3


def test_export_rejects_unsupported_and_advanced_state(tmp_path):
    reservoir, healing, scaler, readout = pipeline()
    healing.decoupled_healing = True
    with pytest.raises(ValueError, match="decoupled_healing"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path)
    healing.decoupled_healing = False
    for option in ("mirror_folding", "smooth_envelope"):
        unsupported = ExperimentalReservoir(multi_timescale=True, complex_modes=True, **{option: True})
        with pytest.raises(ValueError, match="32-component"):
            export_to_c(unsupported, healing, scaler, readout, tmp_path)
    for invalid in (-0.5, np.nan, np.inf):
        healing.input_step_threshold = invalid
        with pytest.raises(ValueError, match="input_step_threshold"):
            export_to_c(reservoir, healing, scaler, readout, tmp_path)
    healing.input_step_threshold = 0.0
    with pytest.raises(ValueError, match="32-component"):
        export_to_c(FDReservoir(), healing, scaler, readout, tmp_path)
    reservoir.step(0.1, 0, heal=healing)
    with pytest.raises(ValueError, match="fresh"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path)
    reservoir, healing, scaler, readout = pipeline()
    with pytest.raises(ValueError, match="scaler"):
        export_to_c(reservoir, healing, FeatureScaler(), readout, tmp_path)
    reservoir.delay_taps = (257,)
    with pytest.raises(ValueError, match="delay"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path)


@pytest.mark.parametrize("kind", ["spike", "flatline", "slow_drift", "blackout"])
@pytest.mark.parametrize("use_forecast", [False, True])
def test_advance_gated_history_double_parity(tmp_path, kind, use_forecast):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    reservoir, healing, scaler, readout = pipeline(
        advance_gated_history=True, flatline_window=3, input_step_threshold=0.5)
    forecast = RidgeReadout()
    forecast.w = np.zeros(46)
    forecast.bias = 0.1
    kwargs = {"forecast_readout": forecast} if use_forecast else {}
    export_to_c(reservoir, healing, scaler, readout, tmp_path, **kwargs)
    t = np.arange(1000)
    values = 0.25 * np.sin(t * 0.1) + 0.1 * np.sin(t * 0.023)
    if kind == "spike":
        values[700] += 3
    elif kind == "flatline":
        values[700:730] = values[699]
    elif kind == "blackout":
        values[700:730] = 0.0
    else:
        values[700:780] += np.linspace(0, 0.5, 80)
    opts = {"forecaster": (scaler, forecast)} if use_forecast else {}
    py_healing = deepcopy(healing)
    raw = collect(deepcopy(reservoir), values, heal=py_healing,
                  standardize=False, **opts)
    expected = readout.predict(scaler.transform(raw))
    runner = CRunner(tmp_path)
    actual = runner.process_double(values)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    if kind in ("flatline", "blackout"):
        assert sum(py_healing.flatline_history[700:730]) >= 27
    runner.reset()
    chunked = np.concatenate((runner.process_double(values[:710]),
                              [runner.step_double(values[710])],
                              runner.process_double(values[711:])))
    np.testing.assert_array_equal(chunked, actual)
    for bad in (np.nan, np.inf, -np.inf):
        assert np.isnan(runner.library.fdprc_step_double(runner._state_pointer, bad))
        with pytest.raises(ValueError, match="finite"):
            runner.step_double(bad)
    runner.reset()
    ctypes.cast(runner._state_pointer, ctypes.POINTER(ctypes.c_double))[0] = np.nan
    assert np.isnan(runner.library.fdprc_step_double(runner._state_pointer, 0.1))


def test_advance_gated_history_recovery_parity(tmp_path):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    reservoir = FDReservoir(multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, warmup=4, flatline_window=3,
                           input_step_threshold=0.5, advance_gated_history=True)
    scaler = FeatureScaler(mean=np.zeros(46), std=np.ones(46))
    readout = RidgeReadout()
    readout.w = np.zeros(46)
    readout.w[32] = 1.0
    readout.bias = 0.0
    values = np.r_[np.linspace(0.1, 0.5, 12), np.zeros(20), 0.4, 0.45, 0.5]
    py_healing = deepcopy(healing)
    raw = collect(deepcopy(reservoir), values, heal=py_healing, standardize=False)
    assert py_healing.flatline_history[31] and not py_healing.flatline_history[32]
    assert raw[32, 32] == pytest.approx(0.4)
    assert np.ptp(raw[16:32, 32]) > 1e-4
    export_to_c(reservoir, healing, scaler, readout, tmp_path, fast_tanh=False)
    actual = CRunner(tmp_path).process_double(values)
    np.testing.assert_allclose(actual, readout.predict(scaler.transform(raw)),
                               rtol=0, atol=1e-7)


@pytest.mark.parametrize("advance", [False, True])
def test_state_and_rodata_budgets(tmp_path, advance):
    compiler = shutil.which("gcc") or shutil.which("clang")
    size = shutil.which("size")
    if not compiler or not size:
        pytest.skip("C compiler and size are required")
    export_to_c(*pipeline(advance_gated_history=advance), tmp_path)
    small = CRunner(tmp_path, opt_level="-Os")
    optimized = CRunner(tmp_path)
    assert small.measure_rodata() <= 24 * 1024
    assert optimized.opt_level == "-O3"
    assert optimized.measure_rodata() > 0
    assert small.state_size <= 2048


@pytest.mark.parametrize("opt_level", ["-O1", "-O0", "-Ofast", "O3", "", None])
def test_runner_rejects_unsupported_optimization_levels(tmp_path, opt_level):
    with pytest.raises(ValueError, match="opt_level"):
        CRunner(tmp_path, opt_level=opt_level)


def test_rodata_measurement_reports_missing_size_utility(tmp_path, monkeypatch):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    export_to_c(*pipeline(), tmp_path)
    runner = CRunner(tmp_path)
    monkeypatch.setattr("fdprc.export_c.shutil.which",
                        lambda name: None if name == "size" else shutil.which(name))
    with pytest.raises(RuntimeError, match="`size` utility"):
        runner.measure_rodata()


def test_state_size_bound_fails_at_compile_time(tmp_path):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler unavailable")
    reservoir = FDReservoir(multi_timescale=True, complex_modes=True, delay_taps=(256,))
    healing = HealingLayer(reservoir.psi, adaptive=True)
    scaler = FeatureScaler(mean=np.zeros(46), std=np.ones(46))
    readout = RidgeReadout()
    readout.w, readout.bias = np.zeros(46), 0.0
    export_to_c(reservoir, healing, scaler, readout, tmp_path)
    result = subprocess.run([compiler, "-std=c99", "-c", str(tmp_path / "fdprc_model.c"),
                             "-o", str(tmp_path / "model.o")],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "fdprc_state_size_check" in result.stderr


@pytest.mark.parametrize("threshold", [0.0, 0.5])
@pytest.mark.parametrize("advance", [False, True])
def test_export_is_strict_c99_and_has_no_heap_calls(tmp_path, threshold, advance):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler unavailable")
    export_to_c(*pipeline(input_step_threshold=threshold, advance_gated_history=advance), tmp_path)
    source = Path(tmp_path, "fdprc_model.c")
    subprocess.run([compiler, "-std=c99", "-pedantic", "-Wall", "-Wextra", "-Werror",
                    "-c", str(source), "-o", str(tmp_path / "model.o")], check=True)
    contents = source.read_text()
    assert all(token not in contents for token in ("malloc(", "calloc(", "realloc(", "free("))
    if shutil.which("nm"):
        undefined = subprocess.run(["nm", "-u", str(tmp_path / "model.o")], check=True,
                                   capture_output=True, text=True).stdout
        assert not any(name in undefined for name in ("malloc", "calloc", "realloc", "free"))


def test_reexport_does_not_reuse_loaded_shared_library(tmp_path):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    export_to_c(*pipeline(seed=1), tmp_path)
    first = CRunner(tmp_path)
    export_to_c(*pipeline(seed=2), tmp_path)
    second = CRunner(tmp_path)
    values = np.linspace(-0.2, 0.3, 80, dtype=np.float32)
    first_values = first.process(values)
    second_values = second.process(values)
    assert not np.array_equal(first_values, second_values)
    first.reset()
    np.testing.assert_array_equal(first.process(values), first_values)

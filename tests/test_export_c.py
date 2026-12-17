from copy import deepcopy
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from fdprc import CRunner, FDReservoir, FeatureScaler, HealingLayer, RidgeReadout, collect, export_to_c


def pipeline(seed=42, **healing_options):
    reservoir = FDReservoir(seed=seed, multi_timescale=True, complex_modes=True)
    healing = HealingLayer(reservoir.psi, adaptive=True, **healing_options)
    t = np.arange(600)
    train = (0.25 * np.sin(t * 0.1) + 0.1 * np.sin(t * 0.023)).astype(np.float32)
    raw = collect(deepcopy(reservoir), train, heal=deepcopy(healing), standardize=False)
    scaler = FeatureScaler().fit(raw)
    readout = RidgeReadout(alpha=1.0).fit(scaler.transform(raw), train)
    return reservoir, healing, scaler, readout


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
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)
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
    np.testing.assert_allclose(CRunner(tmp_path).process(inputs), expected, rtol=0, atol=1e-4)
    initial_flatline = np.zeros(100, dtype=np.float32)
    raw = collect(deepcopy(reservoir), initial_flatline, heal=deepcopy(healing),
                  standardize=False, forecaster=(scaler, forecast), flatline_damping=0.25)
    expected = readout.predict(scaler.transform(raw))
    np.testing.assert_allclose(CRunner(tmp_path).process(initial_flatline), expected,
                               rtol=0, atol=1e-4)
    with pytest.raises(ValueError, match="flatline_damping"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path, flatline_damping=0.25)
    with pytest.raises(ValueError, match="forecast_readout"):
        export_to_c(reservoir, healing, scaler, readout, tmp_path, forecast_readout=RidgeReadout())


def test_export_rejects_unsupported_and_advanced_state(tmp_path):
    reservoir, healing, scaler, readout = pipeline()
    healing.input_step_threshold = 0.5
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


def test_export_is_strict_c99_and_has_no_heap_calls(tmp_path):
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("C compiler unavailable")
    export_to_c(*pipeline(), tmp_path)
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

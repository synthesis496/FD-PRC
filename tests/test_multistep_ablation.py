import importlib.util
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from fdprc import CRunner, export_to_c


path = Path(__file__).resolve().parents[1] / "benchmarks" / "03_multistep_ablation.py"
spec = importlib.util.spec_from_file_location("multistep_ablation", path)
ablation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ablation
spec.loader.exec_module(ablation)


def test_validation_rejects_held_out_data_and_preserves_fit_prefix():
    truth, sensor, _ = ablation.benchmark.make_trial(2)
    with pytest.raises(ValueError, match="training prefix"):
        ablation.validation_stream(truth, sensor, 2)
    training_truth = truth[:ablation.benchmark.TRAIN_END]
    training_sensor = sensor[:ablation.benchmark.TRAIN_END]
    y, x = ablation.validation_stream(training_truth, training_sensor, 2)
    mean, std = training_sensor[:ablation.FIT_END].mean(), training_sensor[:ablation.FIT_END].std()
    np.testing.assert_allclose(x[:ablation.FIT_END],
                               (training_sensor[:ablation.FIT_END] - mean) / std, atol=1e-6)
    np.testing.assert_allclose(y[:ablation.FIT_END],
                               (training_truth[:ablation.FIT_END] - mean) / std)
    changed = training_sensor.copy()
    changed[ablation.FIT_END:] += 10
    _, changed_x = ablation.validation_stream(training_truth, changed, 2)
    np.testing.assert_array_equal(x[:ablation.FIT_END], changed_x[:ablation.FIT_END])


def test_selection_does_not_read_held_out_prefix(monkeypatch):
    monkeypatch.setattr(ablation, "GAMMAS", (0.2,))
    monkeypatch.setattr(ablation, "RADII", (0.9,))
    monkeypatch.setattr(ablation, "ALPHAS", (0.05, 1.0))
    truth, sensor, _ = ablation.benchmark.make_trial(3)
    stop = ablation.benchmark.TRAIN_END
    first, scores = ablation.select_settings(truth[:stop], sensor[:stop], 3)
    truth[stop:] += 100
    sensor[stop:] -= 100
    second, changed = ablation.select_settings(truth[:stop], sensor[:stop], 3)
    assert first == second
    assert scores == changed
    assert len(scores) == 4


def test_fitted_gate_and_readout_ignore_future_targets_and_inputs():
    truth, sensor, _ = ablation.benchmark.make_trial(5)
    truth, sensor = truth[:300].copy(), sensor[:300].astype(np.float32)
    changed_truth, changed_sensor = truth.copy(), sensor.copy()
    changed_truth[180:] += 100
    changed_sensor[240:] -= 100
    first = ablation.fd_features(sensor, truth, 180, 5, 0.2, 0.9, None)
    second = ablation.fd_features(changed_sensor, changed_truth, 180, 5, 0.2, 0.9, None)
    first_readout = ablation.fit_readout(first[0], truth, 180, 20, 1.0)
    second_readout = ablation.fit_readout(second[0], changed_truth, 180, 20, 1.0)
    np.testing.assert_array_equal(first[3].mean, second[3].mean)
    np.testing.assert_array_equal(first[4].w, second[4].w)
    np.testing.assert_array_equal(first_readout.w, second_readout.w)
    np.testing.assert_allclose(first[0][:240], second[0][:240])


@pytest.mark.parametrize("damping", [None, 0.25])
def test_forecast_feedback_matches_c99_during_flatline(tmp_path, damping):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    truth, sensor, _ = ablation.benchmark.make_trial(4)
    sensor = sensor[:300].astype(np.float32)
    sensor[210:235] = sensor[209]
    truth = truth[:300]
    features, reservoir, healer, scaler, forecaster = ablation.fd_features(
        sensor, truth, 180, 4, gamma=0.2, radius=0.9, damping=damping)
    readout = ablation.fit_readout(features, truth, 180, 20, 0.05)
    export_to_c(reservoir, healer, scaler, readout, tmp_path,
                forecast_readout=forecaster, flatline_damping=damping, fast_tanh=False)
    np.testing.assert_allclose(CRunner(tmp_path).process(sensor), readout.predict(features),
                               rtol=0, atol=1e-6)


def test_table_export_preserves_sensitive_closed_loop_forecast(tmp_path):
    if not (shutil.which("gcc") or shutil.which("clang")):
        pytest.skip("C compiler unavailable")
    truth, sensor, _ = ablation.benchmark.make_trial(51)
    sensor = sensor.astype(np.float32)
    features, reservoir, healer, scaler, forecast = ablation.fd_features(
        sensor, truth, 900, 51, gamma=0.08, radius=0.95, damping=None)
    readout = ablation.fit_readout(features, truth, 900, 10, 10.0)
    export_to_c(reservoir, healer, scaler, readout, tmp_path, forecast_readout=forecast)
    np.testing.assert_allclose(CRunner(tmp_path).process(sensor), readout.predict(features),
                               rtol=0, atol=1e-6)

import importlib.util
from pathlib import Path

import numpy as np
import pytest


path = Path(__file__).resolve().parents[1] / "benchmarks" / "02_fault_recovery.py"
spec = importlib.util.spec_from_file_location("fault_recovery_benchmark", path)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_faults_are_reproducible_separated_and_test_only():
    truth, sensor, events = benchmark.make_trial(3)
    other_truth, other_sensor, other_events = benchmark.make_trial(3)
    np.testing.assert_array_equal(truth, other_truth)
    np.testing.assert_array_equal(sensor, other_sensor)
    assert events == other_events
    assert [event["kind"] for event in events].count("flatline") == 2
    assert [event["kind"] for event in events].count("spike") == 4
    for event in events:
        assert event["start"] >= benchmark.TRAIN_END
        if event["kind"] == "flatline":
            assert event["end"] - event["start"] == 25
            assert np.all(sensor[event["start"]:event["end"]] == sensor[event["start"] - 1])
    for first, second in zip(events, events[1:]):
        assert second["start"] - first["end"] >= benchmark.RECOVERY_WINDOW + max(benchmark.HORIZONS)


def test_forecasts_use_no_future_inputs_or_test_targets():
    truth, sensor, _ = benchmark.make_trial(1)
    train_end = 200
    truth, sensor = truth[:300], sensor[:300]
    threshold = benchmark.step_threshold(sensor, train_end)
    altered_truth, altered_sensor = truth.copy(), sensor.copy()
    altered_truth[train_end:] += 100
    altered_sensor[250:] += 100
    for model in (
        lambda s, y: benchmark.forecast_fd(s, y, train_end, 1, threshold),
        lambda s, y: benchmark.forecast_esn(s, y, train_end, 1, threshold, True),
        lambda s, y: benchmark.forecast_esn(s, y, train_end, 1, threshold, False),
    ):
        original, changed = model(sensor, truth), model(altered_sensor, altered_truth)
        for horizon in benchmark.HORIZONS:
            np.testing.assert_allclose(original[horizon][:250], changed[horizon][:250])


def test_recovery_requires_consecutive_successes_and_reports_censoring():
    errors = np.ones(100)
    errors[12:17] = 0.1
    assert benchmark.recovery_delay(errors, 10) == (2, True)
    errors[14] = 1.0
    assert benchmark.recovery_delay(errors, 10) == (60, False)
    with pytest.raises(ValueError, match="window"):
        benchmark.recovery_delay(errors, 50)


def test_paired_statistics_and_holm_adjustment():
    assert benchmark.paired_sign_flip([1, 2], [1, 2], draws=1000) == 1
    assert benchmark.paired_sign_flip([1, 2, 3], [0, 0, 0], draws=1000) < 0.4
    np.testing.assert_allclose(benchmark.holm_adjust([0.04, 0.01, 0.03]),
                               [0.06, 0.03, 0.06])
    with pytest.raises(ValueError, match="matching"):
        benchmark.paired_sign_flip([1, 2], [1], draws=100)


def test_trial_scores_all_models_horizons_and_faults():
    trial = benchmark.run_trial(0)
    for model in benchmark.MODELS:
        for horizon in benchmark.HORIZONS:
            scores = trial["scores"][model][horizon]
            assert np.isfinite(scores["nrmse"])
            assert len(scores["recovery"]) == 6
            assert all(0 <= event["delay"] <= 60 for event in scores["recovery"])

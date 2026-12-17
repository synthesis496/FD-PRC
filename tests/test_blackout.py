import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("fig9_sensor_blackout")


def test_sustained_recovery_requires_full_window(benchmark):
    errors = [3, 0.1, 0.1, 3, 0.1, 0.1, 0.1]
    assert benchmark.sustained_recovery(errors, baseline=0.1, start=0, window=3) == 7
    assert benchmark.sustained_recovery(errors, baseline=0.001, start=0, window=3) is None


def test_blackout_experiment_uses_same_faults_and_finite_online_metrics(benchmark):
    result = benchmark.run_benchmark()
    begin = result["blackout_at"]
    end = begin + result["blackout_length"]
    assert end - begin == 20
    assert np.all(result["raw_observed"][begin:end] == 0)
    changed = np.flatnonzero(result["raw_observed"] != result["raw_target"])
    np.testing.assert_array_equal(changed, np.r_[result["spikes"], np.arange(begin, end)])
    for metrics in result["results"].values():
        assert np.isfinite(metrics["prediction"][700:]).all()
        assert np.isfinite(metrics["post_nrmse"])
        assert metrics["recovery_steps"] is None or metrics["recovery_steps"] >= 10


def test_blackout_rejects_faults_in_training(benchmark):
    with pytest.raises(ValueError):
        benchmark.run_benchmark(train_end=950)

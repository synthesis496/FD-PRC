import importlib
from pathlib import Path

import numpy as np
import pytest

from fdprc.data import mackey_glass


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("fig10_blind_blackout")


def test_hidden_blackout_truth_and_future_cannot_change_predictions(benchmark):
    target = mackey_glass(T=1255)
    changed = target.copy()
    changed[1200:] += 20
    original = benchmark.run_trial(11, target=target)
    altered = benchmark.run_trial(11, target=changed)
    assert np.all(original["sensor"][1200:1225] == 0)
    assert len(original["spikes"]) == 3
    assert original["detected_impulses"] == list(original["spikes"])
    for name in ("FD-PRC + adaptive healing", "FD-PRC without healing", "ESN"):
        np.testing.assert_array_equal(original["predictions"][name],
                                      altered["predictions"][name])
        assert original["predictions"][name].shape == (25,)
        assert np.isfinite(original["nrmse"][name])
        assert original["nrmse"][name] != altered["nrmse"][name]


def test_blackout_training_and_sensor_input_are_separated(benchmark):
    with pytest.raises(ValueError, match="training"):
        benchmark.run_trial(3, train_end=950)
    with pytest.raises(ValueError, match="blackout_length"):
        benchmark.run_trial(3, blackout_length=0)


def test_paired_sign_flip_test_and_shape_validation(benchmark):
    assert benchmark.paired_permutation_pvalue([1, 2, 3], [0, 0, 0]) == pytest.approx(0.25)
    assert benchmark.paired_permutation_pvalue([0, 0], [0, 0]) == 1.0
    with pytest.raises(ValueError, match="matching"):
        benchmark.paired_permutation_pvalue([1, 2], [1])

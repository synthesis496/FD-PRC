import importlib.util
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location(
    "ecg_denoising", Path(__file__).resolve().parents[1] / "examples" / "ecg_denoising.py"
)
ecg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ecg)


def test_synthetic_ecg_is_deterministic_and_denoising_is_held_out():
    time, clean, observed, spikes = ecg.synthetic_ecg()
    assert len(time) == len(clean) == len(observed) == 2400
    assert np.array_equal(observed, ecg.synthetic_ecg()[2])
    assert np.all(spikes >= 1000)
    prediction, events = ecg.denoise(observed, clean)
    altered_clean = clean.copy()
    altered_clean[1000:] += 100
    altered_prediction, _ = ecg.denoise(observed, altered_clean)
    assert np.array_equal(prediction, altered_prediction)
    future_changed = observed.copy()
    future_changed[1600:] += 20
    future_prediction, _ = ecg.denoise(future_changed, clean)
    np.testing.assert_array_equal(prediction[:1600], future_prediction[:1600])
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(events, spikes)
    normal_qrs = np.flatnonzero(clean > 0.5)
    assert not np.intersect1d(np.setdiff1d(events, spikes), normal_qrs).size
    heldout_rmse = np.sqrt(np.mean((prediction[1000:] - clean[1000:]) ** 2))
    assert heldout_rmse <= 0.1016

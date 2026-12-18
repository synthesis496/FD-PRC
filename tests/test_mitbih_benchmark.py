import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    "mitbih_benchmark", Path(__file__).resolve().parents[1] / "experimental" / "mitbih_benchmark.py"
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_source_fallback_and_live_record_parity(monkeypatch):
    clean, beats, _ = benchmark.load_record(offline=True)
    assert len(clean) == 10000
    assert len(beats) == 35

    def unavailable(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setitem(sys.modules, "wfdb", SimpleNamespace(rdrecord=unavailable))
    with pytest.warns(RuntimeWarning, match="using bundled"):
        fallback, fallback_beats, source = benchmark.load_record()
    np.testing.assert_array_equal(fallback, clean)
    np.testing.assert_array_equal(fallback_beats, beats)
    assert "bundled" in source

    record = SimpleNamespace(fs=360, units=["mV"], p_signal=clean[:, None])
    annotations = SimpleNamespace(sample=np.r_[18, beats], symbol=["+"] + ["N"] * len(beats))
    monkeypatch.setitem(sys.modules, "wfdb", SimpleNamespace(
        rdrecord=lambda *args, **kwargs: record,
        rdann=lambda *args, **kwargs: annotations))
    actual, actual_beats, source = benchmark.load_record()
    np.testing.assert_array_equal(actual, clean)
    np.testing.assert_array_equal(actual_beats, beats)
    assert "PhysioNet" in source


def test_template_validation_only_reads_training_portion():
    clean, _, _ = benchmark.load_record(offline=True)
    scores = benchmark.validate_templates(clean, train_len=1000)
    changed = clean.copy()
    changed[1000:] = np.nan
    assert scores == benchmark.validate_templates(changed, train_len=1000)
    assert np.isfinite(list(scores.values())).all()


def test_gate_calibration_uses_only_training_observations():
    observed = np.sin(np.arange(200) / 10)
    threshold = benchmark.calibrate_step_threshold(observed, 100)
    observed[100:] = np.nan
    assert benchmark.calibrate_step_threshold(observed, 100) == threshold
    assert threshold == pytest.approx(np.quantile(np.abs(np.diff(observed[:100])), 0.999))


def test_cross_record_model_is_frozen_and_causal(monkeypatch):
    clean, beats, _ = benchmark.load_record(offline=True)
    observed, _, _ = benchmark.corrupt(clean, beats, 5000)
    model = benchmark.fit_cross_record_model(observed[:1000], clean[:1000])
    assert model.step_threshold == benchmark.calibrate_step_threshold(observed, 1000)
    _, _, raw, _ = benchmark.shared_healed_predict(observed[:1001], clean[:1001], 1000, 42, 3)
    reference_scaler = benchmark.FeatureScaler().fit(raw[:1000])
    np.testing.assert_allclose(model.scaler.mean, reference_scaler.mean, atol=1e-12)
    np.testing.assert_allclose(model.scaler.std, reference_scaler.std, atol=1e-12)
    frozen = [model.scaler.mean.copy(), model.scaler.std.copy(),
              model.readout.w.copy(), model.forecast.w.copy()]
    biases = (model.readout.bias, model.forecast.bias, model.step_threshold)

    def no_fit(*args, **kwargs):
        raise AssertionError("target inference must not fit readouts or scaler")

    monkeypatch.setattr(benchmark.FeatureScaler, "fit", no_fit)
    monkeypatch.setattr(benchmark.RidgeReadout, "fit", no_fit)
    monkeypatch.setattr(benchmark, "calibrate_step_threshold", no_fit)
    target = observed[5000:5700].copy()
    prediction, trace = benchmark.cross_record_predict(model, target)
    target[500:] += 10
    changed, _ = benchmark.cross_record_predict(model, target)
    np.testing.assert_array_equal(prediction[:500], changed[:500])
    assert len(trace.flatline_history) == len(target)
    for before, after in zip(frozen, (model.scaler.mean, model.scaler.std,
                                      model.readout.w, model.forecast.w)):
        np.testing.assert_array_equal(before, after)
    assert biases == (model.readout.bias, model.forecast.bias, model.step_threshold)


def test_cross_record_fallback_uses_only_source_heldout_and_is_labeled():
    source, beats, _ = benchmark.load_record(offline=True)
    targets = benchmark.cross_record_targets(source, beats, offline=True)
    altered = source.copy()
    altered[:5000] += 100
    other = benchmark.cross_record_targets(altered, beats, offline=True)
    assert len(targets) == 3
    for (name, signal, target_beats), (_, changed, _) in zip(targets, other):
        assert "synthetic" in name and "record 100" in name
        assert len(signal) == 10000 and np.all(np.diff(target_beats) >= 0)
        np.testing.assert_array_equal(signal, changed)


def test_cross_record_loads_independent_records(monkeypatch):
    source, beats, _ = benchmark.load_record(offline=True)
    seen = []

    def rdrecord(name, **kwargs):
        seen.append(name)
        return SimpleNamespace(fs=360, units=["mV"], sig_name=["MLII"],
                               p_signal=np.full((10000, 1), int(name)))

    monkeypatch.setitem(sys.modules, "wfdb", SimpleNamespace(
        rdrecord=rdrecord,
        rdann=lambda name, extension, **kwargs: SimpleNamespace(
            sample=beats, symbol=["N"] * len(beats))))
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(
        exceptions=SimpleNamespace(RequestException=OSError)))
    targets = benchmark.cross_record_targets(source, beats)
    assert seen == ["101", "103", "105"]
    assert [name for name, _, _ in targets] == ["record 101", "record 103", "record 105"]


def test_faults_metrics_and_no_test_target_or_future_leakage(monkeypatch, tmp_path):
    clean, beats, _ = benchmark.load_record(offline=True)
    observed, spikes, dropouts = benchmark.corrupt(clean, beats, 5000)
    assert not np.any(spikes[:5000] | dropouts[:5000])
    assert spikes.sum() == 18
    assert dropouts.sum() == 45
    assert np.all(observed[dropouts] == 0)
    assert np.any(spikes[beats])
    assert np.any(dropouts[beats])
    np.testing.assert_array_equal(observed, benchmark.corrupt(clean, beats, 5000)[0])

    result = benchmark.run_benchmark(clean, beats)
    assert set(result["metrics"]) == {
        "FD + healing + template", "FD + healing (spike only)", "FD without healing", "ESN",
        "Causal 10-tap ridge", "Corrupted input"
    }
    for metric in result["metrics"].values():
        assert all(np.isfinite(value) for value in metric.values())
        assert metric["runtime_ms"] >= 0
    score = result["gate_scores"]
    assert score["tp"] <= score["spike_samples"] == 18
    assert score["flagged"] >= score["tp"]
    assert 0 <= score["precision"] <= 1 and 0 <= score["recall"] <= 1
    starts = np.flatnonzero(dropouts & ~np.r_[False, dropouts[:-1]])
    for start in starts:
        np.testing.assert_array_equal(result["flatlines"][start:start + 15],
                                      [False, False] + [True] * 13)
        assert not result["flatlines"][start + 15]
        rollout = slice(start + 2, start + 15)
        accepted = result["accepted_inputs"][rollout]
        np.testing.assert_allclose(accepted, result["forecasts"][rollout])
        assert np.ptp(accepted) > 0.01
    assert not np.any(result["flatlines"][5000:] & ~dropouts[5000:])
    figure = tmp_path / "figure.svg"
    benchmark.save_figure(result, figure)
    assert figure.read_text().startswith("<?xml")

    monkeypatch.setattr(benchmark, "corrupt", lambda *args: (observed, spikes, dropouts))
    changed = clean.copy()
    changed[5000:] += 10
    target_changed = benchmark.run_benchmark(changed, beats)
    for name in result["predictions"]:
        np.testing.assert_array_equal(result["predictions"][name], target_changed["predictions"][name])

    changed_observed = observed.copy()
    changed_observed[8000:] += 10
    monkeypatch.setattr(benchmark, "corrupt", lambda *args: (changed_observed, spikes, dropouts))
    future_changed = benchmark.run_benchmark(clean, beats)
    for name in result["predictions"]:
        np.testing.assert_allclose(result["predictions"][name][:8000],
                                   future_changed["predictions"][name][:8000], atol=1e-12)


def test_gate_counts_beat_false_alarms_separately():
    gate = np.zeros(150, dtype=bool)
    spikes = np.zeros_like(gate)
    dropouts = np.zeros_like(gate)
    spikes[90:93] = True
    gate[[90, 91, 131]] = True
    scores = benchmark.gate_scores(gate, spikes, dropouts, [91, 130], 50, radius=5)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)
    assert scores["eligible_beats"] == scores["beat_false_alarms"] == 1


def test_calibrated_gate_improves_bundled_ecg_spike_precision_and_rmse():
    clean, beats, _ = benchmark.load_record(offline=True)
    observed, spikes, dropouts = benchmark.corrupt(clean, beats, 5000)
    results = []
    for calibrated in (False, True):
        prediction, trace, _, _ = benchmark.shared_healed_predict(
            observed, clean, 5000, 42, 3, calibrate_gate=calibrated)
        flags = np.asarray(trace.input_gate_history) >= 0.5
        scores = benchmark.gate_scores(flags & ~trace.flatline_history,
                                       spikes, dropouts, beats, 5000)
        rmse = np.sqrt(np.mean((prediction[5000:] - clean[5000:]) ** 2))
        results.append((scores, rmse))
    assert results[1][0]["precision"] > results[0][0]["precision"]
    assert results[1][0]["recall"] >= results[0][0]["recall"]
    assert results[1][1] < results[0][1]


def test_shared_stream_matches_collect_and_runs_one_state_update_per_sample(monkeypatch):
    inputs = 0.1 * np.sin(np.arange(160) * 0.2)
    inputs[120:135] = 0
    step_calls = []
    original = benchmark.FDReservoir.step

    def counted(self, value, index, **kwargs):
        step_calls.append(index)
        return original(self, value, index, **kwargs)

    monkeypatch.setattr(benchmark.FDReservoir, "step", counted)
    _, healing, actual, forecasts = benchmark.shared_healed_predict(inputs, inputs, 100, 42, 3)
    assert step_calls == list(range(len(inputs)))
    assert any(healing.flatline_history[122:135])
    reservoir = benchmark.FDReservoir(seed=42, multi_timescale=True, complex_modes=True)
    expected = benchmark.collect(
        reservoir, inputs, heal=benchmark.HealingLayer(reservoir.psi, adaptive=True,
                                                        warmup=50, flatline_window=3),
        standardize=False, input_predictions=forecasts)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("calibrate_gate", [False, True])
def test_compiled_backend_matches_python_and_ignores_test_targets(calibrate_gate):
    pytest.importorskip("numba")
    clean, _, _ = benchmark.load_record(offline=True)
    clean = clean[:1800]
    observed = clean + np.random.default_rng(42).normal(0, 0.035, len(clean))
    observed[1200:1215] = 0.0
    observed[1600:1645] = 0.25
    observed[1500] += 2.0
    dropouts = np.zeros(len(clean), dtype=bool)
    dropouts[1200:1215] = True
    python = benchmark.shared_healed_predict(observed, clean, 1000, 42, 3,
                                             calibrate_gate=calibrate_gate)
    compiled = benchmark.compiled_healed_predict(observed, clean, 1000, 42, 3,
                                                 calibrate_gate=calibrate_gate)
    for index in (0, 2, 3):
        np.testing.assert_allclose(compiled[index], python[index], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(compiled[1].input_gate_history, python[1].input_gate_history,
                               rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(compiled[1].flatline_history, python[1].flatline_history)
    assert np.any(dropouts & compiled[1].flatline_history)
    assert np.all(compiled[1].flatline_history[1602:1645])
    assert np.isfinite(compiled[3][1602:1645]).all()
    changed = clean.copy()
    changed[1000:] = np.nan
    altered = benchmark.compiled_healed_predict(observed, changed, 1000, 42, 3,
                                                calibrate_gate=calibrate_gate)
    np.testing.assert_array_equal(compiled[0], altered[0])


@pytest.mark.parametrize("dim", [32, 64])
def test_compiled_esn_matches_unmodified_collect(dim):
    pytest.importorskip("numba")
    from _mitbih_numba import esn_features

    inputs = np.random.default_rng(42).normal(size=300)
    esn = benchmark.StandardESN(dim=dim, seed=42)
    accelerated = esn_features(inputs, esn.weights, esn.input_weights)
    expected = benchmark.collect(benchmark.StandardESN(dim=dim, seed=42),
                                 inputs, standardize=False)
    np.testing.assert_allclose(accelerated, expected, rtol=1e-10, atol=1e-12)

import importlib.util
import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from fdprc import QuantumFDReservoir
from fdprc.quantum import ibm_backend, nisq_noise_model

spec = importlib.util.spec_from_file_location(
    "quantum_benchmark", Path(__file__).resolve().parents[1] / "examples" / "quantum_benchmark.py"
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


@pytest.mark.parametrize("qubits", [4, 5, 6])
def test_finite_shot_features_and_circuit_structure(qubits):
    reservoir = QuantumFDReservoir(n_qubits=qubits, shots=1024, seed=3)
    operations = reservoir.circuit.count_ops()
    assert operations["reset"] == 1
    assert operations["cx"] >= qubits - 1
    assert operations["ry"] >= 2 * qubits
    features = reservoir.step(0.3)
    probabilities = features[qubits:]
    assert features.shape == (qubits + 2**qubits,)
    assert np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1.0)
    states = np.arange(2**qubits)
    expected = [probabilities @ (1 - 2 * ((states >> bit) & 1))
                for bit in range(qubits)]
    np.testing.assert_allclose(features[:qubits], expected)
    np.testing.assert_allclose(probabilities * 1024, np.round(probabilities * 1024))


def test_noisy_shots_are_seeded_and_healing_screens_input():
    signal = np.r_[np.full(30, 0.1), 4.0, np.zeros(5), 0.1]
    first = QuantumFDReservoir(noisy=True, healing=True, seed=9)
    second = QuantumFDReservoir(noisy=True, healing=True, seed=9)
    a = np.asarray([first.step(value) for value in signal])
    b = np.asarray([second.step(value) for value in signal])
    np.testing.assert_array_equal(a, b)
    assert first.healing.input_gate_history[30] >= 0.5
    assert np.all(np.asarray(first.healing.flatline_history)[33:36])
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a[:, 4:].sum(axis=1), 1.0)
    assert nisq_noise_model().noise_instructions
    ideal = QuantumFDReservoir(seed=9)
    noisy = QuantumFDReservoir(noisy=True, seed=9)
    assert not np.array_equal(ideal.step(0.7), noisy.step(0.7))


def test_missing_qiskit_is_reported_at_construction(monkeypatch):
    original_import = builtins.__import__

    def without_qiskit(name, *args, **kwargs):
        if name == "qiskit" or name.startswith("qiskit."):
            raise ImportError("Qiskit not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_qiskit)
    with pytest.raises(ImportError, match=r"fdprc\[quantum\]"):
        QuantumFDReservoir()


def test_ibm_runtime_sampler_local_fake_backend():
    pytest.importorskip("qiskit_ibm_runtime")
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2

    reservoir = QuantumFDReservoir(backend=FakeManilaV2(), shots=1024, healing=True)
    features = reservoir.step(0.2)
    assert features.shape == (20,)
    assert np.isfinite(features).all()
    assert features[4:].sum() == pytest.approx(1.0)


def test_ibm_token_is_required_and_passed_without_persistence(monkeypatch):
    runtime = pytest.importorskip("qiskit_ibm_runtime")
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    with pytest.raises(ValueError, match="IBM_QUANTUM_TOKEN"):
        ibm_backend()
    calls = {}
    fake_backend = SimpleNamespace(simulator=False, num_qubits=5)

    class Service:
        def __init__(self, **kwargs):
            calls["credentials"] = kwargs

        def least_busy(self, **kwargs):
            calls["selection"] = kwargs
            return fake_backend

    monkeypatch.setattr(runtime, "QiskitRuntimeService", Service)
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", "test-token")
    assert ibm_backend() is fake_backend
    assert calls["credentials"] == {"channel": "ibm_quantum_platform", "token": "test-token"}
    assert calls["selection"]["simulator"] is False


@pytest.mark.parametrize("kwargs", [
    {"n_qubits": 3}, {"n_qubits": 7}, {"n_qubits": True}, {"shots": 0},
    {"noisy": "yes"}, {"healing": 1},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        QuantumFDReservoir(**kwargs)


def test_benchmark_smoke_and_no_test_target_or_future_input_leakage(monkeypatch, tmp_path):
    original = benchmark.make_stream(100, 60)
    result = benchmark.benchmark(samples=100, train_len=60, shots=1024)
    assert set(result["metrics"]) == {"Ideal finite-shot", "Noisy", "Noisy + healing"}
    assert all(np.isfinite(value) for value in result["metrics"].values())
    assert result["gates"]["Noisy + healing"][original[2]].all()
    fig = tmp_path / "quantum.svg"
    benchmark.save_figure(result, fig)
    assert fig.read_text().startswith("<?xml")

    clean, observed, spikes, dropout = original
    altered_clean = clean.copy()
    altered_clean[60:] += 100
    monkeypatch.setattr(benchmark, "make_stream",
                        lambda *args: (altered_clean, observed, spikes, dropout))
    changed = benchmark.benchmark(samples=100, train_len=60, shots=1024)
    for name in result["predictions"]:
        np.testing.assert_array_equal(result["predictions"][name], changed["predictions"][name])

    altered_input = observed.copy()
    altered_input[85:] += 20
    monkeypatch.setattr(benchmark, "make_stream",
                        lambda *args: (clean, altered_input, spikes, dropout))
    changed = benchmark.benchmark(samples=100, train_len=60, shots=1024)
    for name in result["features"]:
        np.testing.assert_array_equal(result["features"][name][:85], changed["features"][name][:85])

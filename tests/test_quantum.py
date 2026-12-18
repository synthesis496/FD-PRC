import importlib.util
import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qiskit")
pytest.importorskip("qiskit_aer")

from experimental.quantum import QuantumFDReservoir, ibm_backend, nisq_noise_model

spec = importlib.util.spec_from_file_location(
    "quantum_benchmark", Path(__file__).resolve().parents[1] / "experimental" / "quantum_benchmark.py"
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
    batched = reservoir.process([0.1, 0.3])
    assert batched.shape == (2, 20)
    persistent = QuantumFDReservoir(backend=FakeManilaV2(), shots=1024, persistent_memory=True)
    assert persistent.process([0.1, 0.3]).shape == (2, 6)
    echoed = QuantumFDReservoir(backend=FakeManilaV2(), shots=128, persistent_memory=True,
                                golden_decoupling=True)
    assert echoed.process([0.1, 0.3, 0.2]).shape == (3, 6)


def test_ibm_stream_submits_one_job_and_replays_healing_in_order():
    class Sampler:
        def __init__(self):
            self.calls = []
            self.circuits = []

        def run(self, circuits, shots):
            self.calls.append(len(circuits))
            self.circuits.extend(circuits)
            items = [SimpleNamespace(data=SimpleNamespace(
                c=SimpleNamespace(get_counts=lambda: {"0000": shots}))) for _ in circuits]
            return SimpleNamespace(result=lambda: items)

    values = np.r_[np.full(30, 0.1), 4.0, np.zeros(5), 0.1]
    batched = QuantumFDReservoir(shots=128, healing=True)
    batched._local = False
    batched._sampler = Sampler()
    actual = batched.process(values)
    sequential = QuantumFDReservoir(shots=128, healing=True)
    sequential._local = False
    sequential._sampler = Sampler()
    expected = np.asarray([sequential.step(value) for value in values])
    assert batched._sampler.calls == [len(values)]
    assert sequential._sampler.calls == [1] * len(values)
    assert batched._sampler.circuits == sequential._sampler.circuits
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(batched.history, sequential.history)
    np.testing.assert_array_equal(batched.healing.input_gate_history,
                                  sequential.healing.input_gate_history)


def test_persistent_circuit_measures_only_readout_and_retains_memory():
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit.quantum_info import partial_trace

    reservoir = QuantumFDReservoir(shots=8192, persistent_memory=True, seed=3)
    circuit = reservoir._persistent_circuit([[0.3] * 4] * 2)
    for instruction in circuit.data:
        if instruction.operation.name in ("measure", "reset"):
            assert all(circuit.find_bit(qubit).index < 2 for qubit in instruction.qubits)
    assert circuit.count_ops()["measure"] == 4
    assert circuit.count_ops()["reset"] == 2
    plus = QuantumCircuit(4, 4)
    plus.h(2)
    plus.compose(circuit, inplace=True)
    minus = QuantumCircuit(4, 4)
    minus.h(2)
    minus.z(2)
    minus.compose(circuit, inplace=True)
    simulator = AerSimulator()
    plus_counts = simulator.run(plus, shots=8192, seed_simulator=3).result().get_counts()
    minus_counts = simulator.run(minus, shots=8192, seed_simulator=3).result().get_counts()
    last_plus = sum(count for bits, count in plus_counts.items() if int(bits, 2) & 4)
    last_minus = sum(count for bits, count in minus_counts.items() if int(bits, 2) & 4)
    assert abs(last_plus - last_minus) > 200
    first_step = reservoir._persistent_circuit([[0.3] * 4])
    first_step.save_density_matrix()
    density = AerSimulator(method="density_matrix").run(
        first_step, shots=512, seed_simulator=3).result().data(0)["density_matrix"]
    memory = np.asarray(partial_trace(density, [0, 1]))
    assert np.max(np.abs(memory - np.diag(np.diag(memory)))) > 0.01
    result = reservoir.process([0.0, 0.1, 0.2])
    assert result.shape == (3, 6)
    np.testing.assert_allclose(result[:, 2:].sum(axis=1), 1.0)
    with pytest.raises(ValueError, match="across jobs"):
        reservoir.process([0.3])
    with pytest.raises(ValueError, match="complete stream"):
        reservoir.step(0.3)


def test_golden_echo_structure_and_static_z_phase_cancellation():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RZGate
    from qiskit.quantum_info import Operator

    idle_ns = 1000
    echo = QuantumFDReservoir(persistent_memory=True, golden_decoupling=True,
                              memory_idle_ns=idle_ns)
    circuit = echo._persistent_circuit([[0.0] * 4] * 4)
    by_qubit = {qubit: [] for qubit in range(4)}
    for instruction in circuit.data:
        if instruction.operation.name in ("delay", "x"):
            for qubit in instruction.qubits:
                by_qubit[circuit.find_bit(qubit).index].append(instruction.operation.name)
    assert by_qubit[0] == by_qubit[1] == []
    phi = (1 + np.sqrt(5)) / 2
    patterns = [
        ["delay", "x", "delay", "x"] if (t * phi) % 1 >= 1 / phi
        else ["delay", "delay"]
        for t in range(3)
    ]
    assert by_qubit[2] == by_qubit[3] == sum(patterns, [])
    for time in (0, 1, 2):
        window = QuantumCircuit(4)
        echo._memory_idle(window, time)
        single = QuantumCircuit(1)
        for instruction in window.data:
            if window.qubits[2] not in instruction.qubits:
                continue
            if instruction.operation.name == "delay":
                single.rz(0.3, 0)
            elif instruction.operation.name == "x":
                single.x(0)
        target = Operator(QuantumCircuit(1)) if (time * phi) % 1 >= 1 / phi else Operator(RZGate(0.6))
        assert Operator(single).equiv(target)


def test_golden_echo_refocuses_coherent_aer_idle_error():
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    from experimental.quantum import nisq_noise_model

    simulator = AerSimulator(noise_model=nisq_noise_model(1000), max_parallel_threads=1)
    counts = []
    for enabled in (False, True):
        reservoir = QuantumFDReservoir(persistent_memory=True, golden_decoupling=enabled,
                                       memory_idle_ns=1000)
        circuit = QuantumCircuit(4, 1)
        circuit.h(2)
        reservoir._memory_idle(circuit, 1)
        circuit.h(2)
        circuit.measure(2, 0)
        compiled = transpile(circuit, simulator, optimization_level=1, seed_transpiler=3)
        assert compiled.count_ops()["delay"] == 4
        assert compiled.count_ops().get("x", 0) == (4 if enabled else 0)
        counts.append(simulator.run(compiled, shots=16384,
                                    seed_simulator=3).result().get_counts().get("1", 0))
    assert counts[1] < counts[0]


def test_persistent_circuit_prefix_does_not_depend_on_future_inputs():
    reservoir = QuantumFDReservoir(shots=128, persistent_memory=True, healing=True)
    original = np.r_[np.linspace(0, 0.3, 30), np.ones(10)]
    changed = original.copy()
    changed[30:] += 10
    first = reservoir._persistent_circuit(reservoir._prepare_batch(original))
    second = reservoir._persistent_circuit(reservoir._prepare_batch(changed))
    prefix_size = len(reservoir._persistent_circuit(reservoir._prepare_batch(original[:30])).data)
    for a, b in zip(first.data[:prefix_size], second.data[:prefix_size], strict=True):
        assert a.operation == b.operation
        assert [first.find_bit(q).index for q in a.qubits] == [second.find_bit(q).index for q in b.qubits]
        assert [first.find_bit(c).index for c in a.clbits] == [second.find_bit(c).index for c in b.clbits]


def test_persistent_sampler_extracts_each_mid_circuit_marginal():
    class Sampler:
        def __init__(self):
            self.calls = []

        def run(self, circuits, shots):
            self.calls.append(len(circuits))
            item = SimpleNamespace(data=SimpleNamespace(
                c=SimpleNamespace(get_counts=lambda: {"1001": shots})))
            return SimpleNamespace(result=lambda: [item])

    reservoir = QuantumFDReservoir(shots=128, persistent_memory=True)
    reservoir._local = False
    reservoir._sampler = Sampler()
    features = reservoir.process([0.1, 0.2])
    assert reservoir._sampler.calls == [1]
    np.testing.assert_array_equal(features[:, 2:], [[0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_array_equal(features[:, :2], [[-1, 1], [1, -1]])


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
    {"persistent_memory": 1}, {"persistent_memory": True, "n_readout_qubits": 4},
    {"n_readout_qubits": 0},
    {"golden_decoupling": True}, {"golden_decoupling": "yes"},
    {"persistent_memory": True, "golden_decoupling": True, "memory_idle_ns": 0},
    {"memory_idle_ns": 1000}, {"persistent_memory": True, "memory_idle_ns": 3},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        QuantumFDReservoir(**kwargs)


def test_benchmark_smoke_and_no_test_target_or_future_input_leakage(monkeypatch, tmp_path):
    original = benchmark.make_stream(100, 60)
    result = benchmark.benchmark(samples=100, train_len=60, shots=1024)
    assert set(result["metrics"]) == {"Ideal finite-shot", "Noisy", "Noisy + healing",
                                       "Noisy fresh 2-readout", "Noisy persistent",
                                       "Noisy persistent + golden echo",
                                       "Noisy persistent + healing"}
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
        if "persistent" not in name:
            np.testing.assert_array_equal(result["features"][name][:85], changed["features"][name][:85])

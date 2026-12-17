"""Finite-shot, Qiskit-backed Fibonacci-inspired quantum feature reservoir.

Each measurement starts a fresh circuit; temporal memory is a classical input
delay line, not a quantum state retained between jobs.
"""

import os

import numpy as np

from .healing import HealingLayer


def nisq_noise_model():
    """Illustrative gate and readout noise, not a device calibration."""
    try:
        from qiskit_aer.noise import (
            NoiseModel, ReadoutError, depolarizing_error, thermal_relaxation_error,
        )
    except ImportError as exc:
        raise ImportError("Install fdprc[quantum] for the quantum reservoir") from exc
    noise = NoiseModel()
    # Times and durations in nanoseconds: T1=100 us, T2=80 us.
    one = depolarizing_error(0.001, 1).compose(
        thermal_relaxation_error(100_000, 80_000, 50))
    two = depolarizing_error(0.01, 2).compose(
        thermal_relaxation_error(100_000, 80_000, 300).tensor(
            thermal_relaxation_error(100_000, 80_000, 300)))
    noise.add_all_qubit_quantum_error(one, ["ry", "rz"])
    noise.add_all_qubit_quantum_error(two, ["cx"])
    noise.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))
    return noise


def ibm_backend(name=None):
    """Select an IBM backend using an environment token; never persist credentials."""
    token = os.environ.get("IBM_QUANTUM_TOKEN")
    if not token:
        raise ValueError("IBM_QUANTUM_TOKEN is required for IBM hardware")
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as exc:
        raise ImportError("Install fdprc[quantum] for IBM hardware") from exc
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    if name:
        backend = service.backend(name)
        if backend.simulator:
            raise ValueError("IBM backend must be a physical QPU")
        if backend.num_qubits < 4:
            raise ValueError("IBM backend must have at least four qubits")
        return backend
    return service.least_busy(operational=True, simulator=False, min_num_qubits=4)


class QuantumFDReservoir:
    """Measured 4–6 qubit circuit with Fibonacci-scaled temporal input encoding.

    ``backend=None`` chooses a local finite-shot Aer simulator. Set ``noisy``
    for an illustrative Aer noise model, or supply an IBM backend. Healing is
    classical: it gates the input and contracts square-root count frequencies;
    it is not quantum error correction or an estimate of the quantum state.
    """

    def __init__(self, n_qubits=4, shots=1024, noisy=False, backend=None,
                 healing=False, seed=42):
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 4 <= n_qubits <= 6:
            raise ValueError("n_qubits must be an integer in [4, 6]")
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")
        if not isinstance(noisy, bool) or not isinstance(healing, bool):
            raise ValueError("noisy and healing must be booleans")
        if backend is not None and noisy:
            raise ValueError("noisy applies only to the local simulator")
        try:
            from qiskit import QuantumCircuit, transpile
            from qiskit.circuit import ParameterVector
        except ImportError as exc:
            raise ImportError("Install fdprc[quantum] for the quantum reservoir") from exc

        self.n_qubits, self.shots, self.seed = n_qubits, shots, seed
        self._local = backend is None
        if self._local:
            try:
                from qiskit_aer import AerSimulator
            except ImportError as exc:
                raise ImportError("Install fdprc[quantum] for the local simulator") from exc
            backend = AerSimulator(noise_model=nisq_noise_model() if noisy else None,
                                   max_parallel_threads=1)
        elif getattr(backend, "num_qubits", 0) < n_qubits:
            raise ValueError("backend does not have enough qubits")
        self.backend = backend
        self.parameters = ParameterVector("input", n_qubits)
        circuit = QuantumCircuit(n_qubits, n_qubits)
        fib = (1, 1, 2, 3, 5, 8)
        for qubit in range(n_qubits):
            circuit.ry(self.parameters[qubit], qubit)
            circuit.rz(self.parameters[qubit] / fib[qubit], qubit)
            circuit.ry(np.pi / (2 * fib[qubit]), qubit)
        for qubit in range(n_qubits // 2):
            circuit.cx(qubit, n_qubits - 1 - qubit)
        for qubit in range(n_qubits - 1):
            circuit.cx(qubit, qubit + 1)
        circuit.reset(0)
        circuit.ry(self.parameters[0] / 2, 0)
        circuit.measure(range(n_qubits), range(n_qubits))
        self.circuit = circuit
        self._compiled = transpile(circuit, backend, optimization_level=1,
                                   seed_transpiler=seed)
        self._sampler = None
        if not self._local:
            from qiskit_ibm_runtime import SamplerV2
            self._sampler = SamplerV2(mode=backend)
        self.healing = (HealingLayer(np.ones(2**n_qubits), adaptive=True,
                                     warmup=20, flatline_window=3)
                        if healing else None)
        self.history = []
        self.counts_history = []

    def step(self, value):
        """Return measured Z expectations and basis probabilities for one input."""
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("input must be finite")
        index = len(self.history)
        if self.healing:
            prediction = self.history[-1] if self.history else value
            accepted = self.healing.prepare_input(value, index, prediction)
        else:
            accepted = value
        self.history.append(accepted)
        delays = (0, 1, 2, 3, 5, 8)
        angles = [np.pi * np.tanh(self.history[index - lag])
                  if index >= lag else 0.0 for lag in delays[:self.n_qubits]]
        bound = self._compiled.assign_parameters(dict(zip(self.parameters, angles)))
        if self._local:
            counts = self.backend.run(bound, shots=self.shots,
                                      seed_simulator=self.seed + index).result().get_counts()
        else:
            result = self._sampler.run([bound], shots=self.shots).result()
            counts = result[0].data.c.get_counts()
        probabilities = np.zeros(2**self.n_qubits)
        for bitstring, count in counts.items():
            probabilities[int(bitstring.replace(" ", ""), 2)] += count
        total = probabilities.sum()
        if total <= 0 or not np.isclose(total, self.shots):
            raise ValueError("backend returned invalid shot counts")
        probabilities /= total
        self.counts_history.append(probabilities.copy())
        if self.healing:
            corrected = self.healing.apply_with_input(np.sqrt(probabilities), index, value)
            probabilities = np.abs(corrected) ** 2
            probabilities /= probabilities.sum()
        states = np.arange(len(probabilities))
        expectations = np.asarray([
            probabilities @ (1.0 - 2.0 * ((states >> bit) & 1))
            for bit in range(self.n_qubits)
        ])
        return np.concatenate((expectations, probabilities))

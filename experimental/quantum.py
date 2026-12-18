"""Finite-shot, Qiskit-backed Fibonacci-inspired quantum feature reservoir.

By default each input uses a fresh circuit and a classical input delay line.
The optional persistent mode keeps unmeasured memory qubits within one
time-ordered dynamic circuit, not between separate jobs.
"""

import os
from copy import deepcopy

import numpy as np

from fdprc.healing import HealingLayer


def nisq_noise_model(memory_idle_ns=0):
    """Illustrative gate, readout and optional memory-idle noise."""
    try:
        from qiskit.circuit.library import RZGate
        from qiskit_aer.noise import (
            NoiseModel, ReadoutError, coherent_unitary_error, depolarizing_error,
            thermal_relaxation_error,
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
    noise.add_all_qubit_quantum_error(one, ["ry", "rz", "x"])
    noise.add_all_qubit_quantum_error(two, ["cx"])
    if memory_idle_ns:
        half = memory_idle_ns / 2
        drift = coherent_unitary_error(RZGate(0.00024 * half).to_matrix())
        idle = drift.compose(thermal_relaxation_error(100_000, 80_000, half))
        noise.add_all_qubit_quantum_error(idle, ["delay"])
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
    ``persistent_memory`` measures and resets readout qubits between input
    steps within one circuit while leaving the other qubits unmeasured.
    ``golden_decoupling`` applies a phase-selected X echo to memory during
    two equal idle intervals; ``memory_idle_ns`` sets their total duration.
    The default idle duration is 1000 ns with echo, otherwise zero.
    Persistent streams must be supplied in one call to ``process``; quantum
    state cannot be retained across jobs.
    """

    def __init__(self, n_qubits=4, shots=1024, noisy=False, backend=None,
                 healing=False, seed=42, persistent_memory=False, n_readout_qubits=None,
                 golden_decoupling=False, memory_idle_ns=None):
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or not 4 <= n_qubits <= 6:
            raise ValueError("n_qubits must be an integer in [4, 6]")
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")
        if not all(isinstance(value, bool) for value in
                   (noisy, healing, persistent_memory, golden_decoupling)):
            raise ValueError("noisy, healing, persistent_memory and golden_decoupling must be booleans")
        if golden_decoupling and not persistent_memory:
            raise ValueError("golden_decoupling requires persistent_memory")
        if memory_idle_ns is None:
            memory_idle_ns = 1000 if golden_decoupling else 0
        if (isinstance(memory_idle_ns, bool) or not isinstance(memory_idle_ns, int)
                or memory_idle_ns < 0 or memory_idle_ns % 2):
            raise ValueError("memory_idle_ns must be a non-negative even integer")
        if memory_idle_ns and not persistent_memory:
            raise ValueError("memory_idle_ns requires persistent_memory")
        if golden_decoupling and not memory_idle_ns:
            raise ValueError("golden_decoupling requires a positive memory_idle_ns")
        if n_readout_qubits is None:
            n_readout_qubits = n_qubits // 2 if persistent_memory else n_qubits
        if (isinstance(n_readout_qubits, bool) or not isinstance(n_readout_qubits, int)
                or not 1 <= n_readout_qubits <= n_qubits
                or (persistent_memory and n_readout_qubits == n_qubits)):
            raise ValueError("n_readout_qubits must leave at least one memory qubit in persistent mode")
        if backend is not None and noisy:
            raise ValueError("noisy applies only to the local simulator")
        try:
            from qiskit import QuantumCircuit, transpile
            from qiskit.circuit import ParameterVector
        except ImportError as exc:
            raise ImportError("Install fdprc[quantum] for the quantum reservoir") from exc

        self.n_qubits, self.shots, self.seed = n_qubits, shots, seed
        self.n_readout_qubits = n_readout_qubits
        self.persistent_memory = persistent_memory
        self.golden_decoupling = golden_decoupling
        self.memory_idle_ns = memory_idle_ns
        self._local = backend is None
        if self._local:
            try:
                from qiskit_aer import AerSimulator
            except ImportError as exc:
                raise ImportError("Install fdprc[quantum] for the local simulator") from exc
            backend = AerSimulator(noise_model=nisq_noise_model(memory_idle_ns) if noisy else None,
                                   max_parallel_threads=1)
        elif getattr(backend, "num_qubits", 0) < n_qubits:
            raise ValueError("backend does not have enough qubits")
        self.backend = backend
        self.parameters = ParameterVector("input", n_qubits)
        circuit = QuantumCircuit(n_qubits, n_readout_qubits)
        self._append_layer(circuit, self.parameters)
        if n_readout_qubits == n_qubits:
            circuit.reset(0)
            circuit.ry(self.parameters[0] / 2, 0)
        circuit.measure(range(n_readout_qubits), range(n_readout_qubits))
        self.circuit = circuit
        self._compiled = transpile(circuit, backend, optimization_level=1,
                                   seed_transpiler=seed)
        self._sampler = None
        if not self._local:
            from qiskit_ibm_runtime import SamplerV2
            self._sampler = SamplerV2(mode=backend)
        self.healing = (HealingLayer(np.ones(2**n_readout_qubits), adaptive=True,
                                     warmup=20, flatline_window=3)
                        if healing else None)
        self.history = []
        self.counts_history = []

    def _append_layer(self, circuit, angles):
        fib = (1, 1, 2, 3, 5, 8)
        for qubit in range(self.n_qubits):
            circuit.ry(angles[qubit], qubit)
            circuit.rz(angles[qubit] / fib[qubit], qubit)
            circuit.ry(np.pi / (2 * fib[qubit]), qubit)
        for qubit in range(self.n_qubits // 2):
            circuit.cx(qubit, self.n_qubits - 1 - qubit)
        for qubit in range(self.n_qubits - 1):
            circuit.cx(qubit, qubit + 1)
        if self.n_readout_qubits < self.n_qubits:
            for qubit in range(self.n_readout_qubits):
                memory = self.n_readout_qubits + qubit % (self.n_qubits - self.n_readout_qubits)
                circuit.cx(memory, qubit)

    def _angles(self, history):
        index = len(history) - 1
        delays = (0, 1, 2, 3, 5, 8)
        return [np.pi * np.tanh(history[index - lag]) if index >= lag else 0.0
                for lag in delays[:self.n_qubits]]

    def _prepare_batch(self, values):
        """Pre-screen inputs independently of the count-based state correction."""
        healer = deepcopy(self.healing)
        history = self.history.copy()
        angles = []
        for value in values:
            index = len(history)
            if healer:
                prediction = history[-1] if history else value
                accepted = healer.prepare_input(value, index, prediction)
            else:
                accepted = value
            history.append(accepted)
            angles.append(self._angles(history))
        return angles

    def _features(self, value, counts):
        index = len(self.history)
        if self.healing:
            prediction = self.history[-1] if self.history else value
            accepted = self.healing.prepare_input(value, index, prediction)
        else:
            accepted = value
        self.history.append(accepted)
        probabilities = np.zeros(2**self.n_readout_qubits)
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
            for bit in range(self.n_readout_qubits)
        ])
        return np.concatenate((expectations, probabilities))

    def step(self, value):
        """Return one fresh-circuit feature row; persistent streams use ``process``."""
        if self.persistent_memory:
            raise ValueError("persistent memory requires one complete stream via process")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError("input must be finite")
        angles = self._prepare_batch([value])[0]
        bound = self._compiled.assign_parameters(dict(zip(self.parameters, angles)))
        if self._local:
            counts = self.backend.run(bound, shots=self.shots,
                                      seed_simulator=self.seed + len(self.history)).result().get_counts()
        else:
            counts = self._sampler.run([bound], shots=self.shots).result()[0].data.c.get_counts()
        return self._features(value, counts)

    def process(self, values):
        """Process a stream; IBM fresh circuits are submitted in one SamplerV2 job."""
        values = np.asarray(values, dtype=float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("inputs must be a finite one-dimensional sequence")
        if not len(values):
            return np.empty((0, self.n_readout_qubits + 2**self.n_readout_qubits))
        if self.persistent_memory and self.history:
            raise ValueError("persistent memory cannot continue across jobs; create a fresh reservoir")
        if self._local and not self.persistent_memory:
            return np.asarray([self.step(value) for value in values])
        angles = self._prepare_batch(values)
        if self.persistent_memory:
            counts_by_step = self._persistent_counts(angles)
        else:
            circuits = [self._compiled.assign_parameters(dict(zip(self.parameters, row)))
                        for row in angles]
            result = self._sampler.run(circuits, shots=self.shots).result()
            counts_by_step = [item.data.c.get_counts() for item in result]
        if len(counts_by_step) != len(values):
            raise ValueError("backend returned an unexpected number of circuit results")
        return np.asarray([self._features(value, counts)
                           for value, counts in zip(values, counts_by_step, strict=True)])

    def _persistent_circuit(self, angles):
        from qiskit import QuantumCircuit
        width = self.n_readout_qubits
        circuit = QuantumCircuit(self.n_qubits, len(angles) * width)
        for index, row in enumerate(angles):
            if index:
                circuit.reset(range(width))
            self._append_layer(circuit, row)
            circuit.measure(range(width), range(index * width, (index + 1) * width))
            if self.memory_idle_ns and index < len(angles) - 1:
                self._memory_idle(circuit, index)
        return circuit

    def _memory_idle(self, circuit, index):
        memory = range(self.n_readout_qubits, self.n_qubits)
        phi = (1.0 + np.sqrt(5.0)) / 2.0
        echo = self.golden_decoupling and (index * phi) % 1.0 >= 1.0 / phi
        circuit.barrier()
        circuit.delay(self.memory_idle_ns // 2, memory, unit="ns")
        if echo:
            circuit.x(memory)
        circuit.delay(self.memory_idle_ns // 2, memory, unit="ns")
        if echo:
            circuit.x(memory)
        circuit.barrier()

    def _persistent_counts(self, angles):
        from qiskit import transpile

        width = self.n_readout_qubits
        circuit = self._persistent_circuit(angles)
        scheduling = "asap" if self.memory_idle_ns and not self._local else None
        bound = transpile(circuit, self.backend, optimization_level=1,
                          seed_transpiler=self.seed, scheduling_method=scheduling)
        if self._local:
            counts = self.backend.run(bound, shots=self.shots,
                                      seed_simulator=self.seed).result().get_counts()
        else:
            counts = self._sampler.run([bound], shots=self.shots).result()[0].data.c.get_counts()
        mask = (1 << width) - 1
        marginals = [{} for _ in angles]
        for bitstring, count in counts.items():
            bits = int(bitstring.replace(" ", ""), 2)
            for index, marginal in enumerate(marginals):
                key = format((bits >> (index * width)) & mask, f"0{width}b")
                marginal[key] = marginal.get(key, 0) + count
        return marginals

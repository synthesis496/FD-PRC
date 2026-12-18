"""Finite-shot quantum circuit comparison on a simulated Mackey–Glass stream."""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdprc import FeatureScaler, RidgeReadout, mackey_glass
from experimental.quantum import QuantumFDReservoir, ibm_backend

ROOT = Path(__file__).resolve().parents[1]


def make_stream(samples=240, train_len=160, seed=42):
    """Create training-normalized chaotic signal with faults only in test inputs."""
    if samples < 80 or not 30 <= train_len <= samples - 30:
        raise ValueError("need at least 30 train and 30 held-out samples")
    raw = mackey_glass(T=samples + 1001, noise=0.0)[1000:]
    mean, std = raw[:train_len].mean(), raw[:train_len].std()
    if std <= 1e-12:
        raise ValueError("training signal has zero variance")
    clean = (raw - mean) / std
    rng = np.random.default_rng(seed)
    observed = clean[:-1] + rng.normal(0, 0.04, samples)
    ntest = samples - train_len
    spikes = train_len + np.array([ntest // 5, 4 * ntest // 5])
    observed[spikes] += [4.0, -4.0]
    dropout = train_len + ntest // 2
    observed[dropout:dropout + 5] = 0.0
    return clean, observed, spikes, slice(dropout, dropout + 5)


def benchmark(samples=240, train_len=160, shots=1024, seed=42, qpu=None):
    """Train same-step features to predict the next clean target, with frozen readouts."""
    if not 1024 <= shots <= 4096:
        raise ValueError("benchmark shots must be between 1024 and 4096")
    clean, observed, spikes, dropout = make_stream(samples, train_len, seed)
    models = [
        ("Ideal finite-shot", dict(noisy=False, healing=False)),
        ("Noisy", dict(noisy=True, healing=False)),
        ("Noisy + healing", dict(noisy=True, healing=True)),
        ("Noisy fresh 2-readout", dict(noisy=True, n_readout_qubits=2)),
        ("Noisy persistent", dict(noisy=True, persistent_memory=True, memory_idle_ns=1000)),
        ("Noisy persistent + golden echo",
         dict(noisy=True, persistent_memory=True, golden_decoupling=True, memory_idle_ns=1000)),
        ("Noisy persistent + healing",
         dict(noisy=True, healing=True, persistent_memory=True, memory_idle_ns=1000)),
    ]
    if qpu is not None:
        models.append(("IBM QPU + healing", dict(backend=qpu, healing=True)))
    predictions, timings, gates, features = {}, {}, {}, {}
    for name, options in models:
        start = perf_counter()
        reservoir = QuantumFDReservoir(shots=shots, seed=seed, **options)
        raw = reservoir.process(observed)
        scaler = FeatureScaler().fit(raw[:train_len - 1])
        scaled = scaler.transform(raw)
        readout = RidgeReadout(alpha=1.0).fit(scaled[:train_len - 1], clean[1:train_len])
        predictions[name] = readout.predict(scaled)
        timings[name] = perf_counter() - start
        features[name] = raw
        if reservoir.healing:
            gates[name] = np.asarray(reservoir.healing.input_gate_history) >= 0.5
    target = clean[1:]
    metrics = {name: float(np.sqrt(np.mean((prediction[train_len:] - target[train_len:])**2)))
               for name, prediction in predictions.items()}
    return dict(clean=clean, observed=observed, spikes=spikes, dropout=dropout,
                predictions=predictions, metrics=metrics, gates=gates, features=features,
                timings=timings, train_len=train_len, shots=shots)


def save_figure(result, path):
    split = result["train_len"]
    steps = np.arange(split, len(result["observed"]))
    colors = {"Ideal finite-shot": "#2563eb", "Noisy": "#a65a25",
              "Noisy + healing": "#047857", "IBM QPU + healing": "#8b5cf6",
              "Noisy fresh 2-readout": "#f59e0b", "Noisy persistent": "#be185d",
              "Noisy persistent + healing": "#0e7490",
              "Noisy persistent + golden echo": "#7c3aed"}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(steps, result["clean"][1:][split:], color="#111827", lw=1.5,
                 label="Clean next-step target")
    for name, prediction in result["predictions"].items():
        axes[0].plot(steps, prediction[split:], lw=1.0, color=colors[name], label=name)
    for spike in result["spikes"]:
        axes[0].axvline(spike, color="#dc2626", ls=":", lw=0.9)
    axes[0].axvspan(result["dropout"].start, result["dropout"].stop,
                    color="#f59e0b", alpha=0.2, label="Input flatline")
    axes[0].set(title="Held-out next-step prediction; injected input faults",
                ylabel="Normalized signal")
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(alpha=0.2)
    names = list(result["metrics"])
    axes[1].barh(names[::-1], [result["metrics"][name] for name in names[::-1]],
                 color=[colors[name] for name in names[::-1]])
    axes[1].set(xlabel="Held-out RMSE (training-normalized units)",
                title=f"4-qubit circuits, {result['shots']} shots")
    axes[1].grid(axis="x", alpha=0.2)
    fig.suptitle("Quantum reservoir simulation: finite shots and illustrative noise")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--train-len", type=int, default=160)
    parser.add_argument("--ibm", action="store_true",
                        help="also submit all fresh input circuits in one SamplerV2 job to an IBM QPU")
    parser.add_argument("--backend", help="IBM backend name (requires --ibm)")
    args = parser.parse_args()
    if args.backend and not args.ibm:
        parser.error("--backend requires --ibm")
    backend = ibm_backend(args.backend) if args.ibm else None
    if backend is not None:
        print(f"IBM backend: {backend.name}; submitting {args.samples} circuits in one job")
    result = benchmark(args.samples, args.train_len, args.shots, qpu=backend)
    print(f"4 qubits, {args.shots} shots, {args.train_len} train / "
          f"{args.samples - args.train_len} test input steps")
    print(f"{'Model':24} {'Held-out RMSE':>15} {'Runtime s':>12}")
    for name, score in result["metrics"].items():
        print(f"{name:24} {score:15.5f} {result['timings'][name]:12.2f}")
    gate = result["gates"]["Noisy + healing"]
    print(f"Noisy healed input gate: {gate[result['spikes']].sum()}/"
          f"{len(result['spikes'])} spike samples, "
          f"{gate[result['dropout']].sum()}/5 flatline samples detected")
    path = ROOT / "docs" / "figures" / "fig13_quantum_reservoir.svg"
    save_figure(result, path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

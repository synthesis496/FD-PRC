"""Compare opt-in folding and envelope on held-out sensor faults."""

from copy import deepcopy

import numpy as np

from fdprc.data import FeatureScaler, collect, mackey_glass, narma10
from fdprc.readout import RidgeReadout, rmse
from experimental.reservoir import ExperimentalReservoir


def benchmark(seeds=range(5), length=600, train_len=449):
    if length != 600 or train_len != 449:
        raise ValueError("the fixed fault protocol requires 600 samples and 449 training rows")
    configs = {
        "baseline": {},
        "mirror": {"mirror_folding": True},
        "envelope": {"smooth_envelope": True},
        "mirror + envelope": {"mirror_folding": True, "smooth_envelope": True},
    }
    results = {}
    for name, generator in (("Mackey-Glass", mackey_glass), ("NARMA-10", narma10)):
        for label in configs:
            results[name, label] = []
        for seed in seeds:
            clean = generator(T=length, noise=0.03, seed=seed)
            center = clean[:100].mean()
            scale = clean[:100].std()
            clean = (clean - center) / scale
            corrupted = clean.copy()
            corrupted[[470, 510, 550]] += np.array([1.0, -1.0, 1.0]) / scale
            corrupted[530:] += 0.3 / scale
            target = clean[1:]
            target_scale = np.std(target[train_len:])
            for label, options in configs.items():
                reservoir = ExperimentalReservoir(seed=seed, multi_timescale=True,
                                                  complex_modes=True, **options)
                clean_features = collect(deepcopy(reservoir), clean, standardize=False)
                bad_features = collect(deepcopy(reservoir), corrupted, standardize=False)
                scaler = FeatureScaler().fit(clean_features[:train_len])
                readout = RidgeReadout(alpha=10).fit(
                    scaler.transform(clean_features[:train_len]), target[:train_len])
                clean_prediction = readout.predict(scaler.transform(clean_features[train_len:-1]))
                bad_prediction = readout.predict(scaler.transform(bad_features[train_len:-1]))
                y = target[train_len:]
                results[name, label].append((rmse(y, clean_prediction) / target_scale,
                                             rmse(y, bad_prediction) / target_scale))
    return results


def main():
    for (task, model), values in benchmark().items():
        scores = np.asarray(values)
        print(f"{task:12} {model:18} clean {scores[:, 0].mean():.4f} "
              f"+/- {scores[:, 0].std():.4f}  corrupted {scores[:, 1].mean():.4f} "
              f"+/- {scores[:, 1].std():.4f}  "
              f"paired increase {(scores[:, 1] - scores[:, 0]).mean():+.4f}")


if __name__ == "__main__":
    main()

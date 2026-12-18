"""Generate the README's measured, supervised shock-recovery animation."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experimental.demo import simulate_demo

DEFAULT_OUTPUT = ROOT / "docs" / "figures" / "healing_demo.gif"


def generate_hero_gif(output=DEFAULT_OUTPUT, stride=4):
    if stride < 1:
        raise ValueError("stride must be positive")
    results = [
        simulate_demo("mackey_glass", shock_amplitude=15.0, healing=healing)
        for healing in (False, True)
    ]
    shock = results[0]["shock_at"]
    start, end = shock - 70, shock + 150
    frames = list(range(start + 1, end + 1, stride))
    if frames[-1] != end:
        frames.append(end)
    frames += [end] * 10
    t = np.arange(start, end)

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 5.2), sharex=True,
        gridspec_kw={"height_ratios": [2, 1]}, facecolor="#0b1220",
    )
    fig.suptitle("SHOCK RECOVERY  /  FD-PRC", color="white",
                 fontsize=17, fontweight="bold", y=0.98)
    fig.text(0.5, 0.02, "Same input & online readout  •  Target revealed after each prediction",
             ha="center", color="#a6b6ce", fontsize=9)
    lines = []
    for col, (title, color, result) in enumerate(zip(
        ("NO HEALING + ONLINE HEBBIAN", "HEALING + ONLINE HEBBIAN"),
        ("#ff6b73", "#42e3b4"), results,
    )):
        upper, lower = axes[:, col]
        for ax in (upper, lower):
            ax.set_facecolor("#111d30")
            ax.tick_params(colors="#b9c9dc", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#34455c")
            ax.grid(color="#34455c", alpha=0.45, linewidth=0.6)
            ax.set_xlim(start, end)
        upper.set_title(title, color=color, fontsize=11, fontweight="bold", pad=10)
        upper.set_ylim(0.15, 1.65)
        lower.set_ylim(0, 0.55)
        lower.set_xlabel("Target time step", color="#b9c9dc")
        if col == 0:
            upper.set_ylabel("Signal", color="#b9c9dc")
            lower.set_ylabel("Absolute error", color="#b9c9dc")
        true_line, = upper.plot([], [], color="#e5edf8", lw=1.6, label="Target")
        pred_line, = upper.plot([], [], color=color, lw=1.7, label="Prediction")
        error_line, = lower.plot([], [], color=color, lw=1.4)
        upper.legend(loc="upper right", fontsize=8, facecolor="#111d30",
                     edgecolor="#34455c", labelcolor="white")
        markers = [ax.axvline(shock + 1, color="#ffc86a", ls="--", lw=1.2,
                              alpha=0.9, visible=False) for ax in (upper, lower)]
        label = upper.text(shock + 3, 0.20, "SHOCK", color="#ffc86a",
                           fontsize=8, visible=False)
        lines.append((true_line, pred_line, error_line, markers, label, result))

    fig.subplots_adjust(left=0.07, right=0.98, top=0.85, bottom=0.14,
                        wspace=0.18, hspace=0.10)

    def update(frame):
        length = frame - start
        artists = []
        for true_line, pred_line, error_line, markers, label, result in lines:
            true_line.set_data(t[:length], result["target"][start:frame])
            pred_line.set_data(t[:length], result["prediction"][start:frame])
            error_line.set_data(t[:length], result["error"][start:frame])
            for marker in markers:
                marker.set_visible(frame > shock + 1)
            label.set_visible(frame > shock + 1)
            artists.extend((true_line, pred_line, error_line, *markers, label))
        return artists

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, update, frames=frames, blit=True)
    try:
        animation.save(output, writer=PillowWriter(fps=12))
    finally:
        plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    print(f"Saved {generate_hero_gif(args.output, args.stride)}")


if __name__ == "__main__":
    main()

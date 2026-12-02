"""Plot typical and tail stage times using the saved live timing analysis."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    directory = Path(__file__).resolve().parent
    with (directory / "stage_timing.json").open() as source:
        timing = json.load(source)["pi_admission_4hz"]
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    groups = [
        ("acquisition", "Capture + prepare", 3),
        ("processing_claim_to_release", "Inference + writers", 2),
        ("due_to_estimate", "Scheduled tick to estimate", 1),
    ]
    for mode, color, y_offset in [("off", "#116a70", 0.13), ("on", "#ad542a", -0.13)]:
        for index, (field, _, center) in enumerate(groups):
            stats = timing[mode]["stages"][field]["median_trial_percentiles_ms"]
            p50, p95 = stats["p50"], stats["p95"]
            y = center + y_offset
            ax.hlines(y, p50, p95, color=color, linewidth=4)
            ax.scatter(p50, y, s=29, color="white", edgecolors=color, zorder=3)
            ax.scatter(p95, y, s=29, color=color, zorder=3,
                       label=f"Recording {mode}" if index == 0 else None)
            ax.annotate(f"{p95:.0f}", (p95, y), xytext=(7, 0),
                        textcoords="offset points", va="center", color=color)
    for value, label in [(200, "20% reserve"), (250, "4 Hz period")]:
        ax.axvline(value, color="#6c7279", linestyle=":", linewidth=1, zorder=0)
        ax.annotate(label, (value, 3.40), xytext=(-3 if value == 200 else 3, 0),
                    textcoords="offset points", ha="right" if value == 200 else "left",
                    fontsize=9, color="#47505b")
    ax.set(xlim=(0, 760), ylim=(0.58, 3.65), xlabel="Elapsed time (ms)",
           yticks=[row[2] for row in groups], yticklabels=[row[1] for row in groups])
    ax.set_title("Warm live timings on the Pi 5", loc="left", fontweight="bold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.49), ncol=2, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(directory / "stage_budgets.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

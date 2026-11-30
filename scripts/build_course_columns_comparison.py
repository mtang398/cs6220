"""Presentation figures for column count and cost, from retained measurements."""
from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/course-project"
INK = "#19344B"
MUTED = "#647581"
TEAL = "#007F78"
ORANGE = "#BA6228"
PALE = "#CBD8E1"
METHODS = {"schur": ("Schur-CG", TEAL, "o"),
           "nystrom": ("Nyström-PCG", ORANGE, "s")}
COUNTS = [128, 512, 2048]


def save(fig, name):
    # Atomic replacement prevents readers from opening partially written PDFs.
    for extension in ["pdf", "png"]:
        target = OUT / f"comparison-{name}.{extension}"
        temporary = target.with_name(target.stem + ".tmp." + extension)
        fig.savefig(temporary, dpi=200, format=extension)
        os.replace(temporary, target)
    plt.close(fig)


def main():
    source = json.loads((OUT / "scaling/summary.json").read_text())
    groups = {(r["case"], r["regime"], r["n"], r["method"], r["rank"]): r
              for r in source["groups"]}
    rows = []
    style = {
        "font.family": "DejaVu Sans", "font.size": 15,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#CFD8DF", "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.75), sharey=True)
        fig.subplots_adjust(left=.09, right=.975, bottom=.22, top=.78, wspace=.19)
        for ax, case, title in zip(axes, ["broad", "narrow"],
                                  [r"$h=h_0$", r"$h=0.35h_0$"]):
            for method, (name, color, marker) in METHODS.items():
                selected = [groups[case, "primary", 16384, method, m] for m in COUNTS]
                for r in selected:
                    assert r["complete"] and r["converged"] == r["repeats"]
                    rows.append({k: r[k] for k in ["case", "n", "method", "rank",
                                                   "total_seconds", "total_seconds_min",
                                                   "total_seconds_max", "repeats"]})
                mean = np.array([r["total_seconds"] for r in selected])
                low = np.array([r["total_seconds_min"] for r in selected])
                high = np.array([r["total_seconds_max"] for r in selected])
                ax.errorbar(range(3), mean, yerr=[mean-low, high-mean],
                            color=color, marker=marker, markersize=8,
                            linewidth=2.8, capsize=3, elinewidth=1.3, label=name,
                            zorder=4)
            reference = groups[case, "primary", 16384, "direct", 0]["total_seconds"]
            ax.axhline(reference, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.5)
            ax.text(2.04, reference*1.12, f"Cholesky  {reference:.1f} s",
                    ha="right", va="bottom", fontsize=12, color=MUTED)
            ax.set_yscale("log")
            ax.set(xlim=(-.12, 2.12), ylim=(2.7, 220), xticks=range(3),
                   xticklabels=["128", "512", "2,048"],
                   yticks=[3, 10, 30, 100], yticklabels=["3", "10", "30", "100"])
            ax.set_title(title, loc="left", fontsize=19, pad=13)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(length=0, pad=9, labelsize=14)
            ax.grid(axis="y", color="#E5EAEE", linewidth=.8)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Total runtime (s)", fontsize=16, labelpad=12)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.55, 1.025), ncol=2, frameon=False,
                   fontsize=16, columnspacing=3)
        fig.text(.535, .055, "Selected columns m", ha="center", fontsize=16)
        save(fig, "columns")

        fig, ax = plt.subplots(figsize=(12.8, 3.75))
        fig.subplots_adjust(left=.26, right=.96, bottom=.20, top=.84)
        cost_rows = []
        positions = [3.45, 2.55, 1.25, .35]
        specifications = [("schur", 512), ("schur", 2048),
                          ("nystrom", 512), ("nystrom", 2048)]
        for y, (method, count) in zip(positions, specifications):
            r = groups["narrow", "primary", 16384, method, count]
            setup, solve, total = (r[k] for k in ["setup_seconds", "solve_seconds", "total_seconds"])
            assert abs(setup + solve - total) < 1e-9
            cost_rows.append({k:r[k] for k in ["case", "n", "method", "rank",
                                               "setup_seconds", "solve_seconds", "total_seconds"]})
            ax.barh(y, setup, height=.52, color=INK, edgecolor="none", zorder=3)
            ax.barh(y, solve, left=setup, height=.52, color=PALE, edgecolor="none", zorder=3)
            ax.text(setup/2, y, f"{setup:.2f}", ha="center", va="center",
                    color="white", fontsize=13)
            if solve >= 2:
                ax.text(setup+solve/2, y, f"{solve:.2f}", ha="center", va="center",
                        color=INK, fontsize=13)
            else:
                ax.annotate(f"{solve:.2f}", xy=(setup+solve/2, y+.27),
                            xytext=(setup+solve/2, y+.61), ha="center", va="center",
                            fontsize=12, color=MUTED,
                            arrowprops={"arrowstyle":"-", "color":MUTED, "lw":.8})
            ax.text(total+.45, y, f"{total:.2f} s", ha="left", va="center",
                    fontsize=15, fontweight="bold", color=METHODS[method][1])
        for y, method in [(3, "schur"), (.8, "nystrom")]:
            ax.text(-.345, y, METHODS[method][0], transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=15, fontweight="bold",
                    color=METHODS[method][1])
        ax.set(xlim=(0, 31), ylim=(-.25, 4.12), xticks=[0, 10, 20, 30],
               yticks=positions, yticklabels=["m = 512", "m = 2,048"]*2,
               xlabel="Total runtime (s)")
        ax.tick_params(length=0, pad=10, labelsize=14)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#E5EAEE", linewidth=.8)
        ax.set_axisbelow(True)
        ax.axhline(1.9, color="#E5EAEE", linewidth=.8)
        fig.legend(handles=[Patch(facecolor=INK, label="Setup"), Patch(facecolor=PALE, label="Solve")],
                   loc="upper center", bbox_to_anchor=(.61, 1.02), ncol=2,
                   frameon=False, fontsize=16, columnspacing=3)
        save(fig, "cost")
    for name, records, extra in [
        ("columns", rows, {"uncertainty":"Arithmetic means and min/max ranges of two completed runtimes.",
                            "axes":"Logarithmic runtime axis; equally spaced fourfold increases in m.",
                            "reference":"Mean completed Cholesky runtime, separately for each bandwidth."}),
        ("cost", cost_rows, {"uncertainty":"Arithmetic mean setup and solve components; no interval displayed.",
                              "axes":"Common linear time axis starting at zero; bar segments sum to total runtime."})]:
        manifest = {"source":"scaling/summary.json", "regime":"primary", "n":16384,
                    "new_solver_runs":0, "iterations_displayed":False, "records":records, **extra}
        (OUT/f"comparison-{name}.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Rendered runtime-only column sweep and setup/solve decomposition from retained data.")


if __name__ == "__main__":
    main()

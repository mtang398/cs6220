"""Slide-only cost decomposition for the denser column sweep; report assets stay unchanged."""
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
        target = OUT / f"slide-{name}.{extension}"
        temporary = target.with_name(target.stem + ".tmp." + extension)
        fig.savefig(temporary, dpi=200, format=extension)
        os.replace(temporary, target)
    plt.close(fig)


def main():
    source = OUT / "column-supplement/full-grid-summary.json"
    groups = {(r["case"], r["regime"], r["n"], r["method"], r["rank"]): r
              for r in json.loads(source.read_text())["groups"]}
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
    (OUT / "slide-cost.json").write_text(json.dumps({
        "source":str(source.relative_to(ROOT)), "records":cost_rows,
        "uncertainty":"Mean setup and solve components from the same session as slide 8."
    },indent=2)+"\n")

if __name__ == "__main__":
    main()

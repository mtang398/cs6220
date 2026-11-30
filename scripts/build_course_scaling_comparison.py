"""Compare retained completed runtimes against Cholesky; no solver calls."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/course-project"
SIZES = [1024, 2048, 4096, 8192, 16384]
INK = "#19344B"
MUTED = "#5F6F7D"
STYLES = {
    "schur": ("Schur-CG", "#007F78", "o", "-"),
    "nystrom": ("Nyström-PCG", "#BA6228", "s", "-"),
    "cg": ("CG", "#756A98", "^", ":"),
}


def main():
    source = OUT / "scaling/summary.json"
    summary = json.loads(source.read_text())
    groups = {(r["case"], r["regime"], r["n"], r["method"], r["rank"]): r
              for r in summary["groups"]}
    records = []
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 15,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#CCD5DC", "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 3.8), sharey=True)
        fig.subplots_adjust(left=.10, right=.972, bottom=.30, top=.78, wspace=.13)
        for ax, case, title in zip(axes, ["broad", "narrow"],
                                    [r"$h=h_0$", r"$h=0.35h_0$"]):
            direct = [groups[case, "primary", n, "direct", 0] for n in SIZES]
            baseline = np.array([r["total_seconds"] for r in direct])
            ax.axhspan(.0625, 1, color="#F3F5F7", zorder=0)
            ax.axhline(1, color=INK, linewidth=1.5, zorder=1)
            for method, (name, color, marker, line) in STYLES.items():
                rank = 0 if method == "cg" else 512
                values = [groups[case, "primary", n, method, rank] for n in SIZES]
                assert all(v["complete"] and v["converged"] == v["repeats"] for v in values + direct)
                times = np.array([v["total_seconds"] for v in values])
                speedup = baseline / times
                ax.plot(range(5), speedup, color=color, marker=marker,
                        linestyle=line, linewidth=2.6, markersize=7, label=name, zorder=3)
                ax.annotate(f"{speedup[-1]:.1f}×", (4, speedup[-1]),
                            xytext=(8, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=13, color=color,
                            fontweight="bold", clip_on=False)
                for n, reference, time, ratio in zip(SIZES, baseline, times, speedup):
                    records.append({"case": case, "n": n, "method": method,
                                    "rank": rank, "cholesky_seconds": float(reference),
                                    "method_seconds": float(time), "speedup": float(ratio)})
            ax.set_yscale("log", base=2)
            ax.set(xlim=(-.16, 4.72), ylim=(.0625, 16), title=title,
                   xticks=range(5), xticklabels=[f"{n:,}" for n in SIZES],
                   yticks=[.125, .5, 1, 2, 8],
                   yticklabels=["0.125×", "0.5×", "1×", "2×", "8×"])
            ax.set_title(title, fontsize=18, pad=7)
            ax.tick_params(axis="both", length=0, pad=8, labelsize=12)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", color="#DFE4E8", linewidth=.7, zorder=0)
            ax.text(.98, .04, "Slower than Cholesky", transform=ax.transAxes,
                    fontsize=12, color=MUTED, va="bottom", ha="right")
            ax.text(0, -.37, "Cholesky time (s)", transform=ax.transAxes,
                    fontsize=12, color=MUTED)
            for x, value in enumerate(baseline):
                ax.text(x, -.53, f"{value:.3f}" if value < 1 else f"{value:.2f}",
                        transform=ax.get_xaxis_transform(), ha="center",
                        fontsize=12, color=INK)
        axes[0].set_ylabel("Speedup over Cholesky", fontsize=15, labelpad=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
                   fontsize=15, bbox_to_anchor=(.52, 1.025), columnspacing=2.5)
        fig.text(.54, .19, "Number of samples n", ha="center", fontsize=13, color=INK)
        for extension in ["pdf", "png"]:
            fig.savefig(OUT / f"comparison-sizes.{extension}", dpi=200)
        plt.close(fig)
    manifest = {
        "source": "scaling/summary.json", "regime": "primary",
        "selected_columns": 512, "sizes": SIZES,
        "definition": "Speedup = arithmetic mean completed Cholesky total runtime / arithmetic mean completed method total runtime, each from two repeats.",
        "uncertainty": "No ratio uncertainty displayed; underlying repeat ranges remain in the original absolute-time figure.",
        "axes": "Logarithmic base-2 speedup; equally spaced doublings of sample count; 1x denotes equal completed runtime.",
        "new_solver_runs": 0, "records": records,
    }
    (OUT / "comparison-sizes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Rendered comparison-sizes.pdf/png from 30 retained comparisons.")


if __name__ == "__main__":
    main()

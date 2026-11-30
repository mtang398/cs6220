"""Vector figures for component-core CUR, using saved results only.

Run after timed experiments finish. This script starts no numerical experiment.
The core matrix is explicitly schematic; the progress plot uses six observed
certificate checks and one independently evaluated final approximation error.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/iterativecur/analysis/component-three-benchmarks.json"
FORMAL_SUMMARY = ROOT / "results/iterativecur/formal-comparison/component-formal-summary.json"
OUT = ROOT / "results/iterativecur/component-figures"
NAVY = "#19344B"
TEAL = "#007F78"
BLUE = "#356DA5"
ORANGE = "#B86728"
GRAY = "#62727C"
GRID = "#E5EBEF"
COLORS = (TEAL, BLUE, ORANGE)
FILLS = ("#E0F0ED", "#E4EDF6", "#F7E9DC")

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#A8B7C1",
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig: plt.Figure, name: str) -> None:
    # Preserve physical dimensions; all artwork is vector in the PDF.
    fig.savefig(OUT / f"{name}.pdf", facecolor="white")
    fig.savefig(OUT / f"{name}.png", facecolor="white", dpi=220)
    plt.close(fig)


def matrix_panel(ax, matrix, membership, x, y, cell, grouped=False):
    """Draw values as vector text; color identifies components, not magnitude."""
    n = matrix.shape[0]
    for i in range(n):
        for j in range(n):
            same = membership[i] == membership[j]
            ax.add_patch(Rectangle(
                (x + j * cell, y + (n - 1 - i) * cell), cell, cell,
                facecolor=FILLS[membership[i]] if same else "white",
                edgecolor=GRID, linewidth=0.55,
            ))
            ax.text(
                x + (j + 0.5) * cell, y + (n - i - 0.5) * cell,
                str(int(matrix[i, j])), ha="center", va="center",
                fontsize=16, color=NAVY if same else "#97A5AD",
            )
    ax.add_patch(Rectangle(
        (x, y), n * cell, n * cell,
        facecolor="none", edgecolor="#A8B7C1", linewidth=1.0,
    ))
    if grouped:
        for k in range(3):
            bottom = y + (n - 2 * k - 2) * cell
            ax.add_patch(Rectangle(
                (x + 2 * k * cell, bottom), 2 * cell, 2 * cell,
                facecolor="none", edgecolor=COLORS[k], linewidth=1.6,
            ))
            ax.text(
                x + n * cell + 0.30, bottom + cell,
                rf"$W_{k + 1}$", color=COLORS[k], fontsize=15,
                ha="left", va="center",
            )


def draw_core() -> dict:
    # Three nonsingular 2-by-2 blocks; all off-block entries are exactly zero.
    blocks = (
        np.array([[8, 2], [1, 7]]),
        np.array([[6, -1], [2, 5]]),
        np.array([[4, 1], [-1, 3]]),
    )
    diagonal = np.zeros((6, 6), dtype=int)
    for k, block in enumerate(blocks):
        assert np.linalg.det(block) != 0
        diagonal[2*k:2*k+2, 2*k:2*k+2] = block
    interleaving = np.array([0, 2, 4, 1, 3, 5])
    permutation = np.argsort(interleaving)
    before = diagonal[np.ix_(interleaving, interleaving)]
    assert np.array_equal(before[np.ix_(permutation, permutation)], diagonal)

    fig = plt.figure(figsize=(7.0, 3.0))
    ax = fig.add_axes([0.025, 0.06, 0.95, 0.90])
    ax.set(xlim=(-0.05, 12.9), ylim=(-0.62, 5.15), aspect="equal")
    ax.axis("off")
    cell = 0.68
    left, right, bottom = 0.20, 7.05, 0.16
    matrix_panel(ax, before, np.array([0, 1, 2, 0, 1, 2]), left, bottom, cell)
    matrix_panel(ax, diagonal, np.array([0, 0, 1, 1, 2, 2]), right, bottom, cell, True)
    ax.text(left + 3 * cell, 4.76, r"Intersection $W$",
            ha="center", va="center", fontsize=16)
    ax.text(right + 3 * cell, 4.76, r"Independent blocks",
            ha="center", va="center", fontsize=16)
    ax.annotate("", xy=(6.64, 2.15), xytext=(4.63, 2.15),
                arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.6})
    ax.text(5.64, 3.05, "Reorder\nrows and\ncolumns", fontsize=13,
            ha="center", va="center", linespacing=1.3)
    ax.text(6.32, -0.36, "Schematic example · off-block entries are zero",
            fontsize=12, color=GRAY, ha="center", va="center")
    save(fig, "component-core")
    return {
        "type": "schematic numerical example, not benchmark data",
        "before": before.tolist(),
        "after": diagonal.tolist(),
        "simultaneous_permutation_zero_based": permutation.tolist(),
        "component_sizes": [2, 2, 2],
        "color_encoding": "component membership, not entry magnitude",
    }


def read_c67():
    summary_path = FORMAL_SUMMARY if FORMAL_SUMMARY.exists() else SUMMARY
    summary = json.loads(summary_path.read_text())
    formal = summary_path == FORMAL_SUMMARY
    if formal:
        record = summary["matrices"]["c-67"]["methods"]["Component CUR"]
        csv_path = ROOT / record["csv"]["path"]
        expected_hash = record["csv"]["sha256"]
        expected_calls = record["calls"]
        expected_error = record["runs"][0]["overall_accuracy"]
    else:
        record = summary["methods"]["c-67"]
        csv_path = ROOT / record["candidate_source"]
        expected_hash = record["candidate_csv_sha256"]
        expected_calls = 1
        expected_error = record["candidate"]["overall_accuracy"]
    if sha256(csv_path) != expected_hash:
        raise ValueError("The c-67 result CSV differs from the summary source.")
    run = csv_path.parent.parent
    choices = [
        run / "raw/candidate-certificate-01.mat",
        run / "raw/candidate-certificate.mat",
        run / "build/author/src/candidate-certificate-01.mat",
        run / "build/author/src/candidate-certificate.mat",
    ]
    cert_path = next((path for path in choices if path.exists()), None)
    if cert_path is None:
        raise FileNotFoundError(f"No saved c-67 certificate in {run}")
    if formal:
        audit = record["certificate_audits"][0]
        cert_path = ROOT / audit["certificate"]["path"]
        if audit["sample"] != 1 or sha256(cert_path) != audit["certificate"]["sha256"]:
            raise ValueError("The first formal certificate differs from the audited source.")
    info = loadmat(cert_path, simplify_cells=True)["info"]
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda row: int(row["sample"]))
    if len(rows) != expected_calls or int(rows[0]["sample"]) != 1:
        raise ValueError("The CSV call count or first sample differs from the summary.")
    actual = float(rows[0]["overall_accuracy"])
    if not np.isclose(actual, expected_error, rtol=1e-13, atol=0):
        raise ValueError("CSV and summary error disagree.")
    history = list(np.atleast_1d(info["history"]))
    counts = np.array([int(h["count"]) for h in history])
    bounds = np.array([float(h["relative_bound"]) for h in history])
    target = float(info["relative_tolerance"])
    if not np.array_equal(counts, np.arange(250, 1501, 250)):
        raise ValueError("Expected the six recorded c-67 block checks.")
    if not np.all(np.isfinite(bounds) & (bounds > 0)) or actual <= 0 or target <= 0:
        raise ValueError("The logarithmic plot requires positive finite observations.")
    if not info["reached_target"] or target != 0.01:
        raise ValueError("Unexpected c-67 stopping status or tolerance.")
    if int(rows[0]["n_cols"]) != counts[-1] or int(rows[0]["n_rows"]) != counts[-1]:
        raise ValueError("CSV size and certificate history disagree.")
    return counts, bounds, actual, target, cert_path, csv_path, summary_path


def draw_progress(counts, bounds, actual, target) -> dict:
    fig = plt.figure(figsize=(7.0, 2.8))
    ax = fig.add_axes([0.16, 0.25, 0.80, 0.52])
    line, = ax.semilogy(counts, bounds, "-o", color=TEAL,
                        linewidth=2.1, markersize=6, label="Error bound")
    threshold = ax.axhline(target, color=ORANGE, linewidth=1.5,
                          linestyle=(0, (5, 4)), label="Target 0.01")
    endpoint = ax.scatter([counts[-1]], [actual], color=NAVY, marker="D",
                          s=42, zorder=5, label="Final error")
    ax.annotate(
        f"{actual:.6f}", xy=(counts[-1], actual),
        xytext=(counts[-1] - 370, actual * 0.57), color=NAVY, fontsize=12,
        ha="center", va="center",
        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.8},
    )
    ax.set(
        xlim=(counts[0] - 65, counts[-1] + 75),
        ylim=(min(1e-4, actual / 3), max(1.0, float(bounds.max()) * 1.25)),
        xticks=counts,
        yticks=[1, 0.1, 0.01, 0.001, 0.0001],
        xlabel="Selected rows and columns",
        ylabel="Relative error",
    )
    ax.set_yticklabels(["1", "0.1", "0.01", "0.001", "0.0001"])
    ax.set_xlabel("Selected rows and columns", fontsize=16)
    ax.set_ylabel("Relative error", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.minorticks_off()
    ax.tick_params(axis="both", length=3.5, pad=5)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    fig.legend(
        handles=[line, threshold, endpoint], loc="upper center",
        bbox_to_anchor=(0.53, 0.98), ncol=3, frameon=False, fontsize=15,
        handlelength=1.55, handletextpad=0.5, columnspacing=1.25,
    )
    save(fig, "component-progress")
    with (OUT / "component-progress.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["selected_count", "computed_relative_bound", "actual_relative_error"])
        for count, bound in zip(counts, bounds):
            writer.writerow([int(count), float(bound), actual if count == counts[-1] else ""])
    return {
        "observations": "Six saved completed-block certificate checks and one final actual error.",
        "connecting_lines": "Connect adjacent recorded checks; no inferred intermediate measurements.",
        "actual_error": actual,
        "target": target,
        "scale": "logarithmic y axis; no discarded zero or negative observations",
        "uncertainty": "Single deterministic trajectory; no uncertainty bars or timing data.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--construction-times-only", action="store_true")
    args = parser.parse_args()
    if args.construction_times_only:
        OUT.mkdir(parents=True, exist_ok=True)
        with plt.rc_context(STYLE):
            draw_construction_times()
        return
    counts, bounds, actual, target, cert, result, summary = read_c67()
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        core = draw_core()
        progress = draw_progress(counts, bounds, actual, target)
        if FORMAL_SUMMARY.exists():
            draw_construction_times()
    provenance = {
        "sources": {str(p.relative_to(ROOT)): sha256(p) for p in (summary, cert, result)},
        "experiment": "formal repetition 1" if summary == FORMAL_SUMMARY else "pilot call",
        "script_sha256": sha256(Path(__file__)),
        "component-core": core,
        "component-progress": progress,
        "exports": "Vector PDF with embedded text; 220-dpi PNG preview; white background.",
        "review_status": "Generated figures require visual inspection in the final slides/report.",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def draw_construction_times() -> None:
    """Formal complete-construction medians and full observed call ranges."""
    summary = json.loads(FORMAL_SUMMARY.read_text())
    matrix_names = (("c-67", "c-67"), ("g7jac200", "G7Jac200"),
                    ("bayer01", "Bayer01"))
    method_names = ("SVDSketch", "s-LUPP", "IterativeCUR", "Component CUR")
    display_names = ("SVDSketch", "s-LUPP", "IterativeCUR", "CC-CUR")
    records = []
    sources = {str(FORMAL_SUMMARY.relative_to(ROOT)): sha256(FORMAL_SUMMARY)}
    for matrix, _ in matrix_names:
        for method in method_names:
            record = summary["matrices"][matrix]["methods"][method]
            path = ROOT / record["csv"]["path"]
            digest = sha256(path)
            if digest != record["csv"]["sha256"]:
                raise ValueError(f"Formal source hash mismatch: {path}")
            sources[str(path.relative_to(ROOT))] = digest
            with path.open(newline="") as stream:
                times = np.array([float(row["time"]) for row in csv.DictReader(stream)])
            if len(times) != record["calls"] or not np.all(np.isfinite(times) & (times > 0)):
                raise ValueError(f"Invalid call count or nonpositive time: {path}")
            stats = record["statistics"]["time"]
            actual = (float(times.min()), float(np.median(times)), float(times.max()))
            if not np.allclose(actual, [stats[k] for k in ("min", "median", "max")],
                               rtol=1e-13, atol=0):
                raise ValueError(f"Formal summary disagrees with CSV: {path}")
            records.append(dict(matrix=matrix, method=method, calls=len(times),
                                minimum=actual[0], median=actual[1], maximum=actual[2]))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.225, right=.975, bottom=.21, top=.77, wspace=.24)
    smallest = min(r["minimum"] for r in records)
    largest = max(r["maximum"] for r in records)
    for panel, (ax, (matrix, title)) in enumerate(zip(axes, matrix_names)):
        ax.set_xscale("log")
        ax.set_xlim(smallest / 1.5, largest * 1.65)
        ax.set_ylim(3.55, -.75)
        ax.set_yticks(range(4), display_names)
        ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        ax.minorticks_off()
        ax.tick_params(axis="x", labelsize=20, length=4, pad=7)
        ax.tick_params(axis="y", labelsize=24, length=0, pad=14)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        ax.text(.5, 1.25, title, transform=ax.transAxes,
                ha="center", va="center", fontsize=24)
        sizes = [summary["matrices"][matrix]["methods"][method]
                 ["statistics"]["n_cols"] for method in method_names]
        rank = int(sizes[0]["median"])
        if any(stats[key] != rank for stats in sizes for key in ("min", "median", "max")):
            raise ValueError(f"Output ranks differ within {matrix}")
        ax.text(.5, 1.10, f"Rank {rank}", transform=ax.transAxes,
                ha="center", va="center", fontsize=20, color=GRAY)
        for index, record in enumerate(records[panel*4:panel*4+4]):
            low, middle, high = (record[k] for k in ("minimum", "median", "maximum"))
            color = TEAL if record["method"] == "Component CUR" else GRAY
            marker = "D" if record["method"] == "Component CUR" else "o"
            ax.errorbar(middle, index, xerr=[[middle-low], [high-middle]],
                        fmt=marker, color=color, markersize=10, elinewidth=2.8,
                        capsize=6, capthick=1.8, zorder=3)
            ax.annotate(f"{middle:.2f}", (middle, index), xytext=(0, 12),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=22, color=color)
    fig.text(.60, .045, "Construction time (seconds, log scale)",
             ha="center", fontsize=22)
    save(fig, "component-construction-times")
    with (OUT / "component-construction-times.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (OUT / "component-construction-times-provenance.json").write_text(json.dumps({
        "sources": sources, "script_sha256": sha256(Path(__file__)),
        "metric": "Complete construction seconds; final error evaluation excluded",
        "interval": "Observed minimum–maximum, not confidence intervals",
        "calls": {matrix: {r["method"]: r["calls"] for r in records if r["matrix"] == matrix}
                  for matrix, _ in matrix_names},
        "scale": "Shared base-10 logarithmic axes; every call included in summaries",
        "display_name": {"Component CUR": "CC-CUR"},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

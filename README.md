# Connected-Component CUR (CC-CUR)

CS6220 course project on efficient low-rank approximation of sparse matrices. CC-CUR constructs an approximation from original nonzero entries and local factors, avoiding the global Gaussian projection used by the reference IterativeCUR implementation. A componentwise residual bound controls stopping.

- [Presentation](docs/iterativecur-slides.pdf) · [LaTeX source](docs/iterativecur-slides.tex)
- [Slides with spoken script](docs/iterativecur-slides-with-script.pdf) · [Editable script](docs/iterativecur-presentation-script.txt)
- [Report](docs/iterativecur-report.pdf) · [LaTeX source](docs/iterativecur-report.tex)
- [MATLAB method](research/iterativecur/component_core_cur.m)
- [Formal results and provenance](results/iterativecur/formal-comparison/component-formal-summary.json)
- [Course requirements and method coverage](docs/course-content-audit.md)

## Results

Construction times are medians of five calls of our method. IterativeCUR uses ten calls on c-67 and five on G7Jac200 and Bayer01. All comparisons use the original paper's matrices and experiment settings.

| Matrix | Selected rows/columns | Our time (s) | IterativeCUR time (s) | Our relative Frobenius error | IterativeCUR median error |
|---|---:|---:|---:|---:|---:|
| c-67 | 1500 | 2.630 | 10.460 | 0.000465480 | 0.000466670 |
| G7Jac200 | 500 | 1.129 | 3.949 | 0.173260 | 0.172876 |
| Bayer01 | 500 | 1.020 | 4.314 | 0.000753888 | 0.000760410 |

The report includes SVDSketch and s-LUPP, full timing ranges, and the theoretical derivation. c-67 reaches its adaptive tolerance of 0.01. G7Jac200 and Bayer01 are fixed-count comparisons; their configured tolerances are not attained. Repeated calls measure timing variation; the proposed algorithm is deterministic.

## Rebuild the documents

Use the Python dependencies in `requirements-course-project.txt` and a Tectonic installation. From this directory:

```bash
python scripts/analyze_component_formal.py
CS6220_PYTHON=python CS6220_TECTONIC=tectonic bash scripts/build-iterativecur.sh
```

The analyzer checks the archived experimental evidence. The build generates the matrix schematic and measured error-bound plot, then updates both PDFs. These commands do not run MATLAB experiments.

## Run experiments

[Execution instructions](docs/iterativecur-handoff.md) describe the task names, MATLAB settings, and outputs. Running the task runner without arguments lists available configurations; no experiment starts automatically. Use a new output directory for each run.

The reference is Pritchard et al., [*IterativeCUR: Large Rank-Adaptive Approximation From a Small Recycled Sketch*](literature/iterativecur-2509.21963v2.pdf). The [author code](literature/IterativeCUR_code/README.md), source provenance, and three matrix datasets are retained in `literature/IterativeCUR_code/`. The report cites related sparse CUR methods and distinguishes their constructions.

Earlier kernel-solver work remains documented in [README-kernel-solves.md](README-kernel-solves.md). Historical candidate results are separate from the formal comparison above.

OpenAI Codex assisted with implementation, source inspection, mathematical derivations, analysis, and writing.

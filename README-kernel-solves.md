# Exploiting Low-Rank Structure in Kernel Linear Solves

CS 6220 course project: using low-rank structure to accelerate accurate kernel linear solves, with Nyström preconditioning and partial elimination in ordinary FP64.

- [Final report (PDF)](docs/course-project-report.pdf) · [LaTeX source](docs/course-project-report.tex)
- [Presentation (PDF)](docs/course-project-slides.pdf) · [Speaker notes](docs/course-project-speaker-notes.txt)
- [Numerical implementation](src/nystrom_project/course_project.py)
- [Initial experiment protocol](configs/course-project.json) · [Larger-size protocol](configs/course-project-scaling.json)
- [Scaling results](results/course-project/scaling/summary.json) · [Scaling measurements](results/course-project/scaling/runs.jsonl)
- [Results summary](results/course-project/summary.json) · [All measurements (CSV)](results/course-project/runs.csv)
- [Tests and verification](docs/course-project-verification.txt)

## Question and methods

When does low-rank structure make an accurate kernel solve faster? The project compares direct Cholesky, CG, Schur-CG and Nyström-PCG across five sizes, then examines how the number of selected columns changes setup and solve time.

For `(K + lambda I) alpha = y`, use identical selected points either to eliminate a principal block and run CG on its Schur complement, or to build an additive selected-column Nyström preconditioner and run PCG. The initial study compares uniform, farthest-point and randomly pivoted Cholesky selection; the size sweep keeps farthest-point selection fixed. Include all kernel construction, selection, factorization, solve and verification costs.

The main study uses dense cached kernels and standard NumPy/SciPy routines. It has no mixed precision, residual-driven updates, special factor packing or custom C kernels. This is a study of established algorithms, not a new-method claim. Equal selected counts do not mean equal memory.

## Findings

The larger-size study adds **168 solves**, all reaching original relative residual at most `1e-8`, across nested sizes 1024–16384 and two kernel bandwidths. It fixes normalized regularization across sizes, includes all setup costs, and compares fixed selected counts with a growing count. At n=16384, the kernel alone occupies 2 GiB.

| Kernel at n=16384 | Direct (s) | Schur-CG (s; selected count) | Nyström-PCG (s; selected count) |
|---|---:|---:|---:|
| h = h0 | 46.22 | 8.72; 2048 | 3.87; 128 |
| h = 0.35h0 | 44.82 | 9.54; 2048 | 9.78; 512 |

These are mean complete times over two runs, with each partial method using its best measured count. Fixed-count curves and raw ranges are also supplied. On the narrow kernel, the best Schur and Nyström timing ranges overlap; both provide substantial gains over direct.

The weak-regularization control changes the answer at n=8192: with 512 selected points, Schur and Nyström take about 13.26 s and 11.63 s versus 6.63 s for direct. With 1024 selected points, they take 3.43 s and 5.20 s. Plain CG reaches the same accuracy after 15,249 iterations, taking about six minutes. Scale creates an opportunity, while spectrum, regularization and selected count determine whether setup pays off.

The initial selection study contains 1,120 solves across five fixed data cases, two regularizations, three selected counts, three selectors and three selection seeds, with two timings per configuration. All 270 Schur/Nyström paired seed/settings converge. Schur is faster in 164 pairs; the geometric mean of Nyström time divided by Schur time is 1.43. Eight unpreconditioned CG solves reach the iteration limit without attaining the target accuracy; their iterations, achieved residuals and elapsed times remain in the records, and they are excluded from successful-solve speedups.

At lambda=1e-5 with farthest-point selection, Nyström is faster at 128 selected points in all five cases, while Schur is faster at 640 points in all five. Larger factors can reduce iterations yet increase total time. Direct Cholesky remains an important reference, particularly on smaller real datasets. These are single-data-split CPU measurements; selection seeds are not independent dataset splits.

## Reproduce

Use Python 3.12 or newer (the recorded experiment used Python 3.13). From this repository directory:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-course-project.txt
.venv/bin/python -m pip install --no-deps -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests -q
.venv/bin/python scripts/prepare_course_project.py
.venv/bin/python scripts/run_course_project.py
.venv/bin/python scripts/analyze_course_project.py
.venv/bin/python scripts/run_course_scaling.py
.venv/bin/python scripts/analyze_course_scaling.py
.venv/bin/python scripts/run_course_column_supplement.py
.venv/bin/python scripts/run_course_column_endpoints.py
.venv/bin/python scripts/analyze_course_column_supplement.py
.venv/bin/python scripts/analyze_course_column_supplement.py --directory column-supplement-endpoints
.venv/bin/python scripts/combine_course_column_supplement.py
bash scripts/build-course-project.sh
```

The data preparation script only creates missing prepared cases. Original UCI data archives are downloaded if the included numeric data files are absent; dataset sources and hashes are in `data/manifest.json`. Training-only preprocessing and offline synthetic mixed-target generation are implemented in `src/nystrom_project/datasets.py`. Dataset preparation/reference generation is excluded from solver timings.

The experiment runner resumes existing matching records instead of silently replacing them, and rejects changed source/configuration hashes. To create a fresh independent measurement set, preserve or move `results/course-project/` before running the experiment; regenerate figures and PDFs from the new records. Fresh preparation may produce different archive hashes due to metadata/timings; inspect manifest metadata and compare array contents rather than assuming byte-identical NPZ archives across environments.

Building PDFs requires Tectonic on PATH or `CS6220_TECTONIC` pointing to its executable. The build script also recognizes the existing parent course workspace's Tectonic cache. No online service or AI API is required to run the solvers or reproduce the analysis.

## Evidence and interpretation

The nine-slide presentation explains the application, bandwidth, eigenvalue decay, Nyström preconditioning and the Schur residual before comparing runtimes. The size plot retains all five n values. The column-count figure shows seven measured counts (128, 256, 512, 768, 1024, 1536, 2048) for both bandwidths at n=16384; a separate sentence compares iteration counts and total time; the final cost decomposition explains their different trends. All nine pages belong to the seven-minute presentation. There are no backup or appendix pages. Definitions and conclusions are on the slides; notes provide optional pacing only. Its main scaling figure holds the selected count at 512; additional curves and tables report each method's best measured count from the deduplicated grid {128, 512, n/8}. The scaling inputs are nested 3-dimensional Gaussian samples, with Gaussian bandwidths h0 and 0.35h0, where h0 is the median pairwise distance on the first 1024 samples. Both kernels use a fixed noisy smooth target. They are new controlled inputs, not enlarged copies of the five original datasets. Normalized regularization is held fixed: `(K + n*mu I) alpha = y`, with `mu=1e-3/2048`. A sensitivity check at n=8192 uses `mu=1e-5/2048` and counts 512 and 1024. The latter count was added after the observed weakly regularized h=0.35h0 cost at 512 exceeded direct; the original results remain part of the comparison. Spectra on a common 1024-point subset characterize the two bandwidths; they are not full-size eigendecompositions.

Scaling records use arithmetic means and ranges of two sequential timings with reversed method/count order. Both runs must converge to enter a complete-time comparison. Scaling runs continue to the prescribed tolerance without a wall-time or iteration-count cutoff. Numerical failures remain in the raw records. Initial 90-second capped attempts are retained separately in `initial-capped-attempts.jsonl` and rerun without the cutoff; they do not enter completed-time comparisons. Each solve includes kernel construction, selection, setup, iterations and original-residual verification. A second blocked residual calculation and coefficient comparison against direct Cholesky audit accuracy outside the timed solve. Peak RSS covers the whole isolated worker, including that extra check. Workers use at most 10 GiB of address space. The runner preserves matching records on resume. Execution amendments and prior source hashes are recorded in the manifest: interpreter launches were replaced by fork-isolated workers, then artificial stopping cutoffs were removed at the user’s request. Inputs, solver equations, accuracy target and timing boundaries were preserved; already-converged measurements remain valid.

The supplementary `results/course-project/matrix-diagnostics.json` records matrix error and one-shot approximate-solution error, input hashes and block-factorization checks. On the Smooth n=256, m=64, lambda=1e-5 diagnostic, relative matrix spectral error is 0.022%, while relative coefficient error from solving once with the approximation is 9.56. The same example is closed in `presentation-answers.json`: Nyström-PCG and Schur-CG both reach the original residual target, with relative coefficient errors 1.41e-8 and 2.70e-8. These are numerical solution diagnostics, not prediction-error measurements. Matrix heatmaps represent computed arrays saved in `matrix-visual-data.npz`; residual panels use explicitly labeled symmetric-log scales.

`results/course-project/runs.jsonl` contains every scheduled outcome. `manifest.json` records sources, dataset identities, versions and BLAS configuration. The analysis checks matched index hashes and original residual accuracy. Timings are averaged within each selection seed, then summarized by median and full range across three seeds; ranges are not confidence intervals. The diagnostic spectra use smaller n=256 subsets and are not mixed with full-size solver timings. Peak-array measurements in `memory.json` are separate from timing and are not process RSS.

`docs/course-project-report.tex` states the precise preconditioner, stopping policy, limitations and literature distinctions. The presentation has nine slides in total, with a 7-minute rehearsal guide (6:30 planned content plus 30 seconds reserve), figure pointers and transitions. Original numerical matrix and bandwidth/spectrum figures are reused. The slide m-sweep and cost decomposition use the 56 fresh measurements in `results/course-project/column-supplement/full-grid-summary.json`, generated by `scripts/build_course_column_slide.py` and `scripts/build_course_slide_cost.py`. The report retains the original scaling measurements and figures from `scripts/build_course_columns_comparison.py` and presents the fresh seven-count sweep separately. The two timing batches are not pooled; Cholesky comparisons use the original scaling batch. The redesigned size comparison is regenerated without solver calls by `scripts/build_course_scaling_comparison.py`; it shows Cholesky time divided by each method time, with actual Cholesky times below. Scaling analysis figures are regenerated by `scripts/analyze_course_scaling.py`; `scripts/build_course_story_figures.py` renders the opening matrix/cost figure, bandwidth curves and heatmaps, fixed-versus-growing column-count comparisons across all five sizes, and the weak-regularization comparison from retained data. Initial presentation figures are regenerated by `scripts/build_presentation_assets.py` and `scripts/build_matrix_visuals.py`. The latter computes explicit matrices and 18 supplementary one-shot approximation diagnostics on the existing n=256 subsets. `scripts/check_presentation_answers.py` records two original-residual trajectories and verifies their results against the original solver, then summarizes all four solver baselines from existing timings. These diagnostics are separate from the 1,120 timed runs. Codex assistance is disclosed in the report and presentation.

## Earlier work

The submitted proposal is preserved under `proposal/`. [The earlier research log](docs/legacy-research-log.md), `docs/method-revision.json`, and the other scripts/results document the original residual-adaptive research and exploratory memory/precision variants. Their old success criteria are historical; the current project objective is recorded in `ccfa.yaml` and `docs/course-project-state.json`. They are not required to reproduce the main project.

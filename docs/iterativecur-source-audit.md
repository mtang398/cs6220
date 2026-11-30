# IterativeCUR source and reproduction audit

The preserved upstream implementation is the execution reference. The previous Python experiments implement related constructions with different stopping, factorization, baseline and matrix settings; they do not reproduce the paper's experiments.

## Preserved source

Repository: https://github.com/nathanielpritchard/IterativeCUR_code

Commit: `847cdff7eed5968ebd499d14da68bdc2b91cd6de`.

Local copy: `project/literature/IterativeCUR_code/`. Its `provenance.json` records all 32 `.m`/`.sh` source files plus README/LICENSE included in that count, their upstream Git blob SHA1, local SHA256 and sizes. Total source size is 46,341 bytes. Files were fetched through the GitHub connector and their bytes verified against Git blob hashes. No author result files or matrix datasets were copied.

Paper reference: local `iterativecur-2509.21963v2.pdf` and `.txt`, Sections 3–5. The paper's pseudocode and experimental source are distinct specifications.

## Baseline identity and implementation

- Section 5 compares IterativeCUR-LUPP with fixed-rank sketched LUPP (s-LUPP), attributed to Dong–Martinsson, and MATLAB `svdsketch`, attributed to Yu–Gu–Li. SVDSketch returns an SVD approximation, not CUR.
- `src/curers/cur.m:5–16`: when sketching is enabled, draw a Gaussian matrix with `rows` rows, select columns from its product with A, select rows from C, and return QR factors of the intersection. For square rank-r CUR, the sketch has exactly r rows. The `sketch` argument acts as a switch; it does not set the actual width.
- `src/index_selection/idx_LU.m:2–5`: zero previously selected columns, apply MATLAB LU to the transpose, and take the requested pivots. No numerical deficiency cutoff or shortened block is implemented there.
- `src/rigorous_test.m:94–107`: run SVDSketch first, then assign the first returned column count to both s-LUPP row and column counts. The code does not use rank doubling.
- Dong–Martinsson's separate repository, commit `a44ae19850f12200cb2b46a239e8116ed0ae6369`, `cur/CUR_LUPP.m`, uses default k+10 sketching and row-first selection in its ordinary nonstreaming branch. Those defaults must not replace the IterativeCUR authors' actual `cur.m` when reproducing their comparison.

## Algorithm 3.1, experimental MATLAB source, and previous Python code

| Feature | Paper / author experimental implementation | Previous Python implementation |
|---|---|---|
| Iterative sketch width | Algorithm 3.1: floor(1.1b). `IterativeCUR.m:29`: ceil(1.1b), scaled by inverse square root of width | floor(1.1b), unscaled Gaussian |
| Stopping estimator | Algorithm 3.1: relative left-sketch residual. Experimental source: independent right sketch S2 with ten columns (`IterativeCUR.m:31`), error `norm(Res*S2,'fro')` (`approx_error.m:14`), compared with epsilon times exact norm(A) (`rigorous_test.m:92`) | Left-sketch residual divided by norm(GA) |
| Core operations | `cur.m:16` and `approx_error.m:6`: recomputed QR; reconstruction via triangular solves | Explicit GELSY pseudoinverse with a numerical rank cutoff |
| Fixed-count mode | Complete blocks, controlled by explicit max_it; no partial final block | New exact-count adapter had shortened final blocks |
| Default iteration cap | `IterativeCUR.m:21`: floor(min(shape)/(3*(b+oversampling rows))) | Smaller matrix dimension as selected-count cap |
| Stopping-mode guard | `IterativeCUR.m:75` literally checks maxit==naive_maxit; an explicit count equal to that value also satisfies the guard | Separate tolerance/selected-count logic |
| Numerical deficiency | Requested LU pivots taken directly | Numerical cutoff and truncated selections |
| Previously selected pivots | Zeroed in source residual | Removed from candidate arrays |
| Storage | Selected subsets preserve sparse input storage | Selected C/R explicitly converted to dense arrays |
| Baseline | One s-LUPP construction; SVDSketch also evaluated | Rebuilding/rank-doubling and fresh-sketch controls |
| Timing | MATLAB, sequential method batches; `rigorous_test.m:21–22` sets eight threads and seed 3 | Python, one thread, paired/reversed ordering |

The author source recomputes QR: its incremental QR branch in `approx_error.m` is disabled with `if false`. It should not be described as using incremental QR in measured experiments. Construction timing and accuracy evaluation are separated in `decomp_test.m:20–42`.

The rank-doubling, fresh-sketch, independent-threshold, Chernoff-threshold and unapproved fixed-rank Python variants and their associated tests have been removed. The original `iterative_cur.py` remains pending fidelity assessment; retaining it does not certify it as a source reproduction.

## Published experimental settings

The following settings come from Section 5, not newly selected benchmark configurations.

| Section | Inputs and requested outcomes | Repetitions / settings |
|---|---|---|
| 5.1, Tables 2, Figures 1–2 | Dense 30,000-square rank-2,000 Gaussian product, tolerance 1e-6; SuiteSparse c-67, dimension 57,975, tolerance 1e-2 | Ten runs; IterativeCUR and SVDSketch block size 250 |
| 5.2, Table 3, Figures 3–5 | Low-Rank PD (30,000), G7Jac200 (57,310), Bayer01 (57,735); ranks 500,1000,1500,2000,2500,3000,3500,4000 | Five runs per method/matrix/rank; block size 250 |
| 5.3, Figure 6 | Lehmer and Low-Rank PD, both dimension1,000; ranks150,350,550,750,950; the latter uses Gaussian rank100 (footnote8) | Block size50; compare LUPP, QRCP and Osinsky (Osinsky columns, QRCP rows); truncated SVD/SVDSketch accuracy references; no runtime comparison |
| 5.4 | Bayer01 and Low-Rank PD; ranks500,1000,1500,2000,2500 | Block sizes5,50,100,500 |
| 5.5, Figure 9 | SuiteSparse mawi_201512012345, dimension18,571,154; ranks100,200,450,900,1800,3600 | One run per setting; block size50; paper records failed/slow competing methods, including a12-hour termination |

Section 5 identifies MATLAB2025a and a48-core Intel Xeon Gold6442Y system with2TB memory. Hardware capacity is not equivalent to the thread count: the checked script sets eight computational threads.

## Checked-in defaults do not directly reproduce all paper figures

- `src/test.sh` currently sets N=30000, b=50, generated rank5000, five samples and tolerance3e-7. These are not the Section5.1 settings above. `max_it` and matrix name come from positional arguments.
- `src/big_exp.m:8–9` currently sets b=50 and `nblocks=[4]`, which runs rank200 only, not the complete Section5.5 grid. CUR errors there use a separate ten-vector right sketch; other experiments evaluate errors with the BigNorm routines.
- `src/rigorous_test_block.m` has SVDSketch and s-LUPP execution commented out; it executes the IterativeCUR block-size study.
- `src/matrix_generation/mat_gen.m` loads SuiteSparse files from `matrix_generation/sparse_matrices/`. Those datasets are not included in our preserved source-only copy.
- Sparse/large-scale error-evaluation routines and the selected rank returned by SVDSketch must be retained as the source specifies. Replacing them with our own stopping, reference-rank assignment or baseline would change the experiment.

Before execution, paper settings must be reconciled with these checked-in defaults. No smaller, substituted, or tuned benchmark is authorized by this audit.

## Runtime and resource feasibility

Windows MATLAB R2023b was found at `C:\Program Files\MATLAB\R2023b\bin\matlab.exe`. Its `toolbox/matlab/sparfun/svdsketch.m` exists. No Linux MATLAB or Octave executable was found on PATH or under standard `/usr/local/MATLAB` and `/opt/MATLAB` directories. The Windows release differs from the paper's2025a; startup and MATLAB license checks succeeded; details follow.

A single dense30000-square double matrix requires7.2GB (6.71GiB), before generation factors, sketches, QR workspaces and CUR factors. At rank4000, one30000-by4000 double factor alone requires0.96GB. The large sparse case cannot be sized from its dimension alone: actual nonzero count and sparse factor storage are needed. The paper's2TB host is material to its largest experiment. The missing SuiteSparse files and runtime/version/resource verification are concrete prerequisites; no baseline substitution is implied.

Runtime check progress: Windows host reports33,250,652KiB total physical memory (31.71GiB) and10,175,708KiB free (9.70GiB) at inspection. WSL reports15GiB total and13GiB available. The Windows MATLAB batch command started but initially printed stale CVX path warnings and a user-startup message about `/var/tmp/lastworkspace.mat`; the command then returned version23.2.0.2485118 (R2023b) Update6, located `svdsketch.m`, and returned1 for `license('test','MATLAB')`, with exit code0. A user finish script emitted a workspace-recovery-location warning on exit. Existing user startup behavior must be accounted for before interpreting execution conditions. No solver experiment was launched.

Practical execution route: invoke the installed Windows `matlab.exe -batch` from WSL and select the preserved source `src` directory using its Windows path. The existing MATLAB installation can execute the exact author functions and provides SVDSketch, without a Python replacement. R2023b is not the paper's2025a; that release mismatch and the published dataset/settings discrepancies above remain explicit. Installation or experimental execution was not performed in this audit.

## Prepared published sparse inputs

The three author-repository binaries are now present at their original `src/matrix_generation/sparse_matrices/` paths. They were downloaded unchanged over HTTPS because the GitHub connector does not return binary blobs; Git SHA1 values from the pinned repository tree were verified before accepting the files. Separate `dataset-provenance.json` records SHA256, Git SHA1, exact byte length and loaded Problem metadata. The source-only provenance manifest remains unchanged.

| File | Actual shape | Nonzeros | SuiteSparse identity |
|---|---|---|---|
| c-67.mat | 57,975 × 57,975 | 530,229 | Schenk_IBMNA/c-67, ID952 |
| bayer01.mat | 57,735 × 57,735 | 275,094 | Grund/bayer01, ID452 |
| g7jac200.mat | 59,310 × 59,310 | 717,620 | Hollinger/g7jac200, ID566 |

The paper Table3 prints57,310 for G7Jac200. The pinned author binary and [official SuiteSparse entry](https://sparse.tamu.edu/Hollinger/g7jac200) both identify59,310. The input remains the unchanged author binary; no dimensional adjustment was made.

### MAWI resource inspection (not downloaded)

The [official MAWI/mawi_201512012345 entry](https://sparse.tamu.edu/MAWI/mawi_201512012345) reports18,571,154 rows/columns and38,040,320 nonzeros. A double CSC representation with64-bit indices needs approximately0.705GiB for values, row indices and column pointers, excluding metadata and spare capacity. The sparse input itself is not the largest allocation.

At the paper's block size50, the author IterativeCUR sketch width is55. Each dense55-by18,571,154 array requires7.610GiB. Both the random sketch S and cached product SA exist; the independent ten-column S2 costs1.384GiB. Residual updates, their intermediates and row residuals add further large allocations. The observed Windows free memory9.70GiB is below even S+SA alone (15.220GiB). This is a resource estimate from actual source array shapes, not a measured peak-memory result.

For s-LUPP, a rank100 sketch is13.837GiB per dense array; S and SA alone total27.673GiB. A rank900 array is124.529GiB, and rank3600 is498.117GiB. SVDSketch also needs rank-dependent dense bases. The paper's2TB machine is therefore material to the full published large-scale comparison. No MAWI download, allocation trial, smaller substitute, or altered rank grid was attempted.

## Section 5.2 provenance recovered from repository history and author records

Read-only investigation of the public repository history found twelve commits through pinned `847cdff7eed5968ebd499d14da68bdc2b91cd6de`. This section concerns the authors' records, not measurements from this project.

### Actual recorded tolerances and attained ranks

All45 fixed-count raw CSVs matching the three methods (`svd`, `curslu`, `iterative_curlu`), the three Section5.2 matrices, block250, and iteration limits2,4,8,12,16 were inspected through the GitHub connector. Each contains five runs. Every recorded `n_cols` equals the corresponding500,1000,2000,3000,4000 count, including SVDSketch. Their `threshold` fields are consistent within each matrix:

| Matrix | Author-recorded tolerance | Available selected counts | Runs per method/count |
|---|---|---|---|
| Low_Rank_PD | 2e-7 | 500,1000,2000,3000,4000 | 5 |
| bayer01 | 2e-7 | 500,1000,2000,3000,4000 | 5 |
| g7jac200 | 3e-7 | 500,1000,2000,3000,4000 | 5 |

Representative primary records at the pinned commit:

- [Low_Rank_PD SVDSketch, rank4000](https://github.com/nathanielpritchard/IterativeCUR_code/blob/847cdff7eed5968ebd499d14da68bdc2b91cd6de/src/csvs/svd_Low_Rank_PD_30000_250_0_16.csv).
- [Bayer01 SVDSketch, rank4000](https://github.com/nathanielpritchard/IterativeCUR_code/blob/847cdff7eed5968ebd499d14da68bdc2b91cd6de/src/csvs/svd_bayer01_57735_250_0_16.csv).
- [G7Jac200 SVDSketch, rank4000](https://github.com/nathanielpritchard/IterativeCUR_code/blob/847cdff7eed5968ebd499d14da68bdc2b91cd6de/src/csvs/svd_g7jac200_59310_250_0_16.csv).

The same filename pattern with iteration suffix2,4,8,12 and method prefixes `curslu`/`iterative_curlu` provides the other inspected records. This resolves the tolerance used in the stored experiments. It does not prove that another MATLAB release will attain identical ranks, nor does it justify disabling or altering SVDSketch stopping.

### Rank-grid discrepancy

Paper Section5.2 lists500:500:4000. The pinned repository contains only the five counts above for these three methods/matrices. [test_parallel.sh](https://github.com/nathanielpritchard/IterativeCUR_code/blob/847cdff7eed5968ebd499d14da68bdc2b91cd6de/src/test_parallel.sh) explicitly launches iteration limits2,4,8,12,16. No corresponding raw records for1500,2500,3500 were found in that tree. `src/analysis.R` forms the fixed-rank summaries by grouping the records' actual `n_cols`; it does not create the missing intermediate ranks. Therefore the published textual grid and checked-in evidence must remain separately identified.

### History does not resolve Gaussian generation rank

- `src/test.sh` has only two path-history commits: initial code `6a1ebf199df44696d39c19cd229583f3005f74e1` and documentation edit `5c4e20714cb52a1d4ee30fbdce5e956b40273651`. The latter changes comments only. Initial and current operative settings are N30000, B50, R5000, S5, O0, E3e-7.
- `src/test_parallel.sh` and `src/matrix_generation/mat_gen.m` have only the initial code commit in their path histories.
- `src/rigorous_test.m` has the initial version and cleanup commit `bb8045bcd6dd8b00e6e6a54158054a60d64279f8`. Initial code already takes s-LUPP's rank from the first SVDSketch output and passes the tolerance to SVDSketch.
- The raw CSV schema records method, approximation counts, tolerance, timings, errors and matrix label, but not the Gaussian factor-generation rank. Thus `R5000` in a checked-in launch default is not verified provenance for the recorded Low_Rank_PD matrix, and does not override the paper's rank2000 construction.

No earlier exact end-to-end published configuration was recovered. The new findings resolve recorded tolerances and reveal the five-versus-eight-point rank-grid discrepancy; they leave the Gaussian generation-rank conflict unresolved. No source, baseline, prepared configuration, or running experiment was changed.

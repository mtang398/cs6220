# IterativeCUR: published experiment configurations

This document records the experiments in §5 of Pritchard, Park, Nakatsukasa, and Martinsson, *IterativeCUR: Large Rank-Adaptive Approximation from a Small Recycled Sketch*, arXiv:2509.21963v2. Page numbers below are the printed PDF pages. It contains no newly designed benchmark configurations and records no executed reproduction.

Sources: [paper v2](https://arxiv.org/abs/2509.21963v2); local `literature/iterativecur-2509.21963v2.pdf` and `.txt`; [author repository](https://github.com/nathanielpritchard/IterativeCUR_code), local `literature/IterativeCUR_code`, commit `847cdff7eed5968ebd499d14da68bdc2b91cd6de`. The local snapshot includes MATLAB and shell source plus the three hash-verified author matrices c-67, bayer01 and g7jac200; no author result files are used as our measurements. Script paths below are relative to that repository's `src/` directory.

## Shared published setup

§5, p.16: MATLAB 2025a; 48-core Intel Xeon Gold 6442Y, base 2.6 GHz / boost 4 GHz, 2 TB RAM. The paper compares IterativeCUR with LUPP selection, sketched LUPP (s-LUPP, Dong and Martinsson), and MATLAB `svdsketch` (SVDSketch, Yu, Gu, and Li). The index-selection study additionally compares alternative selection rules and the best SVD error.

The measured approximation error is relative Frobenius error. `decomp_test.m` times the method call, then computes error quantities outside that timer; matrix generation and the initial `norm(A,'fro')` also occur outside its timer. It records time, numbers of selected columns and rows, one-sided errors, and overall error. The huge sparse script uses different error computations, specified below.

## §5.1: fixed precision, ten runs

Source: pp.17–18, Table 2 and Figures 1–2. Table 2's printed caption says “fixed rank”; its tolerance column and §5.1 text describe the fixed-precision experiment.

| Matrix | Dimensions | Construction/source | Relative tolerance | Block size | Runs per method |
|---|---:|---|---:|---:|---:|
| Low-Rank | 30,000 × 30,000 | A = G1 G2ᵀ, independent standard Gaussian G1,G2 of size 30,000 × 2,000 | 10⁻⁶ | 250 for IterativeCUR and SVDSketch | 10 |
| c-67 | 57,975 × 57,975 | SuiteSparse, sparse | 10⁻² | 250 for IterativeCUR and SVDSketch | 10 |

Methods: IterativeCUR-LUPP, s-LUPP, SVDSketch. Figures show error, returned rank, and elapsed construction time. Box plots show median, quartiles, minimum, and maximum.

Script mapping: `low_rank_tester.sh` passes arguments to `rigorous_test.m`, which invokes all three methods through `decomp_test.m`. `matrix_generation/mat_gen.m` labels are `Low_Rank` and `c-67`. The published parameter combination is not the current default of `test.sh`.

**s-LUPP rank selection in the author script:** `rigorous_test.m` first runs all SVDSketch trials, takes the first trial's `n_cols`, and uses that single rank as both `n_rows` and `n_cols` for every s-LUPP trial. s-LUPP is therefore not an independently tolerance-adaptive algorithm in this script. Its timing excludes the preceding SVDSketch runs. This is the inspected source behavior, rather than a new rank-selection policy.

## §5.2: fixed rank, five runs

Source: pp.18–21, Table 3 and Figures 3–5.

| Matrix | Dimensions | Construction/source |
|---|---:|---|
| Low-Rank PD | 30,000 × 30,000 | Low-Rank construction from §5.1 plus diagonal d_i = (1 − exp(−log(30000)/log(5)))^i, i=1,…,30000 |
| G7Jac200 | Paper lists 57,310 × 57,310; original author binary is 59,310 × 59,310 | SuiteSparse, sparse; use unchanged author binary |
| Bayer01 | 57,735 × 57,735 | SuiteSparse, sparse |

For every matrix and method, target ranks are **500, 1000, 1500, 2000, 2500, 3000, 3500, 4000**. IterativeCUR and SVDSketch use **b=250**. Each matrix/method/rank combination has **five runs**. Methods: IterativeCUR-LUPP, s-LUPP, SVDSketch. Figures report median relative error, runtime, FLOPs, and FLOPs per second. The paper describes FLOP counting in footnote 6, p.18; these are not additional elapsed-time measurements.

Script mapping: `test.sh` → `low_rank_tester.sh` → `rigorous_test.m` → `decomp_test.m`; matrix labels `Low_Rank_PD`, `g7jac200`, `bayer01`. For the published b=250 grid, rank/b corresponds to 2,4,6,8,10,12,14,16 iterations. This is arithmetic mapping of the published grid, not an extra grid. Current `test_parallel.sh` supplies only 2,4,8,12,16, and current `test.sh` sets b=50, generation rank=5000, five samples, and epsilon=3e-7. Those checked-in defaults do not reproduce the published grid or the §5.1-derived generation rank. The fixed-rank section does not specify an early-stopping tolerance. Author raw CSVs at the pinned commit record epsilon=2e-7 for Low-Rank PD and Bayer01, and 3e-7 for G7Jac200. All five repetitions reach their stored target ranks, including SVDSketch. These records cover ranks500,1000,2000,3000,4000; records for1500,2500,3500 were not found. The paper's eight-point grid and the repository's five-point grid are distinct sources. See `iterativecur-source-audit.md`, “Section5.2 provenance recovered from repository history and author records,” for primary links. The recorded tolerances supply executable settings; they do not justify changing a solver if another MATLAB release returns a different rank.

The name “Low-Rank PD” is the paper's label. Its displayed construction and `mat_gen.m` use two separate Gaussian factors, not a symmetric positive-definite construction. Do not replace it with G Gᵀ.

## §5.3: index selection, fixed rank

Source: pp.20–22, Figure 6 and surrounding §5.3 text.

| Matrix | Dimensions | Construction/source | Target ranks | Block size |
|---|---:|---|---|---:|
| Lehmer | 1,000 × 1,000 | MATLAB `gallery('lehmer',1000)` | 150,350,550,750,950 | 50 |
| Low-Rank PD | 1,000 × 1,000 | Gaussian generating factors with 100 columns; diagonal specification differs between paper footnote 8 and code (see below) | 150,350,550,750,950 | 50 |

Figure 6 compares IterativeCUR using LUPP, QRCP, and Osinsky selection, with SVD and SVDSketch references. The Osinsky variant uses Osinsky for columns and QRCP for rows. The paper omits a runtime comparison because its Osinsky implementation is not optimized.

Script mapping: `selection_test.m`. It sets `ntrials=5` for each IterativeCUR selection rule; runs SVDSketch once per rank and copies that value into five output rows; computes the SVD tail deterministically. Thus five output entries for SVDSketch are not five independent executions.

**Unresolved matrix specification:** footnote 8 (p.20) says to take only the first 100 entries of the diagonal vector defined in §5.2, while describing a 1000 × 1000 matrix. It does not specify how that 100-entry diagonal is embedded. `mat_gen.m` instead builds a full 1000-entry diagonal using n=1000. This difference must remain explicit; neither interpretation is silently substituted for the other.

**Unresolved checked-in script settings:** comments specify start rank 150 for these matrices, but the active value is 200. Moreover, `mi` from the nominal rank grid is assigned directly to `constants.maxit`, passed as an iteration count, and multiplied by block size in output ranks and SVD tails. As checked in, these units do not implement Figure 6's stated rank grid. The source sets epsilon=1e-14 for IterativeCUR and `max(epsilon,2e-8)` for SVDSketch; these are source settings, not tolerance-driven experiments in the published section. The script starts with `rng(13132,'twister')`, but the Low-Rank PD call to `mat_gen` resets the RNG, as described below. The published figure's exact executed script version is not established by this snapshot.

## §5.4: block size, five runs

Source: pp.22–23, Figures 7–8; matrices from Table 3.

| Matrix | Dimensions | Block sizes | Target ranks | Runs per combination |
|---|---:|---|---|---:|
| Bayer01 | 57,735 × 57,735 | 5,50,100,500 | 500,1000,1500,2000,2500 | 5 |
| Low-Rank PD | 30,000 × 30,000 | 5,50,100,500 | 500,1000,1500,2000,2500 | 5 |

Only IterativeCUR with LUPP selection is compared across block sizes here. Figures show median error and median runtime.

Script mapping: `test_block_parallel.sh` → `test_block.sh` → `low_rank_tester_block.sh` → `rigorous_test_block.m`. The parallel script's paired iteration counts and block sizes produce exactly the five published target ranks for each block size. `test_block.sh` specifies n=30000, generation rank=2000, five samples, oversampling=0, epsilon=1e-20. `rigorous_test_block.m` has only the IterativeCUR-LUPP experiment active. Epsilon=1e-20 is a checked-in source setting; the paper specifies a fixed-rank study, not this tolerance as an accuracy target.

## §5.5: huge sparse matrix, one run

Source: pp.23–24, Figure 9.

- Matrix: SuiteSparse `mawi_201512012345`, 18,571,154 × 18,571,154, sparse.
- Target ranks: **100,200,450,900,1800,3600**.
- Block size: **50** for IterativeCUR and SVDSketch.
- Methods: IterativeCUR-LUPP, s-LUPP, SVDSketch.
- One run per method/rank combination.
- Figure 9 displays relative error, runtime, FLOPs, and FLOPs per second. The paper reports terminating runs exceeding 12 hours; that is the published experiment's rule, not a newly imposed local runtime cap.

Script mapping: `big_exp.m`. It loads `matrix_generation/sparse_matrices/mawi_201512012345.mat`, runs the three methods, and sets b=50. Its current `nblocks=[4]` covers only rank 200, not the full published grid. The published ranks correspond to iteration counts 2,4,9,18,36,72.

The script uses threshold 1e-16 for IterativeCUR and 1e-7 for SVDSketch with fixed iteration counts. It evaluates CUR errors using a Gaussian right test matrix with ten columns, normalized by sqrt(10), divided by the exact norm of A. For SVDSketch it uses sqrt(norm(A,'fro')² − norm(S,'fro')²)/norm(A,'fro'). It supplies no RNG seed. These are code-specific evaluation details; the paper's figure alone does not specify the estimator. No matrix data are present in the local source snapshot.

## Parameter provenance and unresolved differences

1. **Randomness.** §5 does not give numeric seeds. `rigorous_test.m` starts with `rng(3,'twister')`; `mat_gen.m` also starts with that setting, then resets to `rng(12123)` for `Low_Rank` and `Low_Rank_PD`. The trials advance the resulting RNG stream sequentially; the harness does not set one separate seed per method/trial. `rigorous_test_block.m` relies on `mat_gen.m` for its reset. `selection_test.m` has the reset interaction stated above; `big_exp.m` has no explicit reset. Adding a custom seed grid would change the supplied protocol. In the installed MATLAB R2023b implementation, `svdsketch.m` lines 94–95 create a local `RandStream('threefry','Seed',0)` on each call, and line 113 draws from it. Consequently, the ten c-67 SVDSketch calls repeat the same sketch realization and measure timing variability; they are not ten independent sketch trials. The CUR methods use the advancing global stream. This observation concerns the installed release and does not establish how the paper's R2025a implementation handles randomness.
2. **Stopping estimator.** Algorithm 3.1 describes a residual sketch and a norm-of-sketch denominator; §5 footnote 4 discusses using norm(A,'fro') for normalization. The inspected harness actually passes epsilon times norm(A,'fro') to IterativeCUR. `approx_error.m` returns the norm of the residual left sketch multiplied by an additional normalized ten-column Gaussian right sketch. That estimator, rather than an independent confidence-calibrated test, is the supplied experimental code path.
3. **Sketch size and core solve.** The supplied IterativeCUR code uses ceil(1.1b) normalized Gaussian rows, whereas Algorithm 3.1 prints floor(1.1b). The code recomputes QR of the intersection and applies the approximation as C/T*(U'*R). Its QR-update branch is disabled. Source wrappers set extra row oversampling to zero. These details identify the published implementation; they are not optional enhancements to the baseline.
4. **Iteration semantics.** With `max_it=0`, the supplied implementation uses floor(min(m,n)/(3b)) when oversampling is zero. Its early-exit condition tests whether the effective max iteration count equals that default, rather than testing the original input directly. Fixed-rank interpretation therefore requires checking the actual called value; do not silently rewrite this condition and call the result the unchanged author baseline.
5. **Launch defaults.** The current standard, selection, and huge-matrix launch files do not all contain the full published configurations. The mismatches above remain unresolved provenance differences. The block-size launch grid does match §5.4. No replacement dimensions, matrices, tolerances, or trial counts are specified here.
6. **Threads and environment.** `rigorous_test.m` and `rigorous_test_block.m` call `maxNumCompThreads(8)`. The hardware description lists 48 cores; it does not imply every experiment used 48 computational threads. MATLAB version and author implementation must be recorded when reproducing timings. Source files do not establish the exact runtime environment of every published figure.

## Course deliverables

The [official project requirements](https://www.cs.cornell.edu/courses/cs6220/2026fa/assignments/project.md) require implementation/testing, a meaningful application or model application, and theoretical discussion, with flexible relative emphasis. They request reading and interpreting a couple of relevant papers or more depending on group size, appropriate citations for algorithms and software, acknowledgement of AI support, and student understanding of the submitted work. Required deliverables are proposal, presentation, and report. The [presentation requirements](https://www.cs.cornell.edu/courses/cs6220/2026fa/assignments/project-presentation.md) call for a brief overview of the task and relevant implementation/application/theory content. The seven-minute duration is the user's requirement; it is not a numeric limit stated in these cached official instructions.


## Single-run c-67 candidate screening (2026-12-01)

The user authorized one initial run per candidate. The comparison criterion is construction time at actual relative Frobenius error <=0.01. Full trial time includes the original error evaluations and is recorded only for execution planning. The original matrix, baseline implementations and tolerance remain unchanged. Historical baseline timings are ten-trial summaries, not paired with these new one-run measurements.

| Method | Construction seconds | Actual relative error | Selected rows/columns | Full trial seconds |
|---|---:|---:|---:|---:|
| Original IterativeCUR (historical median) |10.46006765|0.000466669822827972|1500|Not individually recorded|
| Exact residual-block projection (one run) |41.6250778|0.0004659667256664076|1500|218.362762|
| Independent-diagonal CUR (one deterministic run) |0.1411536|0.00654984338555187|1311|2.1172055|

The projection candidate is rejected for this time-to-target objective. Independent-diagonal CUR meets the same0.01 target and merits theoretical/prior-art assessment. Its actual approximation error was independently checked by explicitly forming the sparse CUR residual in SciPy; it agrees with the unchanged MATLAB author evaluator. The exact-arithmetic error bound is0.009701257264989663. All source hashes, drivers, raw tables, timing and audit records are under results/iterativecur/single-seed/.

Independent-diagonal CUR requires a real symmetric sparse matrix and a selected graph-independent set with a sufficient Schur-complement error bound. It does not assume positive definiteness; c-67 is indefinite. It has no block-size parameter and chooses its own count at the fixed tolerance. The original IterativeCUR baseline retains block250. The current timing is one deterministic run and does not establish a stable speedup or performance on other matrix classes. Methodological novelty remains under review.

The portable runner now exposes c67-projection-single and c67-independent-diagonal-single as optional one-run tasks. Its default queue remains empty; no ten-run repeats or Bayer01 runs are scheduled.


## Required block250 comparison (supersedes the earlier scalar-stopping comparison)

The user requires the candidate to add250 rows and columns per iteration and to check stopping only at completed blocks, matching the original experimental increment. The frozen earlier scalar-stopping results remain exploratory evidence; they are not the accepted comparison for this requirement.

`block_induced_matching_cur` retains the same induced-matching selection and bound, uses block250, relative tolerance0.01, and the author's default maximum77blocks on c-67. The original baselines are unchanged. One trial returns1500 rows/columns in six blocks, construction0.3635865s, full method-and-error-evaluation time6.814411s, and actual relative Frobenius error0.000487594054197441. Independent sparse residual formation agrees within floating-point precision. The final relative bound is0.003666184137563319.

Original IterativeCUR also returns1500 rows/columns, with historical ten-trial median construction10.46006765s and median error0.000466669822827972. Thus the observed construction-time ratio is28.77; candidate actual error is4.48%higher. This is a same-block, same-count, same-requested-tolerance comparison, not identical attained errors or a repeated candidate speedup estimate. All original evaluator routines and full input are preserved.

Record: results/iterativecur/single-seed/c67-induced-matching-block250/. No ten-trial campaign or Bayer01 run is scheduled.

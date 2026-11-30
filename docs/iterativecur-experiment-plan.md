# Executed IterativeCUR studies

The authoritative executed configuration is in `scripts/run_iterative_cur_study.py` and each `results/iterativecur/*/manifest.json`. The original proposal below is retained as planning history; its square synthetic pilot was not executed.

| Study | Sizes | Blocks | Tolerances | Data seeds | Selection seeds | Timing repeats | Methods |
|---|---|---|---|---|---|---|---|
| Paired | 256, 512 | 8, 16 | 1e-2, 1e-4 | 6220, 6221 | 0–4 | 2 | recycled, fresh, doubling |
| Stopping | 512 | 8, 16 | 1e-2, 1e-4 | 6220, 6221 | 0–9 | 1 | recycled, independent64, adjusted128 |
| Scaling | 1024, 2048, 4096, 8192 | 32 | 1e-3 | 6220 | 0–2 | 2 | recycled, fresh, doubling |
| Calibration | same as stopping | same | same | same | same | 1 | Chernoff threshold, 128 independent rows |

Every study uses all four families. Controlled matrices are rectangular N by 3N/2; Gaussian similarities are N by N. The scaling controlled spectra have fixed latent dimension512. Scaling kernels use nested samples and fixed bandwidths derived from their first1024 points. The report gives all spectral formulas.

Baselines are frozen. The optional improvement changes only the independent validation threshold and follows a Gaussian Chernoff derivation. No baseline-strengthening experiment is scheduled. Prior suggestions below to extend independent validation to every comparison method have been superseded by this constraint.

Completed analyses: `paired/analysis.json`, `stopping/analysis.json`, `scaling/analysis.json`, `calibrated-stopping/comparison.json` under `results/iterativecur`. Counts collapse timing repeats; runtime comparisons require matched successful configurations. The initial calibration comparison establishes saved steps. The completed paired timing follow-up below measures runtime without changing implementations.

## Paired calibration timing follow-up

The earlier calibration comparison establishes changed step counts but used separate timing campaigns. The follow-up fixes those same 320 configurations and reruns the unchanged quadratic and Chernoff stopping implementations in one session, twice per configuration, reversing their order on the second repeat. It records 1,280 executions, complete construction and exact-audit times, and full selection/monitor histories. The comparison reports paired runtime ratios and absolute times across the full grid and separately for the 45 configurations that saved steps and the 275 unchanged configurations. These strata describe the measured mechanism; they do not replace the full-grid result. No baseline is modified or strengthened. The campaign completed all1,280 executions with every output verified; all640within-repeat selected-index/monitor-history comparisons agree on a common prefix. The overall median quadratic/Chernoff construction-time ratio is1.010, versus1.112among the45configurations saving steps. Descriptive quartiles and repeat variability are retained in `results/iterativecur/calibration-paired/comparison.json`.

## Original planning record (superseded where different)

# IterativeCUR experimental study

Status: planned experiments, 2026-11-30. No outcome is implied by this specification.

## Question and scope

Can a fixed small sketch discover enough rows and columns to approximate a matrix to a requested relative Frobenius error when the required rank is unknown? Measure the accuracy, attained rank, and completed computational cost of IterativeCUR, then determine when recycling the sketch helps.

The method is from Pritchard, Park, Nakatsukasa, and Martinsson, *IterativeCUR: Large Rank-Adaptive Approximation From a Small Recycled Sketch*, arXiv:2509.21963v2 (local `project/literature/iterativecur-2509.21963v2.pdf`). The instructor recommended this reference in `project/docs/instructor-feedback.txt`. This study concerns matrix approximation; it does not inherit the previous project's kernel linear-solver objective.

The course components are implementation and validation of the algorithm, compression of similarity matrices as an application, and interpretation of the residual-update identity, complexity, and theoretical limitations. A new algorithm is not required to conduct this study. Consider at most one mechanism change only after faithful reproduction exposes a specific issue.

## Methods and shared configuration

Use float64 arithmetic, a fixed recorded BLAS thread count (initially one), the same input matrix for every paired run, and no concurrent timed numerical jobs. Record software/library versions and algorithm revision. Matrix generation is outside algorithm timing and recorded separately. Every method receives the tolerance and its own permitted block/trial size, never the construction rank or an SVD-derived successful rank.

1. **IterativeCUR:** Algorithm 3.1, Gaussian selection sketch, default LUPP column and dependent row selection. Append indices selected from the sketched residual and actual residual columns. Recycle the initial product `G A`. The initial implementation should follow the paper's `c=floor(1.1 b)`; any deliberate adoption of the authors' code's `ceil` convention must be identified consistently in the run metadata. Apply the cross core through stable solves/factorizations rather than explicit inverse multiplication. Record full refactorization versus updates; do not claim the updated-core asymptotic cost for a refactorizing implementation.
2. **Sketched-LU CUR with increasing trial ranks:** start at rank `b`, then use `min(2r,n)` until stopping or exhausting the dimension. At each trial form an adequately wide Gaussian sketch (`floor(1.1r)`, at least `r`), choose `r` columns with LUPP, then choose rows dependently from these columns, and use the same core routine. Each trial is a fresh construction; all trials, sketches, and stopping work count in elapsed time. This is our specified rank-adaptive baseline, not a claim to reproduce an unnamed published adaptive algorithm.
3. **Fresh-sketch IterativeCUR ablation:** same growing index sets, block size, selection routines, core routine, and stopping rule as method1; replace the recycled selection sketch by an independent Gaussian sketch each iteration. Compute its residual as `G_new A - (G_new C) U R`, without forming a dense residual. Charge both full-matrix sketching and correction. This is an ablation that isolates reuse, not the paper's full method.

Use coupled row selection in all methods. Selected indices must remain unique. Record numerical rank deficiency, breakdown, any rank-revealing fallback and its cost. Silent regularization, dropping a failed seed, or returning a different approximation as though it were the requested method is not allowed. Record the configured rank exhaustion rule; the initial cap is the matrix dimension, with a final partial block if needed. There is no wall-time cutoff.

## Stopping and exact error audit

For the first faithful reproduction, method1 uses Algorithm3.1's literal selection-sketch relative residual stopping test. Method3 uses the analogous current selection sketch. The rank-doubling baseline uses its current trial sketch with the same relative threshold. Record these estimators separately from the actual error. These rules are inexpensive heuristics; this study does not attach the independent-test guarantee of Section3.3 to them.

After a method returns, evaluate `||A-CUR||_F / ||A||_F` directly in row blocks, outside the timed algorithm. Use direct residual accumulation rather than subtracting nearly equal squared norms. Retain the approximation returned by the algorithm. Do not quietly resume after a false stop or lower the accuracy target. This directly tests whether the nominal stopping rule delivered the requested accuracy.

Required timing fields:

- `algorithm_seconds`: initial sketch, all selection/core updates, internal stopping checks and all unsuccessful trials.
- `validation_seconds`: final direct Frobenius residual audit.
- `verified_total_seconds = algorithm_seconds + validation_seconds`.
- `generation_seconds`: separately recorded input construction time.

Only runs with directly measured error at or below the stated tolerance count as successful verified completions. A runtime advantage can be claimed at equal verified accuracy only for such runs. Report unsuccessful returns, their attained errors and elapsed times alongside the successful counts. A plot of successful times alone must show the corresponding failure counts. Comparisons of the selection mechanisms can also use fixed-rank traces, where final-error differences are visible rather than hidden by different stopping decisions.

Classify outcomes as: target met; false stopping (estimated criterion passed but exact target missed); dimension/rank exhausted without target; numerical breakdown; or execution failure. Save partial records when interrupted, without interpreting interruption as algorithmic nonconvergence. Count failures over seeds explicitly; three seeds are not enough to estimate a rare-event failure probability.

If pilot false stopping prevents meaningful time-to-tolerance comparisons, introduce the same independent verification policy for all methods in a separately versioned experiment. The original results remain. Derive any risk-controlled threshold from Section3.3 with its independence and repeated-testing assumptions; do not improvise a probability guarantee.

## Executed implementation pilot

Before the three-method study, the faithful recycled-sketch implementation was run on 96 cases. The authoritative configuration is `scripts/run_iterative_cur_pilot.py` and `results/iterativecur/pilot/manifest.json`. It uses n=256/512, b=8/16, tolerances 1e-2/1e-4 and seeds 0/1/2. Controlled matrices are rectangular n by 3n/2: the gap spectrum has n/8 values geometrically spaced from 1 to 0.1 and a flat 1e-6 tail; the gradual spectrum is exp(-linspace(0,12,n)). Gaussian similarity matrices are square and use the two bandwidths below. Matrix generation uses seed 6220+n, separately from algorithm seeds. Full input hashes are recorded.

This implementation pilot precedes the planned three-method study below; their configurations must not be pooled. It produced 83 verified target hits and 13 false stops, with maximum actual error/target 1.4452. No breakdown occurred. Algorithm time and exact-validation time are separate; input generation was not timed. The raw record includes every run and estimated/actual errors. These are correctness and stopping diagnostics, not a speedup comparison. The initial logging attempt failed on NumPy integer JSON serialization before writing any record; the corrected runner then completed all 96 cases.

## Initial pilot: explicit matrix families

Run square matrices at `n in {256,512}`, block/trial sizes `b in {8,16}`, relative tolerances `{1e-2,1e-4}`, and three paired seeds `{0,1,2}`. Run all three methods on each case. This gives 288 method runs for the four families below. Treat these as pilot evidence about correctness, rank adaptation and failure modes, not as large-scale performance evidence.

For the controlled families, generate independent Gaussian matrices and obtain orthonormal `U,V` by QR; form `A=U diag(sigma) V^T`. Let `q=max(4,floor(n/32))`, with singular values indexed from1:

- **Spectral gap:** `sigma_j=1` for `j<=q`; `sigma_j=1e-3 exp(-(j-q)/q)` afterwards.
- **Gradual decay:** `sigma_j=exp(-(j-1)/q)` for all `j`.

The exact optimal rank-error curve follows from the singular-value tail. Use it for evaluation and interpretation only. Different tolerances should expose different rank requirements; the construction does not impose an expected successful rank on the algorithm.

For the application families, draw `x_i` independently from the standard Gaussian distribution in three dimensions and form `K_ij=exp(-||x_i-x_j||^2/(2h^2))`. Set `h0` to the median strictly off-diagonal pairwise distance on these pilot samples:

- **Gaussian similarities, h=h0.**
- **Gaussian similarities, h=0.35h0.**

The two bandwidths share exactly the same points and ordering. Explain bandwidth as the distance over which similarity decreases. CUR may select different row and column sets and need not preserve symmetry; no PSD-preconditioner or linear-solver claim is made.

Use separate reproducible RNG streams for matrix generation, selection sketches, and any diagnostics. Pair methods by matrix and algorithm seed. The fresh-sketch ablation and recycled method share the first sketch, then diverge only as specified. Save matrix-generation parameters and RNG identifiers.

Pilot checks: correct shapes/index uniqueness; direct residual versus internal estimate; singular core handling; whether errors decrease sufficiently to meet targets; rank relative to the known optimal tail; actual cost distribution. An apparently slower or less accurate outcome remains a result. Validate the returned factorization against a direct small-matrix construction at least once per distinct implementation path before the numerical study.

## Scaling study, separate from the pilot

After pilot correctness issues are resolved, use `n in {1024,2048,4096,8192}`, initial `b=16`, tolerance `1e-4`, and paired seeds `{0,1,2}`. Do not change these parameters separately for each competing method based on its result.

First isolate matrix-size growth with a fixed controlled spectrum: construct thin `U,V` with512 orthonormal columns, set `sigma_j=exp(-(j-1)/32)` for `j=1,...,512`, and form the dense matrix `U diag(sigma) V^T`. This preserves a fixed approximation difficulty as n grows; disclose the fixed algebraic rank and the fact that algorithms do not receive it. Matrix generation and its thin factors are unavailable to the algorithms and excluded from algorithm time. This avoids an unintended full dense QR construction merely to generate the largest test.

Compare methods1 and2 on the full size grid. Include method3 at `n=2048` and `8192` to determine whether repeated full-matrix sketching explains the measured difference. Record all completed times and attained ranks, not only speedup. Count full-matrix sketch products and their widths; a small number of wide matrix products is not the same work as the same number of narrow products.

If required memory cannot be allocated, record that configuration as not run with its reason; do not invent an estimated completed time. There is no time-limit-based removal of a slow method. A rank cap introduced for a later experiment must be shared, explicit, and accompanied by target-not-reached records.

## Application study: compressing similarities

Use the same four sizes and three seeds on nested Gaussian point sets, with both bandwidths. Define `h0` once per seed from the first1024 points, excluding diagonal pairs; retain it across sizes. This holds the meaning of the kernel fixed while matrix size grows. Begin with `b=16`, tolerance `1e-4`, methods1 and2. Interpret attained-rank growth rather than assuming constant rank.

Report verified Frobenius error, retained row/column count, total factor storage, and construction time. Storage includes C, R, core factors, and sketch/workspace; separate input storage from additional storage. Compression is useful only when these factors are actually smaller than the input matrix. A small selection sketch by itself is not evidence of small total memory.

One untimed representative matrix-vector application can illustrate the meaning of the compressed similarity operator. If application acceleration is later claimed, explicitly time enough matched products to measure it and include construction amortization; it is not required for the initial construction-time question.

## Block-size study and mechanism interpretation

At `n=2048`, use `b in {8,16,32,64,128}`, tolerance `1e-4`, seeds `{0,1,2}`, and the fixed-spectrum scaling matrix plus both Gaussian bandwidths. Compare methods1 and3 so the study separates block width from recycling. Present error versus attained rank and completed time versus block size in separate figures or clearly separate panels, not overlaid metrics.

The fixed-spectrum case tests recovery of rank much larger than the sketch width. Gaussian cases test whether the same setting transfers when the spectrum changes. Record total selected rank: blocks can overshoot the rank needed for tolerance, and larger blocks can trade better matrix-multiplication efficiency for extra retained columns. Do not call the fastest observed block width universally optimal.

## Required records and figures

Each run record includes experiment version, method/revision, family, n, seed streams, b, sketch width, tolerance, returned rank, iteration/trial count, internal error estimate, exact relative error, status, timing components, core handling, selected indices, and storage accounting. Preserve iteration traces with estimated error and cumulative algorithm time. Exact checkpoint curves used for diagnostics are measured separately and never silently charged to one method but not another.

Figures should answer distinct questions:

1. Matrix and CUR factors: actual selected rows/columns and residual heatmaps on a small representative input.
2. True error versus rank, with the known singular-value-tail reference on controlled matrices.
3. Actual completed time versus increasing n, annotated with successful/failed run counts where necessary.
4. Time versus block size, paired with a separate retained-rank or accuracy comparison.
5. Initial sketch versus subsequent construction cost for recycled/fresh variants when it explains the outcome.

Use means with observed ranges for three seeds, preserving raw records. Do not claim statistical significance or rare-event reliability. Show both methods' actual times before deriving speedup; distinguish ratios of mean times from averages of paired speedups.

## Theory and subsequent decision

Explain the cached residual identity, the dependence between row and column selection, and the distinction between fixed sketch width and growing factors. Discuss the approximation-addition identity in Lemma4.2 as a mechanism explanation. Theorem4.4 uses Osinsky selection, not the default LUPP implementation; Remark4.5 includes heuristic assumptions. State that distinction when interpreting measurements.

After faithful pilot reproduction, select at most one modification only if an observed issue motivates it and predicts a measurable change. Possible decisions include improving stopping after actual false stops or changing core maintenance after measured dominance; these are alternatives, not a preplanned package. Preserve the original algorithm as the comparison and test the change on new paired seeds before broader claims. Do not add a modification solely to advertise novelty.

A seven-minute presentation should move from unknown required rank, to CUR and the recycled residual sketch, to measured accuracy, scaling, and the block-size tradeoff, ending with the supported answer. It should not present this plan as results or declare the project successful before the measurements exist.

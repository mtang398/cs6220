# IterativeCUR: remaining work and runtime estimates

Local research runs are paused. The default queue is empty, including Bayer01. All unfinished experiments below are optional and on hold. The completed c-67 baseline and Bayer01 ranks500 and1000 remain available; no additional run is needed to preserve or inspect them. Remote hardware is unspecified, so all numerical estimates refer only to the local machine.

## What is already available

| Task | Calls completed | Observed local elapsed time | State |
|---|---:|---:|---|
| c-67, three original methods, ten calls each | 30 | About155min | Complete; all targets met |
| Bayer01, requested rank500, three methods, five calls each | 15 | Roughly20–25min | Complete |
| Bayer01, requested rank1000, three methods, five calls each | 15 | About39min | Complete |
| c-67 row-selection candidate | 10 | About93min | Complete; no useful accuracy-cost gain; do not repeat by default |
| c-67 joint-replacement candidate | 10 | About67min | Complete; no useful accuracy-cost gain; do not repeat by default |
| Bayer01, requested rank1500 | No completed method CSV available at interruption | Interrupted; do not infer a complete duration | Stopped at the user's request; restart this case from its beginning if selected later |

The execution-state timestamps give25min08s for Bayer500,39min10s for Bayer1000 and154min55s for the original c-67 batch. These are launch-to-observed-completion intervals, not precision measurements of process lifetime: completion polling can add delay. The earlier approximate Bayer500 estimate was20min. The rank1500 MATLAB processes were stopped at the user's request; its state file records `interrupted_by_user`. The unchanged author harness writes its method CSVs at the end of the whole case and provides no resumable per-call checkpoint. An interrupted diary is not a completed result table.

Sources: `results/iterativecur/paper/*/execution-state.json`, the corresponding Bayer rank state files, `c67-comparison.json`, and `bayer01-comparison.json`.

## Optional Bayer01 tasks — not queued

| Cases | Additional calls | Local-equivalent planning estimate |
|---|---:|---:|
| Bayer01 rank2000 | 15 | Approximately80–100min |
| Bayer01 rank4000 | 15 | Approximately160–200min |
| Optional pair:2000 and4000 | 30 | Approximately4–5h |
| Other four unfinished Bayer cases:1500,2500,3000,3500 | 60 | Approximately7–9h additional |
| Entire unfinished Bayer grid:1500 through4000 | 90 | Approximately11–14h total |

These are extrapolations, not measurements or runtime limits. They scale the observed20–25min at rank500 and39min at rank1000 roughly with requested rank, because the original full error audits perform large dense projection products. Core factorizations and other construction work can grow faster than linearly, particularly at rank4000, so actual times can exceed these ranges. The measured500/1000 timings cannot establish a reliable upper bound. Do not present extrapolations as completed performance data.

Every Bayer case retains the original sparse57,735-square matrix, block250, tolerance2e-7 recorded in the authors' CSVs, five calls per method, and the unchanged author stopping/rank-assignment behavior. Requested rank is not a promise of attained rank. The full paper grid is500:500:4000; the authors' stored CSV grid has only500,1000,2000,3000,4000. Those provenance distinctions remain in each prepared manifest.

No case in this table is scheduled or recommended for automatic execution. The prepared Bayer runners are independent cases; completed500 and1000 results need not be rerun. A later explicit instruction is required before running any optional case.

## Scope of the entire paper study

| Paper section | Published scope and call count | Remaining work and timing knowledge |
|---|---|---|
| §5.1, tolerance-driven comparison | Two matrices × three methods × ten calls =60calls | c-67's30calls are complete. Dense Low-Rank's30calls remain. No local end-to-end timing exists for the30,000-square dense input; no credible numerical duration is assigned. |
| §5.2, fixed-rank comparison | Three matrices × eight counts × three methods × five calls =360calls | Bayer500/1000 account for30completed calls;330remain:90Bayer calls and240calls for G7Jac200/Low-Rank PD. Bayer extrapolations appear above. The other matrices lack local timing calibration and are optional. Low-Rank PD generation-rank provenance remains unresolved. |
| §5.3, selection strategies | Two matrices × five counts × three IterativeCUR selection rules × five calls =150IterativeCUR calls; source also computes ten SVDSketch approximations and two full SVD references | Defer. Checked-in rank/iteration units and the small Low-Rank PD diagonal specification remain unresolved. The source duplicates each single SVDSketch value across five rows; those are not five executions. No runtime estimate is supported. |
| §5.4, block-size sweep | Two matrices × four block sizes × five counts × five calls =200IterativeCUR calls | Defer. No local sweep timing exists; the b=5 cases can involve many more full core refactorizations. Bayer b250 timings do not calibrate this sweep. |
| §5.5, MAWI large-scale comparison | Six counts × three methods × one call =18calls | Defer. No download or run performed. The published paper reports competitor runs terminated after12h, not a guarantee of completion in12h and not a new local cutoff. Host memory constraints dominate feasibility. |

A numerical total for every paper section would be unsupported: only c-67 and two Bayer counts have measured local full-case durations. Time to reconcile unresolved source settings, transfer datasets, obtain the paper's MATLAB release, and prepare report/slides is also not calibrated by solver timings.

## Why wall time is much larger than construction time

The author tables time only the constructor. `decomp_test.m` then evaluates full left/right projection errors and CUR error outside that timer. For square dimension n and count r, the two projection audits alone contain approximately4*n²*r dense-product arithmetic operations, plus sparse products and norms. Blocking limits temporary storage but retains this arithmetic. Accordingly, the c-67 constructor medians of10.46s (IterativeCUR),14.86s (s-LUPP), and101.64s (SVDSketch) do not predict the complete155min batch duration by themselves.

CPU seconds are summed over threads and are not elapsed wall seconds. Eight computational threads are requested by the original script. Windows MATLAB R2023b Update6 was used locally; the paper reports R2025a. The installed SVDSketch resets a local seed on every call, so repeated calls measure timing variation for one random realization. Performance on another host depends on its CPU, memory bandwidth, MATLAB release, BLAS, available memory and competing workloads; neither core count nor advertised frequency supplies a reliable conversion factor.

## Memory and large-case limits

The local Windows host has about31.71GiB total RAM; free RAM varied during the run. A single30,000-square double input needs6.71GiB before factors and workspaces, so dense-case duration depends strongly on memory availability.

MAWI has18,571,154 rows/columns and38,040,320 nonzeros. Its sparse input is comparatively small, but at the paper's b50 the original IterativeCUR S and SA arrays require7.61GiB each, before the right sketch and residual workspaces. For s-LUPP, one rank900 dense sketch requires124.53GiB and one rank3600 sketch498.12GiB; at least the random sketch and product are needed. The paper's2TB host is material to that comparison. No numerical duration for reproducing MAWI on a smaller host is justified.

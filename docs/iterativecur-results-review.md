# Review of the paired IterativeCUR study

Source: `results/iterativecur/paired/runs.jsonl` and `scripts/run_iterative_cur_study.py`, reviewed 2026-11-30. No methods, baselines or recorded outcomes changed.

## Unit of analysis

The file contains 1,920 timed runs: three methods on 320 paired stochastic configurations, each timed twice. A configuration is `(family,n,data_seed,block_size,tolerance,seed)`. Collapse the repeats by arithmetic-mean time. Both repeats have identical status, selected rank and exact error for every configuration. Thus there are 320 accuracy observations per method, not 640 independent accuracy trials. Different block sizes and tolerances also share underlying matrices/seeds; the aggregate is a description of this grid, not an independent-sample probability estimate.

The executed runner uses n=256/512, b=8/16, tolerances 1e-2/1e-4, two input seeds, five sketch seeds and one BLAS thread. Controlled inputs are rectangular n by 3n/2; Gaussian kernels are square. These are the runner's original-pilot spectral definitions, not the different square-matrix definitions elsewhere in the initial plan. Matrix generation is outside method time. Methods are sequential, with rotated order and reversed second repeat. All unsuccessful doubling trials are charged. Exact Frobenius validation occurs after return and is timed separately.

## Accuracy outcomes after collapsing repeats

| Method | Target met / 320 | False stops | Maximum exact error / target |
|---|---:|---:|---:|
| Recycled IterativeCUR | 283 | 37 | 1.5131 |
| Fresh-sketch control | 302 | 18 | 1.2624 |
| Rank-doubling sketched-LUPP CUR | 320 | 0 | 0.8916 |

No numerical breakdown or exception appears. All failures are returns that passed the internal estimate but failed the exact error target.

| Family | Recycled hits / 80 | Fresh hits / 80 | Doubling hits / 80 |
|---|---:|---:|---:|
| Spectral gap | 80 | 80 | 80 |
| Gradual decay | 71 | 78 | 80 |
| Gaussian, h=h0 | 76 | 77 | 80 |
| Gaussian, h=0.35h0 | 56 | 67 | 80 |

Most false stops occur with b=8 and tolerance 1e-2: 22 recycled and 13 fresh. Fresh sketches do not remove the problem: each current sketch still influences selection and its own stopping test. The lower observed fresh failure count alone does not isolate recycling as the cause; the selection paths also change.

## Runtime comparisons at matched verified accuracy

Ratios below are `other method / recycled`, using the mean of each method's two timing repeats, and including only configurations where both returned approximations pass exact validation. Values above 1 favor recycling. Failure counts above must accompany any timing plot.

| Comparator | Matched pairs | Recycled faster in algorithm time | Median algorithm-time ratio | Median ratio including exact audit |
|---|---:|---:|---:|---:|
| Fresh | 274 | 220 | 1.184 | 1.143 |
| Doubling | 283 | 169 | 1.144 | 1.110 |

The overall geometric-mean algorithm-time ratios are 1.208 against fresh and 1.050 against doubling. Family-level differences are more informative than the small aggregate advantage:

| Family | Pairs with fresh | Median fresh/recycled | Pairs with doubling | Median doubling/recycled |
|---|---:|---:|---:|---:|
| Spectral gap | 80 | 1.263 | 80 | 1.357 |
| Gradual decay | 69 | 1.091 | 71 | 0.595 |
| Gaussian, h=h0 | 73 | 1.317 | 76 | 1.345 |
| Gaussian, h=0.35h0 | 52 | 1.148 | 56 | 0.976 |

Doubling is faster on gradual decay; recycling is approximately tied with it on the smaller-bandwidth kernel. The measured results do not support a universal speed advantage. Conditional timing comparisons also exclude failed recycled returns and therefore do not measure an unconditional time to obtain an accurate answer. Doubling's 320/320 verified returns must remain visible.

## Mechanism supported by these measurements

Recycling performs one full-matrix sketch. The fresh control has median 4 sketch products on the gap and h=h0 cases, 26.5 on gradual decay and 16.5 on h=0.35h0. Counts alone omit widths, particularly for doubling; its recorded `sketch_widths` are needed for work comparisons.

On gradual decay, the median per-configuration fraction of recycled algorithm time spent in core construction is 77.6%, versus 0.83% for its initial sketch. On the smaller-bandwidth kernel these fractions are 63.4% and 2.07%. The implementation recomputes the QR-based cross pseudoinverse at every block. The paper explicitly discusses the accumulated cost of this choice (§3.4). These timings explain why saving sketch products need not make this implementation faster than rank doubling. They do not demonstrate the performance of an incrementally maintained core, nor establish that the paper's general speed claims fail.

## Coherent interpretation and theory-supported improvement

The data support a paper-study story: a fixed small sketch can guide construction of growing CUR factors, saving repeated sketch products; however, economical selection and reliable stopping are separate requirements. The fresh control and the fixed doubling baseline distinguish these issues. The result is more informative than a blanket acceleration claim because it exposes both the regime where sketch savings matter and the regime where repeated core construction dominates.

The observed false stops motivate testing the paper's §3.3 independent-monitor rule: reserve Gaussian vectors that never guide selection, use the exact matrix norm in the denominator, and apply a threshold accounting for repeated tests. This is an implementation of a paper-supported stopping variant, not a new algorithmic contribution. Its cost and retained-rank increase belong in the comparison. A finite-horizon union argument needs a selection path independent of the monitor and a valid bound on the number of candidate tests; small final blocks make min(m,n) a safe horizon. The current paired data do not establish that this variant improves reliability or runtime; those require its separate recorded study.

No change to the doubling baseline or retroactive repair of a false stop is justified. No new method is needed to interpret this study. These small dimensions provide measured stopping and cost evidence; larger completed runs are needed for a scaling claim. The central question and expected mechanisms come from the paper, so this should be described as reproduction and investigation rather than a previously unanswered research problem.

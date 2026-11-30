# IterativeCUR scaling results and figure definitions

Source: `results/iterativecur/scaling/runs.jsonl`; 288 completed timed runs, 144 distinct configurations, 48 per method. Each configuration has two timing repeats. Original stopping rules; b=32, tolerance1e-3; n=1024,2048,4096,8192; three sketch seeds and one data seed.

## Figure interpretation

Both figures show actual construction seconds on a common logarithmic vertical scale. For each seed, average its two timing repeats first. Filled connected points show the median among seeds that met the exact target; vertical bars span those successful seed averages. Hollow markers show each failed seed average, offset horizontally by at most0.075 of a size step solely to separate coincident markers. A labeled 1/3 or2/3 indicates the number of successful seeds; every other method/size point has3/3. No confidence intervals are claimed. Failed returns are not connected into successful time-to-accuracy curves.

Medians based on different successful seed subsets are descriptive, not paired speedup estimates. Matched-seed comparisons below require both methods to have met the target. Exact validation time is excluded from the plotted construction time; the separate verified-total comparison includes it. Matrix generation is excluded from both.

For the controlled families n is the row count and the matrix has3n/2 columns; Gaussian matrices are n×n. These are distinct families, not identical workloads.

## All completed measurements

| Family | n | Method | Target met | Median successful construction (s) | Failed construction times (s) |
|---|---:|---|---:|---:|---|
| gap | 1024 | recycled | 3/3 | 0.0149204 | — |
| gap | 1024 | fresh | 3/3 | 0.0188102 | — |
| gap | 1024 | doubling | 3/3 | 0.0258792 | — |
| gap | 2048 | recycled | 3/3 | 0.0318466 | — |
| gap | 2048 | fresh | 3/3 | 0.0594905 | — |
| gap | 2048 | doubling | 3/3 | 0.0613344 | — |
| gap | 4096 | recycled | 3/3 | 0.110522 | — |
| gap | 4096 | fresh | 3/3 | 0.169212 | — |
| gap | 4096 | doubling | 3/3 | 0.229858 | — |
| gap | 8192 | recycled | 3/3 | 0.401026 | — |
| gap | 8192 | fresh | 3/3 | 0.639404 | — |
| gap | 8192 | doubling | 3/3 | 0.807555 | — |
| decay | 1024 | recycled | 3/3 | 0.193486 | — |
| decay | 1024 | fresh | 3/3 | 0.26762 | — |
| decay | 1024 | doubling | 3/3 | 0.265119 | — |
| decay | 2048 | recycled | 3/3 | 0.440829 | — |
| decay | 2048 | fresh | 3/3 | 0.585361 | — |
| decay | 2048 | doubling | 3/3 | 0.683418 | — |
| decay | 4096 | recycled | 3/3 | 0.809294 | — |
| decay | 4096 | fresh | 3/3 | 1.53896 | — |
| decay | 4096 | doubling | 3/3 | 2.10175 | — |
| decay | 8192 | recycled | 1/3 | 1.88999 | 1.47585, 1.46884 |
| decay | 8192 | fresh | 2/3 | 4.43639 | 4.10877 |
| decay | 8192 | doubling | 3/3 | 6.83248 | — |
| kernel_h1 | 1024 | recycled | 3/3 | 0.01041 | — |
| kernel_h1 | 1024 | fresh | 3/3 | 0.0220354 | — |
| kernel_h1 | 1024 | doubling | 3/3 | 0.0200919 | — |
| kernel_h1 | 2048 | recycled | 3/3 | 0.0264965 | — |
| kernel_h1 | 2048 | fresh | 3/3 | 0.0389596 | — |
| kernel_h1 | 2048 | doubling | 3/3 | 0.0471173 | — |
| kernel_h1 | 4096 | recycled | 3/3 | 0.0814838 | — |
| kernel_h1 | 4096 | fresh | 3/3 | 0.117877 | — |
| kernel_h1 | 4096 | doubling | 3/3 | 0.158975 | — |
| kernel_h1 | 8192 | recycled | 3/3 | 0.319138 | — |
| kernel_h1 | 8192 | fresh | 2/3 | 0.528151 | 0.453544 |
| kernel_h1 | 8192 | doubling | 3/3 | 0.569723 | — |
| kernel_h035 | 1024 | recycled | 3/3 | 0.0756332 | — |
| kernel_h035 | 1024 | fresh | 3/3 | 0.108662 | — |
| kernel_h035 | 1024 | doubling | 3/3 | 0.213171 | — |
| kernel_h035 | 2048 | recycled | 3/3 | 0.246273 | — |
| kernel_h035 | 2048 | fresh | 3/3 | 0.344948 | — |
| kernel_h035 | 2048 | doubling | 3/3 | 0.515839 | — |
| kernel_h035 | 4096 | recycled | 3/3 | 0.785935 | — |
| kernel_h035 | 4096 | fresh | 3/3 | 1.15714 | — |
| kernel_h035 | 4096 | doubling | 3/3 | 1.50577 | — |
| kernel_h035 | 8192 | recycled | 1/3 | 1.91823 | 1.89243, 1.86747 |
| kernel_h035 | 8192 | fresh | 3/3 | 4.52922 | — |
| kernel_h035 | 8192 | doubling | 3/3 | 10.6932 | — |

## Matched comparisons at n=8192

Ratios are the baseline mean divided by the recycled mean over the same successful seed set, after averaging timing repeats. They are not averages of individual speedups. A small eligible count limits the comparison.

| Family | Baseline | Matched seeds | Construction ratio | Including exact validation |
|---|---|---:|---:|---:|
| gap | fresh | 3/3 | 1.545× | 1.216× |
| gap | doubling | 3/3 | 1.942× | 1.365× |
| decay | fresh | 0/3 | — | — |
| decay | doubling | 1/3 | 3.452× | 2.175× |
| kernel_h1 | fresh | 2/3 | 1.710× | 1.300× |
| kernel_h1 | doubling | 3/3 | 2.432× | 1.554× |
| kernel_h035 | fresh | 1/3 | 2.134× | 1.551× |
| kernel_h035 | doubling | 1/3 | 5.471× | 3.687× |

## Findings and presentation use

- Recycled sketch meets44/48 targets, fresh sketch46/48, and rank doubling48/48. The four and two misses respectively are distinct configurations, not eight and four independent failures from timing repeats.
- Every target was met through n=4096. At n=8192, recycled sketch misses2/3 gradual-decay and2/3 h=0.35h0 cases; fresh sketch misses1/3 gradual-decay and1/3 h=h0 cases.
- For gradual decay at8192, recycled and fresh have no mutually successful seed. A paired speedup there cannot be reported. Recycled versus doubling has only one successful matched seed.
- The kernel-only slide preserves both bandwidths and all four sizes. The report figure preserves all four families. Conditional successful timings must not become an unconditional claim that recycling is faster at the requested accuracy.

Suggested caption: Original stopping rules; b=32, requested relative Frobenius error1e-3. Construction times average two repeats per seed. Filled points and ranges summarize the seeds passing exact post-run validation; hollow points show inaccurate returns. Three seeds per case; labels mark reduced successful counts. Logarithmic time axis. Exact validation time is measured separately.

No solver or original figure was changed. Plot generation performs no matrix solves or experiments.

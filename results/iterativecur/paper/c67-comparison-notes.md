# c-67 interpretation

The three author methods completed ten calls each in the original Section 5.1 c-67 configuration. All returned count 1500 and met relative Frobenius tolerance 0.01. Median construction times are 101.6356608 s (SVDSketch), 14.8570378 s (s-LUPP), and 10.46006765 s (IterativeCUR). Raw rows and hashes are in c67-comparison.json.

Installed MATLAB R2023b svdsketch.m lines 94–95 create a local Threefry stream with seed zero on every call, and line 113 draws from that stream. Thus its ten calls repeat one randomized realization; they measure timing variability rather than independent sketch variability. The CUR routines draw from the advancing global stream.

s-LUPP uses the count from the first SVDSketch call. Construction timing excludes the original full error evaluations. Ratios of median times are not paired-trial ratios. These observations concern this matrix and local MATLAB release/hardware. They do not establish that count 1500 is necessary or provide evidence for either candidate algorithm.

## Residual-objective row-selection candidate

Independently checked all ten raw candidate rows and recomputed the summary. The raw CSV SHA256 is `4c6a1665f0ac2853f9739b6ab2c976346625633d93068ec1fea43490607f972f`, matching `c67-comparison.json`; the three baseline CSV hashes also match.

All ten candidate outputs select 1,500 rows and columns and meet tolerance0.01. Median construction time is408.37493345s, with range403.3162091–419.263962s. Median relative Frobenius error is0.0004665496859339835, with range0.000465790525982824–0.000466875547833510.

Compared with original IterativeCUR, the candidate retains the same selected count and takes39.0413times the median construction time (408.375s versus10.460s). Its median time is also27.4870times s-LUPP and4.0180times SVDSketch. These are ratios of method medians from separate sequential batches, not paired-trial ratios. All include complete construction work and exclude the original postconstruction error audits.

The candidate median error is lower than original IterativeCUR by1.20137e-7 in absolute relative-error units, or0.02574% of the baseline median error. Their observed error ranges overlap, and their random realizations are not paired. This small difference does not establish a systematic accuracy improvement. On this published c-67 setting, the candidate saves no selected rows or columns and adds substantial construction cost; the measurements show no useful advantage for this row-selection rule. They do not evaluate the separate joint-replacement candidate.

## Final-output error decomposition from existing evaluations

The author harness computes `[Ql,~]=qr(C,'econ')`, then `left_accuracy=BigNormLeft(A,Ql)/norm(A,'fro')` (`decomp_test.m:32–33`). `BigNormLeft.m:12,16` explicitly evaluates the blocked residual `A-Ql*(Ql'*A)`. Thus, with P=Ql*Ql', it measures ||(I-P)A||F/||A||F. For an orthonormal basis of the selected column space and a cross approximation Ahat=CW^{-1}R, the orthogonal decomposition is

    ||A-Ahat||F² = ||(I-P)A||F² + ||PA-Ahat||F².

The first term is the least-squares error floor for the fixed columns; the second is the extra error of the cross interpolation within their span. This identity follows because (I-P)A is orthogonal to the columns of PA-Ahat. The reported interpretation uses the computed QR basis and floating-point residual evaluations; it is not an interval-certified bound. If C is rank deficient, untruncated economy QR can span additional directions, in which case its projection error is a lower bound on the actual fixed-column floor.

Recomputing `1-(left_accuracy/overall_accuracy)^2` separately for every existing output gives:

| Method | Median interpolation fraction of squared residual | Minimum | Maximum |
|---|---:|---:|---:|
| Original IterativeCUR | 0.006950285691 | 0.006923419211 | 0.007115983974 |
| Row-selection candidate | 0.004653474116 | 0.004608903091 | 0.005521459456 |

At the original method's final selected count1500, the measured column-space projection floor accounts for at least99.2884% of the squared residual in each run. Consequently even eliminating the entire interpolation term while retaining those final columns would reduce that output's Frobenius error by at most about0.357%. The candidate's smaller interpolation fraction therefore operates on an already small part of the final residual; it does not offset its observed39-fold construction-time increase.

These measurements concern the returned rank1500 only. They do not reveal the decomposition at rank1250 or whether a different row rule could cross the stopping threshold earlier. Row selection also changes subsequent residuals and column choices, so the candidate and original outputs are not evaluations of two row rules on one fixed column set. No earlier-rank or shared-column conclusion is inferred from this table. No additional solver calls were performed.

## Joint-replacement candidate

Independently checked the ten-row `c67-joint-candidate/build/author/src/csvs/joint_replacement_c-67_57975_250_0_0.csv` against the refreshed comparison summary. Its SHA256 is `332c684cf6b820ef76aec6478b3e269735ee7bfd3cf08795476cda1b4ec3d0a1`; all five methods' CSV hashes match the summary.

All ten joint-replacement outputs select1,500 rows and columns and meet tolerance0.01. Median construction time is211.1113202s, with range206.4832685–234.7474979s. Median relative Frobenius error is0.0004661853237106355, with range0.000465609152514382–0.000466491141812141. The recomputed medians agree with `c67-comparison.json`.

The median construction time is20.1826times original IterativeCUR,14.2095times s-LUPP and2.07714times SVDSketch. Its median error is0.10382% lower than original IterativeCUR, with overlapping observed error ranges; these are separate method batches rather than paired random realizations. The joint candidate is faster than the row-selection candidate (211.111s versus408.375s), but both are substantially slower than the original methods.

On c-67, joint replacement produces a small observed reduction in final approximation error, saves no selected rows or columns, and adds substantial construction cost. The measured result does not support a useful accuracy-cost improvement over original IterativeCUR on this setting. The CSV records final counts and errors, not accepted-exchange counts or intermediate-rank errors, so these outputs alone do not establish which replacement decisions caused the error difference or what happened at rank1250. Construction times exclude the unchanged author error evaluations. No additional experiments were performed for this analysis.

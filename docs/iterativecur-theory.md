# Gaussian calibration for independently validated IterativeCUR

Date: 2026-11-30. Status: **PROVABLE AS STATED under the assumptions below**. This note proposes one optional refinement of the existing independent-validation stopping rule. It does not modify the solver, runner, baselines, or source-hashed experiments.

## Recommendation

Use the unrelaxed Gaussian Chernoff bound to calibrate the independent stopping threshold. It gives a strictly larger acceptance threshold than the current quadratic bound, with the same monitor size and the same bound on the probability of any false stop. The change is mathematical calibration, not a change to CUR selection or factor construction. It is worth a separate, versioned comparison if conservative stopping adds blocks in the current results. No runtime improvement is established by this derivation.

## Existing method and attribution

Pritchard, Park, Nakatsukasa, and Martinsson, [IterativeCUR, v2](https://arxiv.org/abs/2509.21963v2), §3.3, separates Gaussian test vectors from selection, uses the exact input Frobenius norm as denominator, and discusses allocation of failure probability over repeated tests. Its Theorem 3.2 cites Gratton and Titley-Péloquin, [Improved Bounds for Small-Sample Estimation](https://doi.org/10.1137/17M1137541), 2018. The current implementation `src/nystrom_project/iterative_cur_validated.py` uses that independent-monitor construction with a finite union bound.

The derivation below applies classical Gaussian quadratic-form / Chernoff analysis. Gaussian trace estimation and its moment-generating-function proofs precede IterativeCUR; see Roosta-Khorasani and Ascher, [Improved bounds on sample size for implicit matrix trace estimators](https://arxiv.org/html/1308.2475), §3.1. Here the PSD matrix whose trace is estimated is E E^T. We provide a self-contained derivation rather than attribute an unverified exact equation to those sources. This is an optional calibration refinement of our implementation; no claim of a new concentration inequality or a new CUR algorithm is made. The 2018 primary publication metadata and the theorem as reproduced in IterativeCUR were verified; the 2018 full text was not accessible in this check.

## Setting

Let A be a fixed, nonzero real m-by-n matrix. Let E_i = A - C_i U_i R_i be the residual of the i-th candidate on a selection path. All candidate construction, including choices after failed checks, must be independent of the monitor H. Selection may use its own randomized sketch G and may depend on A and earlier CUR factors.

Let H have w independent rows and independent entries N(0,1/w), with w a positive integer. Cache HA and evaluate

    z_i = ||HA - (H C_i) U_i R_i||_F / ||A||_F.

The mathematical analysis uses exact arithmetic, so the numerator equals ||H E_i||_F. The same H is reused at all checks. Let T >= 1 be a deterministic upper bound on the number of checks, epsilon > 0 the requested relative error, and delta in (0,1) the total false-stop probability budget. Set L = log(T/delta).

In the current solver, each checked update appends at least one distinct row and one distinct column. It performs no initial monitor check and exits on empty additions. Therefore T = min(m,n) is safe even when rank deficiency shortens a block. Repeated same-rank checks or an initial extra check would require a revised bound. Reaching a rank limit without acceptance is not a certified success.

## Lemma: a lower-tail bound without the quadratic relaxation

For any fixed E != 0 independent of H and any q in (0,1),

    Pr{ ||HE||_F^2 / ||E||_F^2 <= q }
        <= exp[ -(w/2) (q - 1 - log q) ].                 (1)

Proof. Write the nonzero singular values of E as sigma_j and define

    p_j = sigma_j^2 / ||E||_F^2,  p_j >= 0,  sum_j p_j = 1.

Rotational invariance of independent Gaussian rows gives

    Z := ||HE||_F^2 / ||E||_F^2
       = (1/w) sum_{a=1}^w sum_j p_j g_{aj}^2,

with independent standard Gaussian g_{aj}. For t > 0,

    E exp(-t w Z) = product_j (1 + 2t p_j)^(-w/2).

The product of the positive factors is at least 1 + 2t sum_j p_j = 1 + 2t, because all higher-order terms are nonnegative. Hence

    E exp(-t w Z) <= (1 + 2t)^(-w/2).

Markov's inequality yields

    Pr{Z <= q} <= exp(t w q) (1 + 2t)^(-w/2).

For q in (0,1), the minimizing value is t = (1/q - 1)/2 > 0. Substitution proves (1). The product inequality is exact for rank-one E; the probability bound still uses Chernoff/Markov and is not an exact chi-square quantile. No stochastic dominance of weighted chi-squares is assumed. End proof.

## Proposition: a stopping rule with total false-stop probability at most delta

Let q_* be the unique root in (0,1) of

    q_* - 1 - log(q_*) = 2L/w.                         (2)

Accept a candidate only when

    z_i <= epsilon sqrt(q_*).                         (3)

Then

    Pr{some accepted candidate has ||E_i||_F / ||A||_F > epsilon}
        <= delta.                                     (4)

Proof. The function f(q)=q-1-log q is continuous, strictly decreasing on (0,1), tends to infinity as q tends to zero, and tends to zero as q tends to one. Thus (2) has a unique root for every w >= 1.

Condition on all randomness used to construct the selection path. Define the counterfactual path that continues even if a monitor check would have accepted. By assumption this entire candidate sequence is independent of H. For each candidate whose true relative error exceeds epsilon, acceptance in (3) implies

    ||HE_i||_F^2 / ||E_i||_F^2 < q_*.

By (1), its false-acceptance probability is at most exp(-L)=delta/T. A union bound over at most T candidates gives (4); averaging over selection randomness preserves the bound. The actually stopped run is a prefix of this counterfactual path. Independence between different checks is not required. In particular, the proof does not assert a per-check probability bound conditional on previous failed monitor checks, which would change the conditional distribution of H. End proof.

## Strict improvement over the current calibration

The current threshold multiplier is

    c_old = sqrt(1 - 2 sqrt(L/w)),

requiring w > 4L. Its squared threshold q_old satisfies

    w(1-q_old)^2/4 = L.

For 0 < q < 1, write u=1-q. The convergent logarithm expansion gives

    q - 1 - log q = u^2/2 + u^3/3 + u^4/4 + ... > u^2/2.

Consequently the exponent in (1) is strictly larger than the quadratic exponent used by the current rule. At q_old, f(q_old)>2L/w. Since f is strictly decreasing, the root q_* exceeds q_old. Thus

    c_old < sqrt(q_*) < 1.

The new threshold remains below the nominal tolerance but requires less over-approximation. It also exists when w <= 4L, although it can then be so small that it is impractical. This observation does not justify reducing w without examining the resulting costs.

Illustrative scalar calculations, not solver experiments, for w=128 and delta=0.05:

| T | Current multiplier | Chernoff multiplier | Relative increase |
|---:|---:|---:|---:|
| 256 | 0.695250 | 0.753817 | 8.42% |
| 512 | 0.680307 | 0.744569 | 9.45% |
| 1024 | 0.665599 | 0.735706 | 10.53% |
| 8192 | 0.622461 | 0.711060 | 14.23% |

Values were computed by scalar root finding on (2), independently of any experimental run. A future implementation can use a bracketed scalar solve before the matrix work. To preserve the inequality under numerical root finding, use the lower endpoint q of a bracket satisfying f(q) >= 2L/w; rounding the threshold upward is not justified by the proof.

## What this improvement does and does not establish

On an identical candidate path with identical monitor values, the first crossing of the larger threshold occurs no later than the old crossing, if the latter occurs. Thus the revised rule cannot require more checked candidates along that shared path. It need not save a block: a large drop in error can cross both thresholds at once. The proof does not assert monotonicity of CUR error, identical output accuracy, or a deterministic no-false-stop property. Both rules control the probability of a false stop, and the larger threshold can accept candidates that the older rule rejected.

The monitor setup and update costs, number of monitor vectors, factorization, selection rules, and baseline algorithms remain the same. The finite-horizon union bound is also unchanged. This refinement does not solve possible large monitoring costs or remove all conservatism, but it isolates one identifiable relaxation in the existing guarantee.

The guarantee assumes the monitor never influences selection, retries, block sizes, or factor repairs. Finite-precision cancellation in HA-(HC)UR, overflow, and inaccurate norm evaluation are outside (1)–(4). Keep the direct final residual audit when comparing implementations. Sparse input should be in canonical form so that the stored-entry norm equals the Frobenius norm of the represented matrix.

Recommendation: retain this as one theoretically supported refinement for a separate experiment. Compare it to the current adjusted monitor with the same A, selection and monitor seeds, w, T and delta. The useful outcomes are blocks/rank saved, achieved true error and complete runtime; empirical absence of false stops in a small sample is not a proof of the stated risk bound. Do not replace the faithful paper reproduction or strengthen the baseline algorithms. Running campaigns and their source hashes remain untouched.

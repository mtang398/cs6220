# Independent review of IterativeCUR stopping calibration

Reviewed2026-11-30. Scope: `iterativecur-theory.md` and the current `src/nystrom_project/iterative_cur_validated.py`. Read-only mathematical and implementation-assumption audit; no solver, baseline, or theory edits.

Review independence: same-family, separate from the proof author. Acceptance status: provisional. The proof-checker skill was read; the team has four occupied agent slots, so this review does not claim the skill's additional fresh GPT-5.6-Sol review or cross-family semantic acceptance. The requested concise audit is recorded here rather than generating unrelated report artifacts.

## Finding

No fatal or critical mathematical defect was found in the stated exact-arithmetic result. The Gaussian product inequality, counterfactual-path union bound, strict threshold ordering, and first-crossing comparison have the correct directions and assumptions. The result supports a separately versioned calibration experiment. It does not establish faster elapsed time or guarantee that every finite-precision output meets tolerance.

The opening phrase “PROVABLE AS STATED” should be replaced by a description such as “Exact-arithmetic derivation; independently reviewed.” It expresses acceptance more strongly than this provisional review establishes and is unnecessary to the mathematical presentation.

## Proof obligations

| Obligation | Independent check |
|---|---|
| Gaussian quadratic form | For fixed nonzero E, orthogonal invariance gives independent standard normal coordinates and `Z=(1/w) Σ_a Σ_j p_j g_aj²`, with finite nonnegative weights summing to1. Dimensions and `1/sqrt(w)` normalization agree with the code. |
| Laplace transform | Independence gives `E exp(-twZ)=Π_j(1+2tp_j)^(-w/2)` for t>0. There are finitely many factors; no unproved exchange of a limit or integral is used. |
| Product inequality | Expanding the finite product yields `Π_j(1+2tp_j) >= 1+2t`. Raising positive quantities to the negative exponent reverses the direction as required. Rank-one equality concerns the transform bound, not the final probability. |
| Chernoff minimization | Markov applies to `exp(-twZ)`. Differentiating the exponent gives `t=(1/q−1)/2>0`; substitution produces `−(w/2)(q−1−log q)`. |
| Root existence | The derivative of `q−1−log q` is `1−1/q<0` on(0,1), with endpoint limits infinity and0. The positive right-hand side therefore gives exactly one root. |
| False-acceptance implication | If `||E_i||/||A||>ε`, then `z_i<=ε sqrt(q*)` implies `||HE_i||²/||E_i||²<q*`. A non-strict tail bound therefore suffices. Zero residual candidates cannot be false accepts and need no division by their norm. |
| Reused-monitor union bound | Conditional on A and all selection randomness, extend the algorithm without monitor termination. The candidate path is H-independent by hypothesis. Apply the fixed-residual bound to each candidate, then union bound over at most T. No independence between tests or conditional bound after previous failed tests is needed. Integrating the conditional bound preserves delta. |
| Larger threshold | For `u=1−q` in(0,1), `−u−log(1−u)>u²/2`. At q_old the new exponent exceeds L; monotonic decrease of f therefore places q* strictly above q_old. Valid comparison requires w>4L. |
| First-crossing order | The old acceptance set is contained in the new one at every index of the same path. Thus a first old crossing implies a new crossing no later, even when monitor values oscillate. No monotonicity of true CUR error is needed. This is an iteration-count statement, not a wall-time ordering. |

Dependency chain: Gaussian invariance → transform/product inequality → lower-tail bound → H-independent finite candidate path → union bound. Threshold ordering uses the same tail exponent and a scalar log inequality. The stopping-path comparison uses only pointwise threshold ordering. No circular dependencies were found.

## Match to the inspected implementation

- H is drawn with entries scaled by `1/sqrt(monitor_rows)`; its product with A is cached. The denominator is the direct Frobenius norm for dense arrays.
- Column and row selection, block shortening, core least-squares computation, and selection residual update do not read H or its error estimate. H controls termination only. Continuing those computations after an acceptance defines the required counterfactual path.
- Each checked update appends at least one previously unselected column and row. Empty additions terminate before monitoring. Thus the number of checks is bounded by `min(m,n)`, including shortened blocks. The code has no initial extra monitor check.
- Selection and monitor use distinct pseudorandom streams. As with the paper's randomized model, mathematical independence is an idealization of these random draws; the proof does not certify a deterministic finite PRNG seed.
- Numerical non-finiteness can terminate a run without success. This does not create a false-acceptance event. Rank-limit and breakdown statuses must continue to be excluded from successful certified returns.
- The current solver implements only the old quadratic calibration. The Chernoff-root rule has not been validated as executable code in this audit. Its root-finding, recorded horizon, seed sharing, and returned status require inspection after implementation.

## Scope conditions worth keeping explicit

1. **Monitor feedback:** Changing block size, selection, retries, or factor repair based on H would invalidate this proof. Merely terminating on H does not. The current source respects this distinction.
2. **Sparse norm:** For sparse matrices, the code computes the norm of stored data. Duplicate entries can make this differ from the represented matrix norm. The theorem already requires canonical sparse representation; the solver does not enforce it. Dense current experiments satisfy the condition. Before claiming sparse coverage, canonicalize duplicates or validate canonical input explicitly.
3. **Numerical guarantee:** A mathematical lower endpoint of the root bracket is conservative. A floating-point test of `f(q)>=2L/w` alone is not an interval-arithmetic proof of that inequality. Preserve the exact-arithmetic scope, choose a conservative root approximation, and retain the final direct residual audit. Do not advertise a machine-certified probability bound from ordinary root finding.
4. **Comparison:** Earlier stopping can change returned rank and true error. Both rules' risk bounds remain valid; their outputs need not coincide. A saved block is possible, not assured.

## Counterexample attempts and scalar verification

- Rank-one E reduces Z to `chi_square(w)/w`: the transform bound is attained, but Chernoff remains an upper bound. No contradiction.
- Many equal singular values increase the product and reduce its inverse power, confirming the required inequality direction.
- E=0 is excluded from the lemma and harmless for the stopping proposition; A=0 is explicitly excluded and separately handled by the code.
- Limits q→0 and q→1 give the stated existence and ordering. At w<=4L the old real positive threshold is unavailable, while the new root still exists; no old/new comparison is asserted there.
- A nonmonotone monitor sequence still satisfies the first-crossing order because threshold acceptance sets are nested.
- H-dependent selection can choose a residual in H's null space and force an inaccurate zero monitor. This is a genuine failure outside the stated H-independence assumption and confirms why that assumption matters.

Independently recomputed all four scalar examples using bracketed root finding. The table rounds correctly: new multipliers0.753816692,0.744569301,0.735706119,0.711059579 at T256,512,1024,8192 respectively; old multipliers and percentage increases also match.

Input SHA256:

- `iterativecur-theory.md`: `b02bef04ae3647933427f7ed0aaa83adad122b5c0eaaa704914943a40fffb931`
- `src/nystrom_project/iterative_cur_validated.py`: `2d649d364b0cb1faadbb926d8c0b646bf3ec6ac06b07bf5f60f2e9955b26156a`

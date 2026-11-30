# IterativeCUR: seven-minute presentation story

Current rendered deck: eight slides. All pilot, paired, stopping, scaling and calibration studies are complete. The final order is application → CUR → recycled residual → bandwidth → size scaling → stopping errors → independent validation → measured answer and sharper threshold. The detailed original page sketches below document content development; the LaTeX source is authoritative. Presentation allocation: 45, 50, 60, 40, 60, 45, 65, 45 seconds, totaling 410 seconds plus 10 seconds for transitions.

## Central question

**How can we compress a large matrix to a chosen accuracy without knowing its required rank?**

A similarity matrix is the opening application: many samples create many pairwise similarities, but repeated structure can allow a smaller representation. The audience first sees what compression preserves and what CUR stores. IterativeCUR then supplies the mechanism: add rows and columns using the residual of one small recycled sketch. Our experiments ask both whether the returned approximation meets the requested accuracy and how construction time grows with matrix size.

The question is useful independently of whether one implementation wins. The audience should leave knowing how the approximation grows, why stopping deserves a separate check, and what the measured size-dependent comparison says. Runtime accounting supports that answer; it is not the opening motivation.

## Slide1 — Compress the matrix to the accuracy we need

**One claim:** We can specify an acceptable matrix error before we know how many independent directions are needed.

**Visible content:** A small sample-point drawing connected to an actual similarity-matrix heatmap, followed by its visibly smaller factor representation. Define `A` as pairwise similarities. Beneath the visual, show only `||A−Â||_F / ||A||_F ≤ ε` and “ε: requested error; rank r: number of independent directions.” The norm measures the combined squared entry errors, rather than a linear-system residual. End with the title question in a short line: “How large must r be?”

**Visual:** Use an actual matrix with visible structure, not uniform colored rectangles. No solver, regression coefficients, diagonal shift, or PCG notation. CUR labels are introduced on the next slide. Avoid showing a fabricated achieved rank or compression ratio.

**Handoff:** A compact representation is needed before its size can be chosen.

**Time:**45s.

## Slide2 — CUR represents a matrix using selected rows and columns

**One claim:** CUR stores actual matrix samples and a small coupling matrix.

**Visible content:** `Â=C W† R`, with `C=A[:,J]`, `R=A[I,:]`, and `W=A[I,J]` identified directly on the figure. Explain the dagger in the small formula legend as pseudoinverse. A selection of r rows and r columns gives approximation rank at most r. For a rectangular `p×q` matrix, use dimensions on factors rather than introducing m as both a matrix dimension and a rank parameter.

**Visual:** One generous original-matrix heatmap with selected rows/columns highlighted, followed by actual C, W, R heatmaps at truthful relative dimensions. Keep one selection color throughout. The original project’s matrix figures provide a useful standard of detail and typography, but its Nyström and Schur figures describe different algorithms and must not be relabeled as CUR.

**Handoff:** The representation is clear; the next task is to find additional useful rows and columns without guessing r.

**Time:**50s.

## Slide3 — One small sketch guides successive additions

**One claim:** IterativeCUR adds blocks of rows and columns while reusing the initial matrix sketch.

**Visible content:** Define `b` as the rows and columns added per iteration; the selection sketch has about `1.1b` rows. Show the native equation `Y=GA` once, followed by `G(A−CUR)=Y−(GC)UR`. Define residual as “entries still unexplained.” Label a short three-step sequence: “select b columns → select b rows → update CUR.” End with the concise statement “The factors grow; the selection sketch stays the same size.”

**Visual:** One actual residual-sketch heatmap above a three-stage sequence of growing selected columns/rows. Use a small true demonstration, marking its actual rank after each step. This illustrates the algorithm; it is not a performance result. No theorem-bound panel or pseudocode listing. Mention coupled row selection through a visual arrow from the new residual columns to the row choice.

**Handoff:** How many additions are needed depends on the structure remaining in the matrix.

**Time:**65s.

## Slide4 — Similarity range changes the matrix structure

**One claim:** Changing the distance over which points remain similar changes what a low-rank approximation must capture.

**Visible content:** The Gaussian formula `A_ij=exp(−||x_i−x_j||²/(2h²))` and the sentence “Bandwidth h sets the distance over which similarity decreases.” Display `h=h0` and `h=0.35h0` on the same inputs. Define h0 as the reference median distance in a legible short caption. A brief experiment line states that controlled spectra and similarity matrices are tested; do not add a crowded four-family catalogue.

**Visual:** Preserve the approved bandwidth figure’s composition: similarity-versus-distance curve plus two actual heatmaps with one shared scale. The existing `story-bandwidth.pdf` is an explanatory asset that may be reused unchanged with its original128-point illustration identified. If current experimental matrices are substituted later, create a new IterativeCUR asset and preserve the original. Do not place runtime results on this slide or call the regimes “broad” and “narrow.”

**Handoff:** Rank adaptation needs a stopping rule that recognizes when the requested error has actually been reached.

**Time:**40s.

## Slide5 — The selection sketch can stop before the target is met

**One claim:** In the paired study, the internal stopping estimate sometimes accepts an approximation whose actual error exceeds ε.

**Visible content:** Show actual relative error divided by requested tolerance, so1 is the target. Explain the baseline names before their plotted labels: “Recycled: one selection sketch”; “Fresh: a new selection sketch each iteration”; “Rank doubling: rebuild at increasing trial ranks.” Use short labels and one common legend.

**Visual:** A compact distribution of final error/ε for the three methods, with a clearly marked1 line; separate distributions by method without overlapping clouds. Include measured exceedance counts in aligned labels, not another legend. The display should distinguish a slight exceedance from a large one; counts alone would hide severity. Do not add runtime to this figure.

**Available evidence:** `project/results/iterativecur/paired/summary.json` and `runs.jsonl`: 74/640 recycled,36/640 fresh,0/640 doubling timed runs missed tolerance. Timing repeats duplicate random realizations. With `repeat=0`, the independent matrix/algorithm configurations are37/320,18/320,0/320. Use the320 denominator on the slide and note two timing repeats separately. These are observed counts across specified cases, not a population failure-probability estimate. The pilot is not another independent dataset to pool into these counts.

**Handoff:** An error check using information separate from selection addresses the stopping question directly.

**Time:**55s.

## Slide6 — Use separate random information to check the error

**One claim:** An independent Gaussian sketch can evaluate the residual without being used to choose the rows and columns.

**Visible content:** One split diagram: `G: choose rows and columns`; `H: check approximation error`, with `H(A−CUR)` beneath the second branch. Distinguish the nominal independent check from the paper’s adjusted threshold if both are shown. Describe the latter as the paper’s stopping construction, not a new algorithm invented in this project.

**Visual:** Keep the schematic small and give the dominant area to the completed stopping study's actual error/ε distribution, using the same encoding as slide5. Display the observed target-miss counts alongside attained rank, only if needed to explain the consequence of a stricter stop. Do not overlay rank and error on one axis. A small aligned rank summary can replace prose when the distinction is important.

**Evidence dependency:** Stopping campaign is pending at the time of this plan. Fill its actual counts, rank changes and threshold settings only after examining the final records. If it still misses targets, show those cases; retain the mechanism explanation but do not title the slide as though all errors are certified. An adjusted probabilistic threshold requires the actual assumptions and repeated-testing allocation to be checked before stating a guarantee.

**Handoff:** Once accuracy is measured consistently, compare the time needed to construct the approximations as matrix size grows.

**Time:**60s.

## Slide7 — How does construction time grow with matrix size?

**One claim:** The scaling experiment measures the runtime consequence of sketch reuse at the requested approximation accuracy.

**Visible content:** Explain the comparison and common target in one line. The primary plot is actual elapsed time versus increasing matrix size, with every completed tested size retained. Name the method variant actually used: original stopping versus independent-check stopping must not be blended into one curve. Define whether the plotted time includes final exact validation in the caption; use an explicit “construction” label if it does not.

**Visual:** One dominant size-scaling plot. Use two panels only when there are two genuinely necessary matrix families and enough vertical space; do not add a table of all ranks, speedups, core times and memory. A narrow rank strip or small companion plot is justified only if differing attained ranks materially explain the runtime. Preserve the prior approved scaling figure’s restrained typography and spacing, not its solver data or conclusions.

**Evidence dependency:** Scaling study pending. No “faster” assertion until completed timings and exact errors are reconciled. A run missing the target cannot appear as a successful time-to-accuracy point. Include any such outcome visibly. Avoid a speedup-only plot that hides the actual completed times.

**Handoff:** The final answer combines the required approximation size, stopping accuracy and observed scaling.

**Time:**65s.

## Slide8 — Answer the compression question

**One claim:** Give the measured answer to whether a fixed small selection sketch can produce the requested accurate approximation efficiently.

**Visible content:** At most three short statements, each tied to a demonstrated finding: attained rank relative to sketch width; actual target accuracy under the chosen stop; observed runtime behavior across sizes. Numbers must come from the completed studies. One necessary limitation belongs within the corresponding statement rather than a separate defensive paragraph. If no runtime advantage appears, state the measured tradeoff directly.

**Visual:** Return to the opening matrix and its actual final CUR factors, with one verified rank and error pair from a representative completed run. This closes the application visually. No new experiment, theorem, parameter definition, novelty claim, or dense summary table. Use a short citation/disclosure footer.

**Time:**30s.

## Content priorities and evidence boundaries

The audience receives the matrix representation and algorithm before results. Rank is defined on slide1, selected-row/column count on slide2, block size and sketch on slide3, bandwidth on slide4. The same ε and residual meaning remain throughout. The matrix-example panels are self-contained with dimensions and labels; key meaning must not depend on speaker notes.

The observed stopping issue gives the project a concrete investigation beyond repeating the paper's abstract. Its independent-check construction is already in the paper and must be attributed. The theoretical discussion in the report should include Lemma4.2, complexity under the implemented core maintenance, and the distinction between the Osinsky-based bound and LUPP experiments. Seven minutes does not support adding all of those formulas to this deck.

Block-size experiments remain useful report evidence, but the deck does not need a separate block-size page merely because those measurements exist. If completed results show block size is essential to the main conclusion, replace slide8 with a concise block-size result and its concluding sentence, keeping eight pages; do not append a ninth page or backup section. Decide based on the evidence rather than committing to an extra plot now.

Keep protocol details, failed implementation attempts, old solver narratives, and internal decision history out of the slides. Cite sources and preserve real uncertainty. The original approved figures and old Schur deck remain unchanged.

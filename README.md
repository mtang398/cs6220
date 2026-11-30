# CS6220 course project

Research on CUR approximation, using Pritchard et al., *IterativeCUR: Large Rank-Adaptive Approximation From a Small Recycled Sketch*, arXiv:2509.21963v2.

## Run on another machine

Local experiments are stopped. The default task queue is empty. See [handoff instructions](docs/iterativecur-handoff.md) and [runtime estimates](docs/iterativecur-runtime-estimates.md) for optional tasks and existing results.

## Sources

- [Original paper](literature/iterativecur-2509.21963v2.pdf)
- [Author implementation](literature/IterativeCUR_code/README.md) and [source provenance](literature/IterativeCUR_code/provenance.json)
- [Current research state](docs/iterativecur-project-state.json)
- [Course content audit](docs/course-content-audit.md)

The current work develops mathematically substantive methods and evaluates them in the original paper's experiments against s-LUPP, SVDSketch and IterativeCUR. Author implementations and experimental settings determine the comparisons. No advantage for a new method has been established.

The presentation and report sources currently retain background material only. Their experimental sections require faithful reproduction and new research results. The earlier experimental comparisons and threshold-adjustment contribution have been removed, along with the obsolete PDFs.

The [Python illustration code](src/nystrom_project/iterative_cur.py) supports the standalone matrix diagrams. The experimental reference is the pinned author MATLAB implementation.

Standalone matrix illustrations can be generated with:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/plot_iterative_cur.py
```

The earlier kernel-solver project is documented in [README-kernel-solves.md](README-kernel-solves.md).

OpenAI Codex assisted with code, source inspection, analysis and writing.

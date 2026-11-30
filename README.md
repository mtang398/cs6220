# Compressing a matrix without knowing its rank

CS6220 course project studying Pritchard et al., **IterativeCUR: Large Rank-Adaptive Approximation From a Small Recycled Sketch**, arXiv:2509.21963v2 (2026).

- [Eight-slide presentation](docs/iterativecur-slides.pdf) · [source](docs/iterativecur-slides.tex)
- [Report](docs/iterativecur-report.pdf) · [source](docs/iterativecur-report.tex)
- [Paper implementation](src/nystrom_project/iterative_cur.py)
- [Independent validation](src/nystrom_project/iterative_cur_validated.py) · [Chernoff calibration](src/nystrom_project/calibrated_cur.py)
- [Theory and derivation](docs/iterativecur-theory.md)
- [Experiment protocols](docs/iterativecur-experiment-plan.md) · [Current project state](docs/iterativecur-project-state.json)

The project investigates whether a small cached random sketch can guide a growing CUR approximation to a requested accuracy. Gaussian similarity matrices provide the application; prescribed spectra provide controlled approximation problems. The study separates selection from stopping, validates every returned approximation against the full matrix, and examines a tighter Gaussian threshold for independent validation.

## Recorded experiments

| Study | Distinct configurations per method | Result |
|---|---:|---|
| Paired comparison | 320 | Targets met: recycled 283, fresh 302, rank doubling 320 |
| Independent stopping | 320 | Targets met: selection sketch 266, independent 312, adjusted independent 320 |
| Size scaling, 1024–8192 | 48 | Targets met: recycled 44, fresh 46, rank doubling 48 |
| Chernoff calibration | 320 | All targets met; 45 need fewer steps, 275 unchanged |
| Paired calibration timing | Same 320 | Median quadratic/Chernoff time ratio 1.01 overall; 1.11 in the 45 cases saving steps |

The paired and scaling studies time each configuration twice. Repeats are collapsed before counting outcomes. The independent nominal check uses 64 rows; its adjusted counterpart uses 128. The calibration comparison fixes the same 128 rows, random seeds and failure budget. A same-session timing comparison uses two repeats per configuration and reversed method order. The overall median time ratio of 1.01 is small relative to roughly 10% median within-configuration repeat variation; the 45 cases saving steps have median ratio 1.11. Both methods meet every target.

Raw records, immutable source hashes and analyses are under [results/iterativecur](results/iterativecur). The separate 96-run implementation pilot retains all 13 early stops. No wall-time cutoff is applied. Baseline implementations remain fixed.

## Reproduce

Use Python 3.13 and the pinned environment in `requirements-course-project.txt`. Install Tectonic on `PATH`, or set `CS6220_TECTONIC` to its executable path. From this folder, prepare the environment once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-course-project.txt
.venv/bin/python -m pip install --no-deps -e .
```

To rebuild the PDFs from the recorded experiments:

```bash
bash scripts/build-iterativecur.sh
```

To run the implementation checks and experiment commands:

```bash
.venv/bin/python -m pytest -q tests/test_iterative_cur.py tests/test_iterative_cur_baselines.py tests/test_iterative_cur_validated.py tests/test_calibrated_cur.py
.venv/bin/python scripts/run_iterative_cur_study.py --profile paired
.venv/bin/python scripts/run_iterative_cur_study.py --profile stopping
.venv/bin/python scripts/run_iterative_cur_study.py --profile scaling
.venv/bin/python scripts/run_calibrated_cur_stopping.py
.venv/bin/python scripts/run_cur_calibration_paired.py
bash scripts/build-iterativecur.sh
```

Runners resume missing records and reject changed source/configuration hashes. Existing complete campaigns are preserved. The build script analyzes recorded data, renders figures and compiles PDFs; it does not rerun experiments.

The earlier kernel-solver project and all its artifacts remain available in [README-kernel-solves.md](README-kernel-solves.md). OpenAI Codex assisted with implementation, experiments, derivations, analysis, figures and writing; the report contains attribution and method details.

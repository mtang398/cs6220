#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
project_python="${CS6220_PYTHON:-.venv/bin/python}"
if [[ -n "${CS6220_TECTONIC:-}" ]]; then
    project_tex_engine="$CS6220_TECTONIC"
elif command -v tectonic >/dev/null 2>&1; then
    project_tex_engine="$(command -v tectonic)"
elif [[ -x ../ccfa-workfiles/planning/cs6220-proposal/cache/tools/tectonic ]]; then
    project_tex_engine="../ccfa-workfiles/planning/cs6220-proposal/cache/tools/tectonic"
else
    echo "Install Tectonic on PATH or set CS6220_TECTONIC to its executable path." >&2
    exit 1
fi
for study in paired stopping scaling; do
    "$project_python" scripts/analyze_iterative_cur_study.py "$study" > "results/iterativecur/$study/analysis.log"
done
"$project_python" scripts/analyze_calibrated_cur.py
"$project_python" scripts/analyze_cur_calibration_paired.py > results/iterativecur/calibration-paired/analysis.log
OPENBLAS_NUM_THREADS=1 "$project_python" scripts/plot_iterative_cur.py
"$project_python" scripts/plot_iterative_cur_scaling.py
mkdir -p results/iterativecur/build
for document in iterativecur-slides iterativecur-report; do
    "$project_tex_engine" --keep-logs --outdir results/iterativecur/build "docs/$document.tex"
    cp -- "results/iterativecur/build/$document.pdf" "docs/$document.pdf"
done

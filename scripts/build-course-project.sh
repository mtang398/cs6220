#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
project_python="${CS6220_PYTHON:-.venv/bin/python}"
"$project_python" scripts/analyze_course_project.py
"$project_python" scripts/build_presentation_assets.py
"$project_python" scripts/build_matrix_visuals.py
"$project_python" scripts/check_presentation_answers.py
"$project_python" scripts/analyze_course_scaling.py
"$project_python" scripts/build_course_story_figures.py
"$project_python" scripts/build_course_scaling_comparison.py
"$project_python" scripts/build_course_columns_comparison.py
"$project_python" scripts/build_course_column_slide.py
"$project_python" scripts/build_course_slide_cost.py
mkdir -p results/course-project/build
if [[ -n "${CS6220_TECTONIC:-}" ]]; then
    project_tex_engine="$CS6220_TECTONIC"
elif command -v tectonic >/dev/null 2>&1; then
    project_tex_engine="$(command -v tectonic)"
elif [[ -x ../ccfa-workfiles/planning/cs6220-proposal/cache/tools/tectonic ]]; then
    project_tex_engine="$(realpath ../ccfa-workfiles/planning/cs6220-proposal/cache/tools/tectonic)"
else
    echo "Install Tectonic or set CS6220_TECTONIC to its executable path." >&2
    exit 1
fi
cd docs
for document in course-project-report course-project-slides; do
    "$project_tex_engine" --keep-logs --outdir ../results/course-project/build "$document.tex"
    cp -- "../results/course-project/build/$document.pdf" "$document.pdf"
done

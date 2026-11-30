#!/usr/bin/env bash
# Rebuild every result, table and figure behind the report, then the PDF.
# Run from the repository root in an environment built from environment.yml
# (plus a LaTeX install with IEEEtran, and Graphviz for the DAG figure).
# Census and UCI files are downloaded on first use into data/01_raw (about 1.3 GB).
#   FULL=1 bash reports/paper/rebuild.sh   also reruns notebook 03 (about 15 minutes)
set -euo pipefail
cd "$(dirname "$0")/../.."
run() { (cd notebooks && jupyter nbconvert --to notebook --execute --inplace "$1" --ExecutePreprocessor.timeout=3600); }
if [ "${FULL:-0}" = "1" ]; then run 03_causal_discovery.ipynb; fi
run 04_causal_stability.ipynb          # about 1 minute
run 05_state_year_comparison.ipynb     # about 1 minute
run 06_prep_eda_cv_scaling.ipynb       # about 6 minutes (timings vary by machine)
python reports/paper/make_dag.py
python reports/paper/make_tables.py
(cd reports/paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
echo "Built reports/paper/main.pdf"

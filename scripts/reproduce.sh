#!/usr/bin/env bash
# Re-run every experiment, then rebuild tables and figures. ~1.5 h on an Apple M4 Pro (MPS).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
bash scripts/download_data.sh
cd code
$PY run.py --seeds 5          # subject-grouped 6-fold ablation -> results/runs.csv
$PY loso.py --seeds 3         # leave-one-subject-out           -> results/runs_loso.csv
$PY summarize.py
$PY summarize_loso.py
$PY fixed_split.py          # fixed split of TinyMyo        -> results/runs_fixed.csv
$PY summarize_fixed.py
$PY hero.py

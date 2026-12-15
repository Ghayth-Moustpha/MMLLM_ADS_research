#!/usr/bin/env bash
# Full reproduction: data -> 3 experiments -> summary table (results/SUMMARY.md).
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_py.sh
bash scripts/download_datasets.sh
bash scripts/exp1_gtsrb.sh
bash scripts/exp2_bddx.sh
bash scripts/exp3_drivelm.sh
"${PY[@]}" -m mmllm_ads.report

#!/usr/bin/env bash
# Download thesis datasets into .data/ (git-ignored). Resumable: just rerun.
#   bash scripts/download_datasets.sh                 # gtsrb + bddx + drivelm (default set)
#   bash scripts/download_datasets.sh gtsrb           # a single dataset
#   bash scripts/download_datasets.sh --check         # reachability check, no download (gated sets only with a token)
#   HF_TOKEN=hf_xxx bash scripts/download_datasets.sh drivelm-official   # gated
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
if command -v uv >/dev/null 2>&1; then
  RUN=(uv run --quiet python -m mmllm_ads.data.download)
elif [ -x .venv/bin/python ]; then
  RUN=(.venv/bin/python -m mmllm_ads.data.download)
else
  RUN=(python3 -m mmllm_ads.data.download)
fi
if [ $# -eq 0 ]; then set -- --all; fi
exec "${RUN[@]}" "$@"

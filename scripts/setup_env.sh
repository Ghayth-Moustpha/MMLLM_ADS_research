#!/usr/bin/env bash
# One-time environment setup on the GPU machine (Linux + NVIDIA driver, CUDA 12.x).
#   bash scripts/setup_env.sh            # install deps (+ prefetch model weights)
#   bash scripts/setup_env.sh --no-models
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v uv >/dev/null 2>&1; then
  uv sync --extra exp
  PY=(uv run python)
else
  # separate statements: under `set -e` a failure inside an `a && b` list (except the last
  # command) is ignored, which used to skip the install and leave an empty .venv behind
  python3 -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] < (3, 13)))' \
    || { echo "need Python 3.10-3.12 (found $(python3 -V 2>&1)); or install uv" >&2; exit 1; }
  python3 -m venv .venv || { echo "python3 -m venv failed: install python3-venv (e.g. apt install python3.X-venv) or uv" >&2; rm -rf .venv; exit 1; }
  . .venv/bin/activate
  python -m pip install -U pip
  python -m pip install -e ".[exp]"
  PY=(python)
fi
"${PY[@]}" -c "import nltk; [nltk.download(p, quiet=True) for p in ('wordnet','omw-1.4')]"
if [[ "${1:-}" != "--no-models" ]]; then
  # weights used by the experiments (public, no token needed)
  "${PY[@]}" - <<'PY'
from huggingface_hub import snapshot_download
for repo in ["deepseek-ai/deepseek-vl-1.3b-chat", "google/vit-base-patch16-224",
             "sentence-transformers/all-mpnet-base-v2"]:
    print("fetching", repo); snapshot_download(repo)
PY
fi
"${PY[@]}" -m mmllm_ads.doctor || echo "(dataset checks fail until scripts/download_datasets.sh has run)"
echo "LLaVA baseline (optional): install Ollama, then: ollama pull llava:7b-v1.5-q4_0"

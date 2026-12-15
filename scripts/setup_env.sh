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
  python3 -m venv .venv && . .venv/bin/activate
  pip install -U pip && pip install -e ".[exp]"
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

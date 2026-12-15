#!/usr/bin/env bash
# Experiment 1 - environment understanding (GTSRB), thesis Ch.5 / Table 9.
# ~19.5 h QLoRA training on an RTX 2060 6 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=(python); command -v uv >/dev/null && PY=(uv run python)
"${PY[@]}" -m mmllm_ads.experiments.gtsrb.run zeroshot                      # 215-img subset  -> 21.9%
"${PY[@]}" -m mmllm_ads.experiments.gtsrb.run train                         # 2 ep, lr 1e-4, r=8
"${PY[@]}" -m mmllm_ads.experiments.gtsrb.run eval --adapter ${MMLLM_ADS_CKPT:-checkpoints}/gtsrb_qlora/final   # -> 92.6%
"${PY[@]}" -m mmllm_ads.experiments.gtsrb.vit_baseline                     # ViT-B/16       -> 93.0%

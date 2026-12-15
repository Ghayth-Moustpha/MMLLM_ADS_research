#!/usr/bin/env bash
# Experiment 1 - environment understanding (GTSRB), thesis Ch.5 / Table 9.
# ~19.5 h QLoRA training on an RTX 2060 6 GB.
# Idempotent: steps whose outputs exist are skipped; training resumes after the last finished epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_py.sh
R=${MMLLM_ADS_RESULTS:-results}; C=${MMLLM_ADS_CKPT:-checkpoints}
[ -f "$R/gtsrb/zeroshot_subset215/metrics.json" ] || "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run zeroshot   # 215-img subset -> 21.9%
[ -f "$C/gtsrb_qlora/final/adapter_config.json" ] || "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run train --resume   # 2 ep, lr 1e-4, r=8
[ -f "$R/gtsrb/qlora/metrics.json" ] || "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run eval --adapter "$C/gtsrb_qlora/final"   # -> 92.6%
[ -f "$R/gtsrb/vit_base16/metrics.json" ] || "${PY[@]}" -m mmllm_ads.experiments.gtsrb.vit_baseline   # ViT-B/16 -> 93.0%

#!/usr/bin/env bash
# Experiment 3 - limits on DriveLM-nuScenes Graph VQA, thesis Ch.7 / Table 13.
# Idempotent: steps whose outputs exist are skipped; training resumes after the last finished epoch.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_py.sh
R=${MMLLM_ADS_RESULTS:-results}; C=${MMLLM_ADS_CKPT:-checkpoints}
[ -f "$R/drivelm/zeroshot/metrics.json" ] || "${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval   # zero-shot -> "very low"
[ -f "$C/drivelm_qlora/final/adapter_config.json" ] || "${PY[@]}" -m mmllm_ads.experiments.drivelm.run train --resume   # language-only QLoRA, 4-bit
[ -f "$R/drivelm/qlora_language_only/metrics.json" ] || "${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval --adapter "$C/drivelm_qlora/final"   # -> ~0.26

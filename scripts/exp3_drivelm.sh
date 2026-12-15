#!/usr/bin/env bash
# Experiment 3 - limits on DriveLM-nuScenes Graph VQA, thesis Ch.7 / Table 13.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=(python); command -v uv >/dev/null && PY=(uv run python)
"${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval                # zero-shot -> "very low"
"${PY[@]}" -m mmllm_ads.experiments.drivelm.run train               # language-only QLoRA, 4-bit
"${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval --adapter ${MMLLM_ADS_CKPT:-checkpoints}/drivelm_qlora/final   # -> ~0.26

#!/usr/bin/env bash
# Experiment 2 - environment interpretation (BDD-X-MCQ, LightRAG-Driver), thesis Ch.6 / Tables 10-12.
# ~12 h QLoRA training on an RTX 2060 6 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=(python); command -v uv >/dev/null && PY=(uv run python)
M=(-m mmllm_ads.experiments.bddx.run)
AD=${MMLLM_ADS_CKPT:-checkpoints}/bddx_qlora/final

"${PY[@]}" -m mmllm_ads.experiments.bddx.prepare                    # split 13,112/3,278 + frames + RAG
for s in zs_4f zs_4f_rag zs_full; do "${PY[@]}" "${M[@]}" eval --setting $s; done
"${PY[@]}" "${M[@]}" train                                          # 3 ep, lr 1e-4, accum 4, letter-only loss
for s in ft_4f ft_4f_rag ft_uniform_pairs ft_full; do "${PY[@]}" "${M[@]}" eval --setting $s --adapter $AD; done

# Table 12: open-ended justification generation, frozen model
for v in action action_justification p_natural p_best_native why; do
  "${PY[@]}" "${M[@]}" open --variant $v --n-frames 1
done
"${PY[@]}" "${M[@]}" open --variant why --n-frames 2
"${PY[@]}" "${M[@]}" open --variant why --n-frames 2 --retrieval

# Baseline: LLaVA-7B-v1.5 q4_0 via Ollama (skipped if Ollama is not running)
if curl -sf http://localhost:11434/api/tags >/dev/null; then
  "${PY[@]}" -m mmllm_ads.experiments.bddx.llava_baseline
else
  echo "Ollama not running -> skipping LLaVA baseline (ollama pull llava:7b-v1.5-q4_0 && ollama serve)"
fi

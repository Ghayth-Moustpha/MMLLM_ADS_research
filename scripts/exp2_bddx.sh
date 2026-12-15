#!/usr/bin/env bash
# Experiment 2 - environment interpretation (BDD-X-MCQ, LightRAG-Driver), thesis Ch.6 / Tables 10-12.
# ~12 h QLoRA training on an RTX 2060 6 GB.
# Idempotent: evals whose metrics.json exists are skipped; training resumes after the last
# finished epoch. `prepare` always reruns (deterministic; cached frames are reused), so a
# smoke-test `prepare --limit` is overwritten by the full split.
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_py.sh
M=(-m mmllm_ads.experiments.bddx.run)
R=${MMLLM_ADS_RESULTS:-results}; C=${MMLLM_ADS_CKPT:-checkpoints}
AD=$C/bddx_qlora/final
done_() { [ -f "$R/bddx/$1/metrics.json" ]; }

"${PY[@]}" -m mmllm_ads.experiments.bddx.prepare                    # split 13,112/3,278 + frames + RAG
for s in zs_4f zs_4f_rag zs_full; do done_ $s || "${PY[@]}" "${M[@]}" eval --setting $s; done
[ -f "$AD/adapter_config.json" ] || "${PY[@]}" "${M[@]}" train --resume   # 3 ep, lr 1e-4, accum 4, letter-only loss
for s in ft_4f ft_4f_rag ft_uniform_pairs ft_full; do done_ $s || "${PY[@]}" "${M[@]}" eval --setting $s --adapter "$AD"; done

# Table 12: open-ended justification generation, frozen model
for v in action action_justification p_natural p_best_native why; do
  done_ open_${v}_1f || "${PY[@]}" "${M[@]}" open --variant $v --n-frames 1
done
done_ open_why_2f || "${PY[@]}" "${M[@]}" open --variant why --n-frames 2
done_ open_why_2f_rag || "${PY[@]}" "${M[@]}" open --variant why --n-frames 2 --retrieval

# Baseline: LLaVA-7B-v1.5 q4_0 via Ollama (optional; a failure here does not abort the run)
if done_ llava7b_q4_0; then
  :
elif curl -sf http://localhost:11434/api/tags >/dev/null; then
  "${PY[@]}" -m mmllm_ads.experiments.bddx.llava_baseline \
    || echo "LLaVA baseline failed (is llava:7b-v1.5-q4_0 pulled? ollama pull llava:7b-v1.5-q4_0)"
else
  echo "Ollama not running -> skipping LLaVA baseline (ollama pull llava:7b-v1.5-q4_0 && ollama serve)"
fi

#!/usr/bin/env bash
# Fast end-to-end check of every pipeline on a handful of samples (~10-20 min on a 6 GB GPU).
# Run after setup_env.sh and the dataset download. Results go to /tmp/mmllm_smoke/results
# (kept out of results/ and SUMMARY.md).
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_py.sh
S=/tmp/mmllm_smoke; mkdir -p $S
export MMLLM_ADS_RESULTS=$S/results

echo "== doctor";            "${PY[@]}" -m mmllm_ads.doctor
echo "== GTSRB zero-shot";   "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run zeroshot --limit 5
echo "== GTSRB train";       "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run train --max-steps 3 --log-every 1 --out $S/gtsrb
echo "== GTSRB resume";      "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run train --max-steps 3 --log-every 1 --resume --out $S/gtsrb
echo "== GTSRB eval";        "${PY[@]}" -m mmllm_ads.experiments.gtsrb.run eval --adapter $S/gtsrb/final --limit 5
echo "== ViT (1 epoch)";     echo "   skipped in smoke test (run scripts/exp1_gtsrb.sh)"
echo "== BDD-X prepare";     "${PY[@]}" -m mmllm_ads.experiments.bddx.prepare --limit 200 --workers 4
echo "== BDD-X zero-shot";   "${PY[@]}" -m mmllm_ads.experiments.bddx.run eval --setting zs_full --limit 3
echo "== BDD-X 4-frame RAG"; "${PY[@]}" -m mmllm_ads.experiments.bddx.run eval --setting zs_4f_rag --limit 2
echo "== BDD-X train";       "${PY[@]}" -m mmllm_ads.experiments.bddx.run train --max-steps 2 --limit 20 --out $S/bddx
echo "== BDD-X eval";        "${PY[@]}" -m mmllm_ads.experiments.bddx.run eval --setting ft_full --adapter $S/bddx/final --limit 3
echo "== BDD-X open-ended";  "${PY[@]}" -m mmllm_ads.experiments.bddx.run open --variant why --n-frames 2 --retrieval --limit 5
echo "== BDD-X open 1-frame"; "${PY[@]}" -m mmllm_ads.experiments.bddx.run open --variant why --n-frames 1 --limit 2
echo "== DriveLM zero-shot"; "${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval --limit 3
echo "== DriveLM train";     "${PY[@]}" -m mmllm_ads.experiments.drivelm.run train --max-steps 2 --limit 4 --out $S/drivelm
echo "== DriveLM eval";      "${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval --adapter $S/drivelm/final --limit 3
echo "== DriveLM safeauto";  "${PY[@]}" -m mmllm_ads.experiments.drivelm.run train --protocol safeauto --max-steps 2 --grad-accum 1 --log-every 1 --limit 2 --out $S/drivelm_sa
"${PY[@]}" -m mmllm_ads.experiments.drivelm.run eval --protocol safeauto --adapter $S/drivelm_sa/final --limit 1
echo
echo "Smoke test passed. NOTE: bddx prepare ran with --limit 200; rerun"
echo "  python -m mmllm_ads.experiments.bddx.prepare"
echo "before any BDD-X run by hand (exp2_bddx.sh reruns it automatically). Until then BDD-X"
echo "results and adapters are tagged _limitprep200 and ignored by SUMMARY.md."

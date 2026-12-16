# Overnight reproduction audit (branch `overnight-audit`)

This branch holds 43 small commits on top of `main` (31 files, about +1.75k/−0.17k lines). Each commit is one fix and cites the thesis lines or the review finding behind it. Nothing was pushed and `main` was not touched.

Review the changes:

```bash
git log --oneline main..overnight-audit
git diff main overnight-audit
```

## How the audit worked

All the work was done by reading code; nothing was downloaded, installed, trained or run on a GPU.

1. **Thesis analysts (2 agents).** They read the full Arabic thesis text, including methodology, results tables and appendices. They wrote a 158-item reproduction checklist, each item citing the thesis lines it comes from.
2. **Review rounds.** Every round ran as find → adversarially verify → fix. Only findings that a separate verifier failed to refute were fixed.
   - Round 1: spec-vs-code audit, split into three areas (GTSRB+common, BDD-X, DriveLM+infra).
   - Round 2: regression review of round 1, an end-to-end dry trace of the scripts, and a completeness check against the checklist.
   - Rounds 3–6: whole-repo review by module.
   - Final loop: four separate checks.
     - Whether the pinned packages install together.
     - Whether commits from different rounds broke each other.
     - Whether any fix moved away from the thesis.
     - Whether each dataset's paths after extraction match what the loaders read.
   - Last pass: a re-check of the checklist coverage, then a regression review of that pass's own commits.
3. **Stopping rule.** The loop ended after two rounds in a row with no confirmed critical or major findings. The last coverage pass found only minor gaps, and all of them are closed.

Final state:
- `python3 -m compileall` is clean.
- 64 CPU unit tests pass, with 1 skipped because torch is not installed.
- `bash -n` passes on every script.

## What was fixed

### Crashes or wrong results on the GPU machine

| Commit | Fix |
|---|---|
| 2833b98 | **Critical bug I introduced in round 1, caught in round 2.** The training-log list was overwritten by each example's chat turns. Every QLoRA run would have crashed after 50 updates. Two things now guard against it: `tests/test_trainer.py` runs the real `train()` loop with stand-ins for torch, and the smoke test now exercises logging and resume. |
| d1dd7a0 | Generation now sends only the last position through `lm_head`. transformers 4.38 computes fp32 logits for every position, which pushed DriveLM with 6 cameras toward the 6 GB limit. |
| 3c2495a | The open-ended prompt `p_natural` (Table 12) read "The ego car the car slows down…" for 99% of samples. |
| 3475e85 | DriveLM generation was capped at 8 tokens. It now uses SafeAuto's 512, as in the protocol the thesis follows. |
| c542ee0 | ViT inference VRAM was measured while the optimizer state was still allocated. |
| 779f69a | LLaVA latency included the `nvidia-smi` call, which inflated it. |
| 7b26a04, c7ac2d9 | The smoke test overwrote the real BDD-X split and wrote into `results/`. |
| 45e86a5, dfc5074 | The end-of-epoch gradient flush ignored `--max-steps` and skipped logging. Resuming a run that had already finished did one extra update. |
| 613f562, 5b5a716 | `--bits 16` LoRA training crashed inside PEFT. This mode is not used by the thesis runs. |
| a89e0e0 | `--no-extract` stamped archives as done, so they were never extracted later. |
| 676a038, 41e761b, ee08081 | `setup_env.sh` failed on a fresh clone, or failed silently without uv. Scripts now fall back to `.venv`, then `python3`. |

### Closer to the thesis, or adds a missing reported number

- **GTSRB zero-shot scoring.** The headline now uses the lenient matcher. It handles typical phrasings: speed limits, "go straight or turn right", "no passing for trucks", and "end of …". GTSRB zero-shot also allows up to 512 new tokens, so the latency in Table 9 is not cut short. Commits: 546c7be, 1b61c97, 6f89ddf, c1eee72, 6a46445, d1028a4, d8e557d, b2e56e8, 7d33518.
- **Optional DriveLM `--protocol safeauto`.** This follows SafeAuto: ask about safe actions first, then ask the behaviour question in the same chat. The default stays single-turn (81834bd).
- **`SUMMARY.md` additions.**
  - Training cost: hours, peak VRAM, trainable/total parameters, and loss/accuracy at start, end of epoch 1 and end of epoch 2.
  - Chance levels and the random-guess row from Table 10.
  - BDD-X single-pass latency and the share of unanimous / clear-majority pair votes.
  - Retrieval latency per query (thesis: under 10 ms).
  - LLaVA VRAM.
  - BLEU-2/3 for Table 12.
  - GTSRB efficiency ratios.
  - BDD-X derived deltas: +16.68 pp, about 31% relative, and 21.5 pp vs LLaVA with a Wilson CI overlap check.
  - Commits: 1f9558c, 106efbb, e62c412, 78ecccf, 2ced97a, 04ba2b6, 8575220, a107e69.
- **Run settings recorded.** Every `metrics.json` and `train_log.json` now stores args, bits, seed, adapter, system prompt and GPU (8886abf).
- **Resumable scripts.** The scripts skip finished steps, and training resumes at epoch level with `--resume` (e0f3921, 637f8fa). This matters for GTSRB's 19.5 h training run.

## Judgement calls to check

- **GTSRB lenient matcher.** I froze it after 4 rounds. Each fix exposed a new edge case in long, wandering zero-shot answers. The thesis only says "text matching against the class name". Every class name, said plainly or inside a sentence, maps correctly. The raw answers are saved in `predictions.jsonl`, so you can re-score them with any rule you prefer. Strict accuracy is reported next to lenient.
- **GTSRB zero-shot `max_new_tokens=512`.** This is DeepSeek-VL's own default. Shorter caps would lower the latency but could cut answers off. The fine-tuned evaluation keeps 32.
- **DriveLM default protocol.** The default is single-turn behaviour QA, which reproduces about 0.26. `--protocol safeauto` is optional.
- Other assumptions are in the README's Assumptions table, for example the steering and brake proxies (BDD-X does not provide those signals) and the wording of the open-ended prompts the thesis does not quote.

## What only a GPU run can confirm

1. **The rewritten greedy decoding loop.** It should produce the same output as `generate(do_sample=False)`. Spot-check a few GTSRB answers against upstream `generate`.
2. **Peak VRAM.** 8-bit training must stay under 6 GB for GTSRB and BDD-X (thesis: 5.4 / 5.6 GB), and 4-bit DriveLM training must as well (thesis: 5.8 GB).
3. **Dataset layout after extraction.** This was inferred from SafeAuto's code and checked with `doctor`. The smoke test will show quickly if it is wrong.
4. **The numbers themselves**, compared with the thesis in `results/SUMMARY.md`.

## Commands on the GPU machine (in order)

```bash
git checkout overnight-audit                     # or merge it into main first
bash scripts/setup_env.sh                        # creates the env (uv, or a .venv fallback) and runs doctor
cp .env.example .env && $EDITOR .env             # HF_TOKEN, only needed for the gated official DriveLM set
bash scripts/download_datasets.sh                # GTSRB ~0.4 GB, BDD-X ~6.2 GB, DriveLM ~1.7 GB, into .data/
python -m mmllm_ads.doctor                       # must be all OK (activate .venv first, or use `uv run`)
bash scripts/smoke_test.sh                       # minutes; covers every model code path with tiny limits
bash scripts/reproduce_all.sh                    # all experiments + results/SUMMARY.md; can be re-run and skips finished steps
```

Each experiment can also be run on its own: `scripts/exp1_gtsrb.sh`, `scripts/exp2_bddx.sh` and `scripts/exp3_drivelm.sh`.

Thesis-reported training times on an RTX 2060:
- GTSRB QLoRA: about 19.5 h.
- BDD-X QLoRA: about 12 h.
- DriveLM: train plus evaluate.
- Evaluations and the zero-shot or open-ended runs add several hours each.

If any step fails, paste the error and I will fix it.

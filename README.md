# MMLLM_ADS_research

This repository evaluates **DeepSeek-VL-1.3B** as a lightweight multimodal model for
automated-driving decision support under a 6 GB VRAM budget. It implements three experiments:
GTSRB traffic-sign recognition, BDD-X action interpretation with LightRAG-Driver, and DriveLM
nuScenes Graph VQA. The code covers dataset downloads and preparation, training, inference,
evaluation, and report generation.

The experiments reproduce the thesis **"How far can a lightweight, general-purpose MLLM
(DeepSeek-VL-1.3B) support decision-making in Automated Driving Systems under a 6 GB VRAM
budget?"** The project uses [SafeAuto](https://github.com/AI-secure/SafeAuto) (ICML 2025) BDD-X
and DriveLM releases and evaluation protocols where applicable. This is research reproduction
code, not a safety-certified or production-ready driving system.

| Level | Experiment | Data | Reference | Thesis headline |
|---|---|---|---|---|
| L1 understanding (Ch.5) | Traffic-sign recognition, 43 classes | GTSRB 39,209 / 12,630 | ViT-Base/16 | zero-shot 21.9% → QLoRA **92.6%** (ViT 93.0%) |
| L2 interpretation (Ch.6) | LightRAG-Driver on **BDD-X-MCQ** | BDD-X (SafeAuto), 13,112 / 3,278 | LLaVA-7B-v1.5 q4_0 | **70.68%** at 2.5 GB (LLaVA 49.14%) |
| L3 action selection (Ch.7) | DriveLM-nuScenes Graph VQA | 4,072 train / SafeAuto-scored 685 of 799 val key-frames | own zero-shot | behaviour acc. **~0.26** |

## 1. Setup (GPU machine)

Linux, NVIDIA GPU with at least 6 GB (the thesis used an RTX 2060 6 GB), CUDA 12 driver, Python 3.10–3.12.

```bash
bash scripts/setup_env.sh          # uv sync --extra exp, nltk data, prefetch model weights, then doctor (data checks fail until the download)
bash scripts/download_datasets.sh  # gtsrb + bddx + drivelm -> .data/ (~7.7 GB, resumable)
. .venv/bin/activate               # both setup paths install into .venv/ (or prefix commands with `uv run`)
python -m mmllm_ads.doctor         # checks packages, GPU and data
bash scripts/smoke_test.sh         # every pipeline on a few samples (~15 min)
```

The smoke test runs `bddx.prepare --limit 200`, which replaces the processed BDD-X split. Until the full `python -m mmllm_ads.experiments.bddx.prepare` runs again (`exp2_bddx.sh` does this itself), BDD-X results and the default adapter directory get a `_limitprep200` suffix, so `SUMMARY.md` and the skip-if-done checks ignore them.

Both setup paths install into `.venv/` (`uv sync` with `uv`, a plain venv without it). The scripts pick that interpreter automatically (`scripts/_py.sh`), but `python -m ...` commands typed by hand in this README (doctor, report, single experiment rows, unit tests) need `. .venv/bin/activate` first in each new shell, or a `uv run` prefix (`uv run python -m mmllm_ads.doctor`); otherwise they run the system Python, which lacks torch and the other dependencies. Without `uv`, the plain-venv path needs Python 3.10-3.12 and the `python3-venv` package (Debian/Ubuntu: `apt install python3.X-venv`); setup stops with a message if either is missing, and stops at the first failing `pip` step (rerun it after fixing the cause, since a half-installed `.venv/` would otherwise be picked up by the scripts).

On a GPU larger than 6 GB, set `export MMLLM_ADS_VRAM_GB=6` to cap PyTorch at the thesis budget.

## 2. Reproduce

```bash
bash scripts/reproduce_all.sh      # everything, then writes results/SUMMARY.md (reproduced vs thesis)
# or one experiment at a time:
bash scripts/exp1_gtsrb.sh         # ~20 h on an RTX 2060 (QLoRA training is 19.5 h)
bash scripts/exp2_bddx.sh          # ~12 h training + evaluations
bash scripts/exp3_drivelm.sh
python -m mmllm_ads.report
```

Each run writes `results/<exp>/<setting>/{metrics.json,predictions.jsonl}`. Adapters are saved to `checkpoints/`. `SUMMARY.md` also lists the chance levels the thesis states (GTSRB 1/43, BDD-X-MCQ and DriveLM 25%) and the Table 10 random-guess row. It adds two derived lines: the GTSRB latency/VRAM ratios, and the BDD-X-MCQ gains (ft_full minus zs_full in pp and relative %, and ft_full minus LLaVA with a Wilson-CI overlap check; thesis +16.68 pp, ~31%, 21.5 pp). Open-ended rows show BLEU-1..4, ROUGE-L and METEOR. Each train row shows the first logged update (the trainer logs update 1 and then every `log_every`), the end-of-epoch loss/accuracy for every epoch (thesis GTSRB: 2.47/0.728, then 0.025/0.992, then 0.010/0.997), and trainable/total parameters. "epN end" appears only for a record the trainer flagged `epoch_end`; an epoch cut short by `--max-steps` shows as "epN truncated (update U)", and a log written before end-of-epoch records existed shows "epN last logged (update U)".

The experiment scripts are idempotent: a step is skipped when its `metrics.json` (or `checkpoints/<exp>_qlora/final/`) already exists, and training runs with `--resume`, which continues after the last completed epoch (`checkpoints/<exp>_qlora/{epochN/,state.pt}`). After a crash, just rerun the same script. Delete a result directory to recompute it.

### Experiment 1: GTSRB (`mmllm_ads/experiments/gtsrb`)
* Prompt (verbatim): `<image>\nWhat does this traffic sign mean ?`, with the image first. Images are resized to 384 by the SigLIP processor. Decoding is greedy.
* QLoRA: 8-bit, LM only, r=8, α=16, dropout 0.05, targets q,k,v,o,gate,up,down_proj → 7,569,408 trainable parameters. The vision encoder and projector are frozen.
* Training: 2 epochs, batch 1, AdamW with weight decay, peak LR 1e-4 with cosine decay.
* Zero-shot is scored on a balanced subset of 215 images (5 per class, seed 42). QLoRA and ViT are scored on all 12,630 test images.
* Metrics: Top-1, Macro-F1, mean latency, peak VRAM and Wilson 95% CIs. Answers are matched to class names in two ways: `strict` (the full class name appears in the answer) and `lenient` (keyword aliases for free-form answers, scored sentence by sentence: the first sentence with any class name, alias or speed number (with a unit, or with 'speed'/'limit' in the same sentence) decides, and inside it the earliest mention wins, so trailing advice such as '... be prepared to stop' or '... yield to pedestrians' does not relabel the sign named first; only when no sentence has such a signal do fallbacks apply: a bare number when the answer says speed/limit elsewhere ('This is a speed limit sign. It shows 80.' -> 5), then generic words like 'caution', 'intersection', 'school' ('Caution! Slippery road ahead.' -> 23, 'The sign shows 80 crossed out. End of speed limit 80.' -> 6); a strict hit on a generic name such as `No passing`, `No vehicles` or `Turn right ahead` is refined to its more specific sibling only when the sibling phrase covers that mention within the same clause, e.g. 'No passing for trucks' -> class 10, 'Go straight or turn right ahead' -> 36, but 'No passing. Trucks must not overtake either.' stays 9). `report.py` uses `lenient` as the headline for the zero-shot rows and `strict` for QLoRA (see Assumptions). Both modes, and per-class counts for both (`per_class_strict`, `per_class_lenient`), are saved in `metrics.json`.

### Experiment 2: BDD-X-MCQ / LightRAG-Driver (`mmllm_ads/experiments/bddx`)
* `prepare`: SafeAuto's processed BDD-X (`BDDX_Processed` only) with its 11 broken clips dropped, giving **16,390** samples (identical to SafeAuto's `conversation_bddx_train.json`). Split 80/20 by clip with seed 42 (**13,112 / 3,278**, checked offline against the real annotations). The 2,123-sample `BDDX_Test` split is not used, as the thesis states.
* Each justification becomes 4 options: the correct one plus 3 distractors from the same action category, taken from other clips. The options are shuffled.
* Frames are cached once per clip: 4 chosen by sensor signals, 4 uniform, and 2 for the open-ended run.
* Retrieval: Sentence-BERT `all-mpnet-base-v2` with a FAISS index, top-3 text-only (action, justification) examples, training split only. Neighbours are precomputed in `prepare`, which also times 200 single test queries (encode + search) into `results/bddx/retrieval_latency.json` to check the thesis's "less than 10 ms".
* Inference: all 6 pairs of the 4 frames. Options are re-shuffled for each pair, the model answers with one letter, and the 6 answers are combined by majority vote.
* Training: 8-bit QLoRA (same LoRA config), 3 epochs, LR 1e-4, batch 1 with gradient accumulation 4. The loss covers only the answer letter.
* Presets in `run.py --setting` map to the rows of Tables 10 and 11: `zs_4f, zs_4f_rag, zs_full, ft_4f, ft_4f_rag, ft_uniform_pairs, ft_full`.
* `llava_baseline.py`: `llava:7b-v1.5-q4_0` through Ollama, zero-shot, same retrieval + pairs + voting pipeline.
* `run.py open` (Table 12): frozen model, free-form justification. Five prompt variants, 1 or 2 frames, optional colour+lexical retrieval. Scored with BLEU-1..4, ROUGE-L and METEOR.

### Experiment 3: DriveLM Graph VQA (`mmllm_ads/experiments/drivelm`)
* 4-bit model; QLoRA on the LM only (r=8, α=16, dropout 0.05); vision frozen. Batch 1 with gradient accumulation, AdamW.
* Input: the 6 nuScenes camera views. Evaluation: the behaviour question (4 options, 25% chance) from `drivelm_val_answers.json`. By default it is scored on **the 685 key-frames SafeAuto's `evaluate_drivelm.py` actually scores** (`--subset safeauto`, using its `conversation_drivelm_val.json`); `--subset all` scores all 799.
* Reports SafeAuto accuracy (unparsable answers skipped), strict accuracy (unparsable counted wrong), and speed and steering sub-accuracies.
* `--protocol safeauto` (optional) follows SafeAuto's conversations, as thesis L9584-9586 says it did: training uses only the safe-actions and behaviour turns of the frames with a 6-step future (SafeAuto `get_qa_pair`), and evaluation asks the safe-actions question first and the behaviour question as the second turn of the same chat (SafeAuto `eval_custom_predsig_drivelm.py`). Results go to `results/drivelm/<setting>_safeauto/` and the adapter to `checkpoints/drivelm_safeauto_qlora/`.

## 3. Assumptions where the thesis is not explicit

| Item | Choice here |
|---|---|
| Exact MCQ / open-ended prompt wording (`p_natural`, `p_best_native`) | Fixed templates in `bddx/prompts.py` |
| Action categories used to pick distractors | Keyword rules in `bddx/data.py::CATEGORIES`. On the real 16,390 actions: stop 4,944, forward 3,805, slow 2,946, accelerate 2,015, lane changes 1,591, turns 808, reverse 93, other 188 (1.1%). Rules are checked in order, so "slows to a stop" / "brakes and comes to a stop" (about 1.2k) count as **stop** |
| Steering and brake signals for frame selection | SafeAuto BDD-X provides speed, course and acceleration. Steering is taken as \|Δcourse\| and braking as max(0, −acceleration). Each is normalised per clip, then summed. |
| Minimum gap between selected frames | n_frames / 8 |
| Training input for BDD-X-MCQ | One random sensor-selected pair per sample per epoch, the same form as at inference |
| ViT-B/16 hyper-parameters | `google/vit-base-patch16-224`, 3 epochs, LR 5e-5, batch 32 |
| ViT-B/16 inference precision | fp32 (`--eval-dtype`, default fp32): the thesis's 0.36 GB matches fp32 ViT-B weights (86M x 4 B). Optimizer state and gradients are freed before measuring |
| DriveLM epochs and QA sampling | 3 epochs, ≤8 QA pairs per key-frame per epoch (the behaviour question always included), gradient accumulation 8 |
| DriveLM question protocol | Default `--protocol single`: behaviour question asked alone; training on ≤8 QA of all types. This conflicts with thesis L9584-9586 ("SafeAuto default setup for preparing and evaluating questions") but matches its 4,072 training frames and its remarks on perception questions. `--protocol safeauto` reproduces SafeAuto's 2-turn conversation (safe actions → behaviour, up to 512 new tokens for the model's own safe-actions answer; the motion-prediction turn is not used) |
| Open-ended (Table 12): single frame for the 1-frame rows | highest sensor-score frame among the 16 uniform samples |
| Open-ended: `p_natural` / `p_best_native` text | thesis names them only ("long question", "detailed instructions"); wording in `bddx/prompts.py` |
| Open-ended retrieval similarity functions | cosine on the 192-d colour signature, Jaccard on action words (weights 0.7 / 0.3 as in the thesis) |
| Open-ended evaluation sample, max tokens | full internal test split (3,278), 48 new tokens (`open --max-new-tokens`) |
| GTSRB generation max new tokens | zero-shot: 512 (DeepSeek-VL's upstream inference default; the thesis gives no cap), so verbose answers are not truncated and the Table 9 zero-shot latency is not cut short. QLoRA eval: 32 (short class name + EOS). Generation stops at EOS; `answer_tokens` per row and `answer_tokens_mean` are saved. Zero-shot results from runs before this change used 32: delete `results/gtsrb/zeroshot_subset215` to re-run |
| DriveLM evaluation max new tokens | 512 for every turn (SafeAuto `eval_custom_predsig_drivelm.py` default); generation stops at EOS and the option letter is parsed from the whole answer, so verbose zero-shot answers are not cut before the letter |
| System prompt | DeepSeek-VL's official default ("You are a helpful language and vision assistant…", the `VLChatProcessor` chat path); `MMLLM_ADS_NO_SYSTEM_PROMPT=1` removes it |
| Open-ended (Table 12) precision | fp16 (thesis reports ~5.1 GB, which is consistent with fp16) |
| BDD-X answer-letter parsing | leading letter / "answer is X" / standalone letter (not the article "A …") / exact echo of one option; anything else counts as wrong |
| Weight decay, warm-up | 0.01, 3% |
| GTSRB headline matcher | zero-shot: `lenient` (alias) matching, because the thesis's per-class zero-shot counts (Speed limit 50/100 km/h 5/5, Pedestrians 4/5, Bicycles crossing 5/5; Sec. 5-4-2) are unreachable for free-form answers under strict matching. QLoRA: `strict` (the model is trained to emit the exact class name). Both are reported |

Most of these can be changed with CLI flags (`--help` on each module); weight decay / warm-up, the frame min-gap, the retrieval weights and the distractor categories are constants in the code.

## 4. Datasets (`.data/`, git-ignored)

| Name | Exact source | Size | Token |
|---|---|---|---|
| `gtsrb` | Official archives at `sid.erda.dk` (`GTSRB_Final_Training_Images.zip` = 39,209 imgs, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`), size-verified (plus md5 for the two test archives) | 349 MB | no |
| `bddx` | `hf://datasets/javyduck/SafeAuto-BDDX`: `BDDX_Processed.tar` | 5.7 GB | no |
| `bddx-test` (optional, not used by the thesis) | same repo: `BDDX_Test.tar` (the 2,123-sample split) | 0.8 GB | no |
| `drivelm` | `hf://datasets/javyduck/SafeAuto-DriveLM`: `DriveLM_{train,val}.tar` + SafeAuto `drivelm_val_answers.json` and `conversation_drivelm_val.json` (pinned commit) | 1.6 GB | no |
| `drivelm-official` (optional) | `hf://datasets/OpenDriveLab/DriveLM` v1.1 nuScenes | 4.1 GB | **gated** |

```bash
bash scripts/download_datasets.sh --check | --list | <name ...>
```
Downloads resume: rerun the same command after an interruption. For the gated set, put `HF_TOKEN` in `.env` (see `.env.example`). `--check` with no names skips gated sets when no token is found, so it exits 0 when everything the thesis needs is reachable.

## 5. Layout

```
mmllm_ads/
  data/            dataset registry + downloader
  models/          deepseek.py (load/LoRA/generate), trainer.py (QLoRA loop)
  experiments/     gtsrb/  bddx/  drivelm/
  common/          paths, stats (Wilson CI, macro-F1, voting), utils (VRAM/latency meter)
  doctor.py  report.py
scripts/           setup_env, download_datasets, smoke_test, exp1..3, reproduce_all
tests/             CPU-only unit tests:  python -m unittest discover -s tests
```

## 6. What has been verified without a GPU

No packages were installed and no data was downloaded while writing this repo. The following was checked offline:
* CPU unit tests (`python -m unittest discover -s tests`; one skips without torch). The training loop's bookkeeping (loss log, multi-turn examples, resume) runs against torch stand-ins. The Wilson CIs reproduce the thesis's intervals exactly, and the seeded split gives 13,112 / 3,278.
* The BDD-X split, categories and MCQ builder were run on SafeAuto's real 16,390 annotations. Result: 13,112 / 3,278; every test item has 4 distinct same-category options; answer letters are balanced (A 809, B 853, C 813, D 803).
* The DriveLM loader and scorer were run on SafeAuto's real answer files: 685 / 799 key-frames, behaviour-question text identical to SafeAuto's, and a perfect predictor scores 685/685.
* The DeepSeek-VL chat template is byte-identical to upstream `get_prompt()`.
* The LoRA trainable-parameter count (7,569,408) matches the thesis.
* API usage was checked against the pinned transformers 4.38.2, peft 0.10.0 and DeepSeek-VL sources.

GPU code paths (model loading, training, generation) have **not** been executed. `deepseek.generate()` uses a manual greedy loop (only the last prefill position goes through `lm_head`, to keep 6-view DriveLM prompts inside 6 GB); it should give the same text as `language_model.generate(do_sample=False)`, which is worth spot-checking on a few GTSRB images. Run `bash scripts/smoke_test.sh` first.

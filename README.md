# MMLLM_ADS_research

Reproduction code for the thesis **"How far can a lightweight, general-purpose MLLM
(DeepSeek-VL-1.3B) support decision-making in Automated Driving Systems under a 6 GB VRAM
budget?"** The structure follows [SafeAuto](https://github.com/AI-secure/SafeAuto) (ICML 2025),
whose BDD-X / DriveLM releases and evaluation protocol the thesis reuses.

| Level | Experiment | Data | Reference | Thesis headline |
|---|---|---|---|---|
| L1 understanding (Ch.5) | Traffic-sign recognition, 43 classes | GTSRB 39,209 / 12,630 | ViT-Base/16 | zero-shot 21.9% → QLoRA **92.6%** (ViT 93.0%) |
| L2 interpretation (Ch.6) | LightRAG-Driver on **BDD-X-MCQ** | BDD-X (SafeAuto), 13,112 / 3,278 | LLaVA-7B-v1.5 q4_0 | **70.68%** at 2.5 GB (LLaVA 49.14%) |
| L3 action selection (Ch.7) | DriveLM-nuScenes Graph VQA | 4,072 / 799 key-frames | own zero-shot | behaviour acc. **~0.26** |

## 1. Setup (GPU machine)

Linux, NVIDIA GPU with at least 6 GB (the thesis used an RTX 2060 6 GB), CUDA 12 driver, Python 3.10–3.12.

```bash
bash scripts/setup_env.sh          # uv sync --extra exp, nltk data, prefetch model weights, then doctor
bash scripts/download_datasets.sh  # gtsrb + bddx + drivelm -> .data/ (~8.4 GB, resumable)
python -m mmllm_ads.doctor         # checks packages, GPU and data
bash scripts/smoke_test.sh         # every pipeline on a few samples (~15 min)
```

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

Each run writes `results/<exp>/<setting>/{metrics.json,predictions.jsonl}`. Adapters are saved to `checkpoints/`.

### Experiment 1: GTSRB (`mmllm_ads/experiments/gtsrb`)
* Prompt (verbatim): `<image>\nWhat does this traffic sign mean ?`, with the image first. Images are resized to 384 by the SigLIP processor. Decoding is greedy.
* QLoRA: 8-bit, LM only, r=8, α=16, dropout 0.05, targets q,k,v,o,gate,up,down_proj → 7,569,408 trainable parameters. The vision encoder and projector are frozen.
* Training: 2 epochs, batch 1, AdamW with weight decay, peak LR 1e-4 with cosine decay.
* Zero-shot is scored on a balanced subset of 215 images (5 per class, seed 42). QLoRA and ViT are scored on all 12,630 test images.
* Metrics: Top-1, Macro-F1, mean latency, peak VRAM and Wilson 95% CIs. Answers are matched to class names in two ways: `strict` (the full class name appears) and `lenient` (keyword aliases, for free-form zero-shot answers).

### Experiment 2: BDD-X-MCQ / LightRAG-Driver (`mmllm_ads/experiments/bddx`)
* `prepare`: SafeAuto BDD-X data, with SafeAuto's 11 broken clips dropped. Split 80/20 by clip with seed 42 (13,112 / 3,278).
* Each justification becomes 4 options: the correct one plus 3 distractors from the same action category, taken from other clips. The options are shuffled.
* Frames are cached once per clip: 4 chosen by sensor signals, 4 uniform, and 2 for the open-ended run.
* Retrieval: Sentence-BERT `all-mpnet-base-v2` with a FAISS index, top-3 text-only (action, justification) examples, training split only.
* Inference: all 6 pairs of the 4 frames. Options are re-shuffled for each pair, the model answers with one letter, and the 6 answers are combined by majority vote.
* Training: 8-bit QLoRA (same LoRA config), 3 epochs, LR 1e-4, batch 1 with gradient accumulation 4. The loss covers only the answer letter.
* Presets in `run.py --setting` map to the rows of Tables 10 and 11: `zs_4f, zs_4f_rag, zs_full, ft_4f, ft_4f_rag, ft_uniform_pairs, ft_full`.
* `llava_baseline.py`: `llava:7b-v1.5-q4_0` through Ollama, zero-shot, same retrieval + pairs + voting pipeline.
* `run.py open` (Table 12): frozen model, free-form justification. Five prompt variants, 1 or 2 frames, optional colour+lexical retrieval. Scored with BLEU-1..4, ROUGE-L and METEOR.

### Experiment 3: DriveLM Graph VQA (`mmllm_ads/experiments/drivelm`)
* 4-bit model; QLoRA on the LM only (r=8, α=16, dropout 0.05); vision frozen. Batch 1 with gradient accumulation, AdamW.
* Input: the 6 nuScenes camera views. Evaluation: the SafeAuto behaviour question on each of the 799 val key-frames, using `drivelm_val_answers.json` (4 options, 25% chance).
* Reports SafeAuto accuracy (unparsable answers skipped), strict accuracy (unparsable counted wrong), and speed and steering sub-accuracies.

## 3. Assumptions where the thesis is not explicit

| Item | Choice here |
|---|---|
| Exact MCQ / open-ended prompt wording (`p_natural`, `p_best_native`) | Fixed templates in `bddx/prompts.py` |
| Action categories used to pick distractors | Keyword rules in `bddx/data.py::CATEGORIES` |
| Steering and brake signals for frame selection | SafeAuto BDD-X provides speed, course and acceleration. Steering is taken as \|Δcourse\| and braking as max(0, −acceleration). Each is normalised per clip, then summed. |
| Minimum gap between selected frames | n_frames / 8 |
| Training input for BDD-X-MCQ | One random sensor-selected pair per sample per epoch, the same form as at inference |
| ViT-B/16 hyper-parameters | `google/vit-base-patch16-224`, 3 epochs, LR 5e-5, batch 32 |
| DriveLM epochs and QA sampling | 3 epochs, ≤8 QA pairs per key-frame per epoch (the behaviour question always included), gradient accumulation 8 |
| Open-ended (Table 12): single frame for the 1-frame rows | highest sensor-score frame among the 16 uniform samples |
| Open-ended: `p_natural` / `p_best_native` text | thesis names them only ("long question", "detailed instructions"); wording in `bddx/prompts.py` |
| Open-ended retrieval similarity functions | cosine on the 192-d colour signature, Jaccard on action words (weights 0.7 / 0.3 as in the thesis) |
| Open-ended evaluation sample, max tokens | full internal test split (3,278), 48 new tokens |
| Weight decay, warm-up | 0.01, 3% |

All of these can be changed with CLI flags (`--help` on each module).

## 4. Datasets (`.data/`, git-ignored)

| Name | Exact source | Size | Token |
|---|---|---|---|
| `gtsrb` | Official archives at `sid.erda.dk` (`GTSRB-Training_fixed.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip`), md5-verified | 264 MB | no |
| `bddx` | `hf://datasets/javyduck/SafeAuto-BDDX`: `BDDX_Processed.tar`, `BDDX_Test.tar` | 6.5 GB | no |
| `drivelm` | `hf://datasets/javyduck/SafeAuto-DriveLM`: `DriveLM_{train,val}.tar` + SafeAuto `drivelm_val_answers.json` | 1.6 GB | no |
| `drivelm-official` (optional) | `hf://datasets/OpenDriveLab/DriveLM` v1.1 nuScenes | 4.1 GB | **gated** |

```bash
bash scripts/download_datasets.sh --check | --list | <name ...>
```
Downloads resume: rerun the same command after an interruption. For the gated set, put `HF_TOKEN` in `.env` (see `.env.example`).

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

"""Experiment 2 (Ch.6): environment interpretation, LightRAG-Driver on BDD-X-MCQ.

  python -m mmllm_ads.experiments.bddx.run train                         # QLoRA 8-bit, 3 ep, accum 4
  python -m mmllm_ads.experiments.bddx.run eval --setting zs_full        # Table 10/11 rows, see SETTINGS
  python -m mmllm_ads.experiments.bddx.run eval --setting ft_full --adapter checkpoints/bddx_qlora/final
  python -m mmllm_ads.experiments.bddx.run open --variant why --n-frames 2 --retrieval   # Table 12
"""

from __future__ import annotations

import argparse
import json
import random
import time
import zlib
from collections import Counter
from pathlib import Path

from ...common.paths import CHECKPOINTS, PROCESSED, RESULTS
from ...common.stats import majority_vote, summary
from ...common.utils import Meter, read_jsonl, run_info, seed_everything, write_json, write_jsonl
from .data import LETTERS, parse_letter, shuffle_options
from .frames import all_pairs
from .prompts import OPEN_PROMPTS, mcq_prompt, open_prompt

DATA = PROCESSED / "bddx"


def prep_limit_suffix(data_dir=None) -> str:
    """'' for a full prepare; '_limitprepN' if the split came from `prepare --limit N` (e.g. the
    smoke test). The suffix keeps such results out of SUMMARY.md and out of exp2_bddx.sh's
    skip-if-done check, which would otherwise keep a ~40-sample result for good."""
    path = (data_dir or DATA) / "prep_meta.json"
    if not path.exists():
        return ""
    n = json.loads(path.read_text()).get("limit")
    if not n:
        return ""
    print(f"[bddx] WARNING: {path.parent} was prepared with --limit {n}; results are tagged "
          f"_limitprep{n}. Rerun `python -m mmllm_ads.experiments.bddx.prepare` for the full split.")
    return f"_limitprep{n}"


# name -> (needs adapter, frames, mode, retrieval, thesis accuracy %)
SETTINGS = {
    "zs_4f":            (False, "uniform", "single4", False, 36.0),
    "zs_4f_rag":        (False, "uniform", "single4", True, 40.0),
    "zs_full":          (False, "sensor", "pairs", True, 54.0),
    "ft_4f":            (True, "uniform", "single4", False, 40.0),
    "ft_4f_rag":        (True, "uniform", "single4", True, 38.0),   # ablation Table 11 row 1
    "ft_uniform_pairs": (True, "uniform", "pairs", True, 52.0),     # ablation Table 11 row 2
    "ft_full":          (True, "sensor", "pairs", True, 70.68),     # LightRAG-Driver
}


def _imgs(paths):
    from PIL import Image

    return [Image.open(p).convert("RGB") for p in paths]


def _rng(rec_id: str, k: int) -> random.Random:
    return random.Random(zlib.crc32(f"{rec_id}:{k}".encode()))


# --------------------------------------------------------------------------- MCQ inference (model-agnostic)
def run_mcq(predict, recs, frames: str, mode: str, retrieval: bool, placeholders: bool = True):
    """predict(content, images) -> str. Returns per-sample rows and aggregate metrics."""
    rows, pair_t, sample_t = [], [], []
    for n, r in enumerate(recs):
        imgs = _imgs(r["frames"][frames])
        ex = r.get("rag", []) if retrieval else []
        t0 = time.perf_counter()
        if mode == "single4":
            text = predict(mcq_prompt(r["action"], r["options"], ex, 4, placeholders), imgs)
            letter = parse_letter(text, r["options"])
            final = r["options"][LETTERS.index(letter)] if letter and LETTERS.index(letter) < len(r["options"]) else None
            votes, raw = [final], [text]
        else:
            votes, raw = [], []
            for k, (i, j) in enumerate(all_pairs(4)):
                opts, _ = shuffle_options(r["options"], r["answer"], _rng(r["id"], k))
                t1 = time.perf_counter()
                text = predict(mcq_prompt(r["action"], opts, ex, 2, placeholders), [imgs[i], imgs[j]])
                pair_t.append(time.perf_counter() - t1)
                letter = parse_letter(text, opts)
                votes.append(opts[LETTERS.index(letter)] if letter and LETTERS.index(letter) < len(opts) else None)
                raw.append(text)
            final = majority_vote(votes)
        sample_t.append(time.perf_counter() - t0)
        top = Counter(v for v in votes if v).most_common(1)
        rows.append({"id": r["id"], "correct": final == r["justification"], "final": final,
                     "gt": r["justification"], "votes": votes, "raw": raw,
                     "top_votes": top[0][1] if top else 0})
        if n % 100 == 0:
            acc = sum(x["correct"] for x in rows) / len(rows)
            print(f"[{n}/{len(recs)}] running acc={acc:.4f}", flush=True)

    res = summary(sum(x["correct"] for x in rows), len(rows))
    res["mean_sample_latency_s"] = sum(sample_t) / len(sample_t)
    if pair_t:
        res["mean_pair_latency_s"] = sum(pair_t) / len(pair_t)
        res["unanimous_frac"] = sum(x["top_votes"] == 6 for x in rows) / len(rows)
        res["clear_majority_frac"] = sum(4 <= x["top_votes"] < 6 for x in rows) / len(rows)
    res["unparsed_answers"] = sum(v is None for x in rows for v in x["votes"])
    return rows, res


def cmd_eval(a):
    from ...models import deepseek

    need_adapter, frames, mode, retrieval, thesis = SETTINGS[a.setting]
    if need_adapter and not a.adapter:
        raise SystemExit(f"setting {a.setting} needs --adapter")
    recs = read_jsonl(DATA / "test.jsonl")[: a.limit or None]
    vlm = deepseek.load(bits=a.bits, adapter=a.adapter if need_adapter else None)
    meter = Meter()

    def predict(content, images):
        return deepseek.generate(vlm, content, images, max_new_tokens=a.max_new_tokens)

    rows, res = run_mcq(predict, recs, frames, mode, retrieval)
    res.update(setting=a.setting, thesis_accuracy_pct=thesis, frames=frames, mode=mode,
               retrieval=retrieval, efficiency=meter.report(), bits=a.bits,
               adapter=a.adapter if need_adapter else None, seed=a.seed, max_new_tokens=a.max_new_tokens)
    res.update(run_info(a))
    out = RESULTS / "bddx" / (a.setting + (f"_limit{a.limit}" if a.limit else "") + prep_limit_suffix())
    write_jsonl(out / "predictions.jsonl", rows)
    write_json(out / "metrics.json", res)
    print(res)


# --------------------------------------------------------------------------- training
def cmd_train(a):
    from ...models import deepseek
    from ...models.trainer import TrainConfig, train

    recs = read_jsonl(DATA / "train.jsonl")[: a.limit or None]
    print(f"[bddx] training samples: {len(recs)} (thesis: 13,112)")
    suffix = prep_limit_suffix()
    if suffix and Path(a.out) == CHECKPOINTS / "bddx_qlora":  # keep exp2's adapter path clean
        a.out = CHECKPOINTS / ("bddx_qlora" + suffix)
        print(f"[bddx] adapter goes to {a.out}")
    vlm = deepseek.add_lora(deepseek.load(bits=a.bits, gradient_checkpointing=True))
    pairs = all_pairs(4)

    def epoch_iter(epoch):
        order = recs[:]
        rng = random.Random(a.seed + epoch)
        rng.shuffle(order)
        for r in order:
            i, j = rng.choice(pairs)  # same input form as inference: one sensor-selected pair
            imgs = _imgs([r["frames"]["sensor"][i], r["frames"]["sensor"][j]])
            opts, ans = shuffle_options(r["options"], r["answer"], rng)
            # loss on the answer letter only (all other tokens = -100)
            yield mcq_prompt(r["action"], opts, r.get("rag", []), 2), imgs, ans, False

    cfg = TrainConfig(out_dir=str(a.out), epochs=a.epochs, lr=a.lr, grad_accum=a.grad_accum,
                      max_steps=a.max_steps, seed=a.seed, resume=a.resume,
                      log_every=a.log_every)
    train(vlm, epoch_iter, len(recs), cfg)


# --------------------------------------------------------------------------- open-ended (Table 12)
def cmd_open(a):
    from ...models import deepseek
    from .metrics_text import caption_metrics

    recs = read_jsonl(DATA / "test.jsonl")[: a.limit or None]
    vlm = deepseek.load(bits=a.bits)  # frozen, no adapter
    meter, rows = Meter(), []
    for n, r in enumerate(recs):
        paths = r["frames"]["open1"] if a.n_frames == 1 else r["frames"]["open2"]
        ex = r.get("rag_open", []) if a.retrieval else []
        with meter.time():
            text = deepseek.generate(vlm, open_prompt(a.variant, r["action"], ex, len(paths)),
                                     _imgs(paths), max_new_tokens=a.max_new_tokens)
        rows.append({"id": r["id"], "action": r["action"], "pred": text, "ref": r["justification"]})
        if n % 200 == 0:
            print(f"[{n}/{len(recs)}] {r['action']!r} -> {text!r}", flush=True)
    res = caption_metrics([x["pred"] for x in rows], [x["ref"] for x in rows])
    res.update(variant=a.variant, n_frames=a.n_frames, retrieval=a.retrieval, n=len(rows),
               efficiency=meter.report(), bits=a.bits, seed=a.seed, max_new_tokens=a.max_new_tokens)
    res.update(run_info(a))
    tag = (f"open_{a.variant}_{a.n_frames}f" + ("_rag" if a.retrieval else "")
           + (f"_limit{a.limit}" if a.limit else "") + prep_limit_suffix())
    write_jsonl(RESULTS / "bddx" / tag / "predictions.jsonl", rows)
    write_json(RESULTS / "bddx" / tag / "metrics.json", res)
    print(res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "eval", "open"])
    p.add_argument("--setting", choices=list(SETTINGS), default="ft_full")
    p.add_argument("--adapter")
    p.add_argument("--bits", type=int, default=None, help="default: 8 (train/eval), 16 (open)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--log-every", type=int, default=50, help="train: log loss/acc every N updates")
    p.add_argument("--resume", action="store_true", help="train: continue after the last completed epoch")
    p.add_argument("--max-new-tokens", type=int, default=None, help="default: 4 (eval), 48 (open)")
    p.add_argument("--variant", choices=list(OPEN_PROMPTS), default="why")
    p.add_argument("--n-frames", type=int, choices=[1, 2], default=1)
    p.add_argument("--retrieval", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=CHECKPOINTS / "bddx_qlora")
    a = p.parse_args()
    if a.bits is None:
        a.bits = 16 if a.cmd == "open" else 8
    if a.max_new_tokens is None:
        a.max_new_tokens = 48 if a.cmd == "open" else 4
    seed_everything(a.seed)
    {"train": cmd_train, "eval": cmd_eval, "open": cmd_open}[a.cmd](a)


if __name__ == "__main__":
    main()

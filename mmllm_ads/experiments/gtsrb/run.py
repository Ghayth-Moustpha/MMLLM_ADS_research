"""Experiment 1 (Ch.5): environment understanding on GTSRB with DeepSeek-VL-1.3B.

  python -m mmllm_ads.experiments.gtsrb.run zeroshot            # 215-img balanced subset (Table 9 row 1)
  python -m mmllm_ads.experiments.gtsrb.run train               # QLoRA 8-bit, 2 epochs, lr 1e-4 cosine
  python -m mmllm_ads.experiments.gtsrb.run eval --adapter checkpoints/gtsrb_qlora/final   # 12,630 test imgs
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

from ...common.paths import CHECKPOINTS, RESULTS
from ...common.stats import macro_f1, summary
from ...common.utils import Meter, run_info, seed_everything, write_json, write_jsonl
from .data import CLASS_NAMES, PROMPT, balanced_subset, match_lenient, match_strict, test_items, train_items


def _open(path):
    from PIL import Image

    return Image.open(path).convert("RGB")


def per_class_counts(rows, mode: str) -> dict:
    """{class name: "correct/total"} under the given matcher ("strict" or "lenient")."""
    hit, tot = Counter(), Counter()
    for r in rows:
        tot[r["label"]] += 1
        hit[r["label"]] += r[f"pred_{mode}"] == r["label"]
    return {CLASS_NAMES[c]: f"{hit[c]}/{tot[c]}" for c in sorted(tot)}


def evaluate(args, items, tag: str):
    from ...models import deepseek

    vlm = deepseek.load(bits=args.bits, adapter=args.adapter)
    meter, rows = Meter(), []
    for i, (path, label) in enumerate(items):
        img = _open(path)
        with meter.time():
            ans = deepseek.generate(vlm, PROMPT, [img], max_new_tokens=args.max_new_tokens)
        ps, pl = match_strict(ans), match_lenient(ans)
        n_tok = len(vlm.tokenizer.encode(ans, add_special_tokens=False))  # re-tokenised answer length
        rows.append({"path": path, "label": label, "answer": ans, "answer_tokens": n_tok,
                     "pred_strict": ps, "pred_lenient": pl})
        if i % 200 == 0:
            print(f"[{i}/{len(items)}] gt={CLASS_NAMES[label]!r} ans={ans!r}", flush=True)

    y = [r["label"] for r in rows]
    res = {"setting": tag, "n": len(rows)}
    for mode in ("strict", "lenient"):
        p = [r[f"pred_{mode}"] if r[f"pred_{mode}"] is not None else -1 for r in rows]
        res[mode] = summary(sum(a == b for a, b in zip(y, p)), len(y),
                            macro_f1=macro_f1(y, p, labels=list(range(43))))
    for mode in ("strict", "lenient"):
        res[f"per_class_{mode}"] = per_class_counts(rows, mode)
    res["efficiency"] = meter.report()
    res["answer_tokens_mean"] = sum(r["answer_tokens"] for r in rows) / max(1, len(rows))
    res.update(run_info(args))
    out = RESULTS / "gtsrb" / tag
    write_jsonl(out / "predictions.jsonl", rows)
    write_json(out / "metrics.json", res)
    print({k: res[k] for k in ("strict", "lenient", "efficiency")})


def cmd_train(args):
    from ...models import deepseek
    from ...models.trainer import TrainConfig, train

    items = train_items()
    print(f"[gtsrb] train images: {len(items)} (thesis: 39,209)")
    vlm = deepseek.add_lora(deepseek.load(bits=args.bits, gradient_checkpointing=True))

    def epoch_iter(epoch):
        order = items[:]
        random.Random(args.seed + epoch).shuffle(order)
        for path, label in order:
            yield PROMPT, [_open(path)], CLASS_NAMES[label], True

    cfg = TrainConfig(out_dir=str(args.out), epochs=args.epochs, lr=args.lr, grad_accum=args.grad_accum,
                      max_steps=args.max_steps, seed=args.seed, resume=args.resume,
                      log_every=args.log_every)
    train(vlm, epoch_iter, len(items), cfg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["zeroshot", "train", "eval"])
    p.add_argument("--bits", type=int, default=8)
    p.add_argument("--adapter")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--log-every", type=int, default=50, help="train: log loss/acc every N updates")
    p.add_argument("--resume", action="store_true", help="train: continue after the last completed epoch")
    p.add_argument("--limit", type=int, help="evaluate on the first N items only (smoke test)")
    p.add_argument("--full", action="store_true", help="zeroshot on the full test set instead of the 215 subset")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="default: 512 for zeroshot (DeepSeek-VL's upstream default; stops at EOS), "
                        "32 for eval (the fine-tuned model emits a short class name + EOS)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=CHECKPOINTS / "gtsrb_qlora")
    a = p.parse_args()
    if a.max_new_tokens is None:
        a.max_new_tokens = 512 if a.cmd == "zeroshot" else 32
    seed_everything(a.seed)

    if a.cmd == "train":
        return cmd_train(a)
    items = test_items()
    print(f"[gtsrb] test images: {len(items)} (thesis: 12,630)")
    if a.cmd == "zeroshot":
        a.adapter = None
        items = items if a.full else balanced_subset(items, 5, a.seed)
        tag = "zeroshot_full" if a.full else "zeroshot_subset215"
    else:
        if not a.adapter:
            p.error("eval needs --adapter")
        tag = "qlora"
    if a.limit:
        items = items[: a.limit]
        tag += f"_limit{a.limit}"
    evaluate(a, items, tag)


if __name__ == "__main__":
    main()

"""Experiment 3 (Ch.7): limits of multi-level reasoning on DriveLM-nuScenes Graph VQA.

  python -m mmllm_ads.experiments.drivelm.run eval                      # zero-shot
  python -m mmllm_ads.experiments.drivelm.run train                     # language-only QLoRA, 4-bit
  python -m mmllm_ads.experiments.drivelm.run eval --adapter checkpoints/drivelm_qlora/final

Metric: high-level behaviour accuracy (SafeAuto protocol, <=799 val questions, chance 25%).
Thesis: zero-shot "very low", language-only QLoRA ~0.26.
Unspecified in the thesis (our defaults): epochs=3, <=8 QA pairs per key-frame per epoch
(the behaviour question always included), all 6 cameras.

--protocol safeauto follows SafeAuto's conversations instead (thesis L9584: "SafeAuto default
setup"): train on the safe-actions + behaviour turns of frames with a 6-step future, and at
eval ask the safe-actions question first, then the behaviour question in the same chat.
"""

from __future__ import annotations

import argparse
import random

from ...common.paths import CHECKPOINTS, RESULTS
from ...common.stats import summary
from ...common.utils import Meter, run_info, seed_everything, write_json, write_jsonl
from .data import (CAMS, get_option, load_train, load_val_behavior, parse_option_letter, prompt,
                   resolve_images, safeauto_prior_questions, safeauto_val_conversations, split_speed_course)


def _imgs(paths, size: int | None):
    from PIL import Image

    ims = [Image.open(p).convert("RGB") for p in paths]
    return [i.resize((size, size)) for i in ims] if size else ims


def cmd_train(a):
    from ...models import deepseek
    from ...models.trainer import TrainConfig, train

    frames = load_train()
    if a.protocol == "safeauto":  # SafeAuto keeps only frames with a full 6-step future
        frames = [f for f in frames if f["full_future"] and f["qa_safeauto"]]
    frames = frames[: a.limit or None]
    print(f"[drivelm] train key-frames: {len(frames)} (thesis: 4,072; SafeAuto conversations: 3,447)")
    vlm = deepseek.add_lora(deepseek.load(bits=a.bits, gradient_checkpointing=True))
    types = set(a.qa_types)

    def epoch_iter(epoch):
        rng = random.Random(a.seed + epoch)
        order = frames[:]
        rng.shuffle(order)
        for fr in order:
            if a.protocol == "safeauto":  # SafeAuto conversation: safe actions -> behaviour
                imgs = _imgs(resolve_images(fr["images"], a.cams), a.image_size)
                hist = []
                for _, q, ans in fr["qa_safeauto"]:
                    c = q if hist else prompt(q, a.cams)
                    yield c, imgs, ans, True, list(hist)
                    hist.append((c, ans))
                continue
            qa = [x for x in fr["qa"] if x[0] in types]
            beh = [x for x in qa if x[0] == "behavior"]
            rest = [x for x in qa if x[0] != "behavior"]
            rng.shuffle(rest)
            pick = (beh + rest)[: a.max_qa_per_frame]
            imgs = _imgs(resolve_images(fr["images"], a.cams), a.image_size)
            for _, q, ans in pick:
                yield prompt(q, a.cams), imgs, ans, True

    if a.protocol == "safeauto":
        n = sum(len(f["qa_safeauto"]) for f in frames)
    else:
        n = sum(min(a.max_qa_per_frame, len([x for x in f["qa"] if x[0] in types])) for f in frames)
    cfg = TrainConfig(out_dir=str(a.out), epochs=a.epochs, lr=a.lr, grad_accum=a.grad_accum,
                      max_steps=a.max_steps, seed=a.seed, resume=a.resume,
                      log_every=a.log_every)
    train(vlm, epoch_iter, n, cfg)


def cmd_eval(a):
    from ...models import deepseek

    items = load_val_behavior(subset=a.subset)[: a.limit or None]
    print(f"[drivelm] val behaviour questions: {len(items)} (subset={a.subset}; SafeAuto: 685, all: 799)")
    vlm = deepseek.load(bits=a.bits, adapter=a.adapter)
    convs = safeauto_val_conversations() if a.protocol == "safeauto" else {}
    meter, rows = Meter(), []
    for n, it in enumerate(items):
        imgs = _imgs(resolve_images(it["images"], a.cams), a.image_size)
        hist = []
        with meter.time():  # per key-frame, incl. the earlier turns of the SafeAuto conversation
            for q in safeauto_prior_questions(convs.get(it["key"])):
                c = q if hist else prompt(q, a.cams)
                hist.append((c, deepseek.generate(vlm, c, imgs, max_new_tokens=a.prior_max_new_tokens,
                                                  history=hist)))
            c = it["Q"] if hist else prompt(it["Q"], a.cams)
            ans = deepseek.generate(vlm, c, imgs, max_new_tokens=a.max_new_tokens, history=hist)
        rows.append({"key": it["key"], "gt": it["A"], "answer": ans, "pred": parse_option_letter(ans),
                     "question": it["Q"], "prior_turns": [x[1] for x in hist]})
        if n % 100 == 0:
            print(f"[{n}/{len(items)}] gt={it['A']} ans={ans!r}", flush=True)

    parsed = [r for r in rows if r["pred"]]
    correct = sum(r["pred"] == r["gt"] for r in parsed)
    sp = co = 0
    for r in parsed:
        g = split_speed_course(get_option(r["question"], r["gt"]) or "")
        p = split_speed_course(get_option(r["question"], r["pred"]) or "")
        sp += g[0] == p[0]
        co += g[1] == p[1]
    res = {
        "setting": "qlora_language_only" if a.adapter else "zeroshot",
        "behavior_safeauto": summary(correct, len(parsed)),  # SafeAuto: unparsable answers skipped
        "behavior_strict": summary(correct, len(rows)),  # unparsable counted wrong
        "speed_acc": sp / len(parsed) if parsed else 0.0,
        "steering_acc": co / len(parsed) if parsed else 0.0,
        "unparsed": len(rows) - len(parsed),
        "cams": a.cams, "subset": a.subset, "protocol": a.protocol, "efficiency": meter.report(),
        "thesis_qlora_accuracy": 0.26,
    }
    res.update(run_info(a))
    tag = (res["setting"] + ("" if a.subset == "safeauto" else f"_{a.subset}")
           + ("" if a.protocol == "single" else f"_{a.protocol}") + (f"_limit{a.limit}" if a.limit else ""))
    write_jsonl(RESULTS / "drivelm" / tag / "predictions.jsonl", rows)
    write_json(RESULTS / "drivelm" / tag / "metrics.json", res)
    print(res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "eval"])
    p.add_argument("--adapter")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--cams", nargs="+", default=CAMS, choices=CAMS)
    p.add_argument("--image-size", type=int, default=None, help="optional pre-resize (processor resizes to 384)")
    p.add_argument("--qa-types", nargs="+", default=["perception", "prediction", "planning", "behavior"])
    p.add_argument("--max-qa-per-frame", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--log-every", type=int, default=50, help="train: log loss/acc every N updates")
    p.add_argument("--resume", action="store_true", help="train: continue after the last completed epoch")
    p.add_argument("--max-new-tokens", type=int, default=512,
                   help="SafeAuto eval_custom_predsig_drivelm.py default; generation stops at EOS, "
                        "and the option letter is parsed from the whole answer")
    p.add_argument("--subset", choices=["safeauto", "all"], default="safeauto",
                   help="safeauto = SafeAuto's 685 evaluated key-frames (thesis protocol); all = 799")
    p.add_argument("--protocol", choices=["single", "safeauto"], default="single",
                   help="single: behaviour question asked alone, training on <=8 QA of all types; "
                        "safeauto: SafeAuto conversations (safe-actions turn, then behaviour)")
    p.add_argument("--prior-max-new-tokens", type=int, default=512,
                   help="safeauto protocol: tokens for the model's own safe-actions answer "
                        "(SafeAuto uses the same 512 for every turn)")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None, help="default: checkpoints/drivelm_qlora "
                   "(drivelm_safeauto_qlora with --protocol safeauto)")
    a = p.parse_args()
    if a.out is None:
        a.out = CHECKPOINTS / ("drivelm_qlora" if a.protocol == "single" else f"drivelm_{a.protocol}_qlora")
    seed_everything(a.seed)
    {"train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Minimal QLoRA trainer shared by the three experiments.

Batch size 1 + gradient accumulation, AdamW (weight decay), cosine decay of the LR,
fp16 autocast. Logs loss / answer-token accuracy / peak VRAM / wall time, which are
the quantities the thesis reports for its training curves.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import torch

from ..common.utils import write_json
from .deepseek import VLM, build_train_inputs

# A training example: (prompt content with <image_placeholder>s, list[PIL.Image], answer, add_eos)
Example = tuple[str, list, str, bool]


@dataclass
class TrainConfig:
    out_dir: str
    epochs: int = 2
    lr: float = 1e-4
    weight_decay: float = 0.01
    grad_accum: int = 1
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    log_every: int = 50
    max_steps: int | None = None  # for smoke tests
    seed: int = 42


def answer_loss(core, batch, labels):
    """Causal-LM loss on the supervised (answer) positions only.

    LlamaForCausalLM would materialise fp32 logits for every position (incl. 576 image
    tokens per image: ~1.4 GB for 6 DriveLM views), which does not fit the 6 GB budget.
    Running the decoder and projecting only the answer positions through lm_head gives the
    identical loss at a fraction of the memory.
    """
    lm = core.language_model
    emb = core.prepare_inputs_embeds(**batch)
    hidden = lm.model(inputs_embeds=emb, attention_mask=batch.attention_mask, use_cache=False)[0]
    tgt = labels[:, 1:]
    pos = (tgt != -100).nonzero(as_tuple=True)
    if pos[0].numel() == 0:
        raise ValueError("no supervised tokens in example (answer masked out?)")
    logits = lm.lm_head(hidden[:, :-1][pos]).float()
    y = tgt[pos]
    loss = torch.nn.functional.cross_entropy(logits, y)
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


def train(vlm: VLM, examples_for_epoch: Callable[[int], Iterable[Example]], n_examples: int,
          cfg: TrainConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, core = vlm.model, vlm.core
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    from transformers import get_cosine_schedule_with_warmup

    total_updates = cfg.epochs * math.ceil(n_examples / cfg.grad_accum)  # incl. flushed partial windows
    if cfg.max_steps:
        total_updates = min(total_updates, cfg.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_updates), total_updates)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    history, t0, step, update, win = [], time.time(), 0, 0, 0
    run_loss = run_acc = run_n = 0.0
    done = False
    for epoch in range(cfg.epochs):
        for content, images, answer, add_eos in examples_for_epoch(epoch):
            batch, labels = build_train_inputs(vlm, content, images, answer, add_eos)
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                loss_full, acc = answer_loss(core, batch, labels)
                loss = loss_full / cfg.grad_accum
            scaler.scale(loss).backward()
            run_acc += acc
            run_loss += loss_full.item()
            run_n += 1
            step += 1
            win += 1
            if win == cfg.grad_accum:
                win = 0
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                update += 1
                if update % cfg.log_every == 0:
                    rec = {"epoch": epoch, "update": update, "step": step,
                           "loss": run_loss / run_n, "acc": run_acc / run_n,
                           "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0}
                    if torch.cuda.is_available():
                        rec["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
                    history.append(rec)
                    print(rec, flush=True)
                    run_loss = run_acc = run_n = 0.0
                if cfg.max_steps and update >= cfg.max_steps:
                    done = True
                    break
        if win and not done:  # flush a partial accumulation window at epoch end
            scaler.unscale_(opt)
            for p_ in params:  # losses were divided by grad_accum, but only `win` were summed
                if p_.grad is not None:
                    p_.grad.mul_(cfg.grad_accum / win)
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            update += 1
            win = 0
        model.save_pretrained(out / f"epoch{epoch + 1}")
        if done:
            break
    model.save_pretrained(out / "final")
    summary = {"config": asdict(cfg), "updates": update, "examples_seen": step,
               "train_time_s": time.time() - t0, "history": history,
               "peak_vram_gb": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else None}
    write_json(out / "train_log.json", summary)
    model.eval()
    return summary

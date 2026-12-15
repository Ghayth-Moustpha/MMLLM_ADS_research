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


def train(vlm: VLM, examples_for_epoch: Callable[[int], Iterable[Example]], n_examples: int,
          cfg: TrainConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, core = vlm.model, vlm.core
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    from transformers import get_cosine_schedule_with_warmup

    total_updates = math.ceil(cfg.epochs * n_examples / cfg.grad_accum)
    if cfg.max_steps:
        total_updates = min(total_updates, cfg.max_steps)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup_ratio * total_updates), total_updates)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    history, t0, step, update = [], time.time(), 0, 0
    run_loss = run_acc = run_n = 0.0
    done = False
    for epoch in range(cfg.epochs):
        for content, images, answer, add_eos in examples_for_epoch(epoch):
            batch, labels = build_train_inputs(vlm, content, images, answer, add_eos)
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                emb = core.prepare_inputs_embeds(**batch)
                outp = core.language_model(inputs_embeds=emb, attention_mask=batch.attention_mask,
                                           labels=labels)
                loss = outp.loss / cfg.grad_accum
            scaler.scale(loss).backward()
            with torch.no_grad():  # answer-token accuracy ("batch accuracy" in the thesis curves)
                pred = outp.logits[:, :-1].argmax(-1)
                tgt = labels[:, 1:]
                m = tgt != -100
                run_acc += (pred[m] == tgt[m]).float().mean().item() if m.any() else 0.0
            run_loss += outp.loss.item()
            run_n += 1
            step += 1
            if step % cfg.grad_accum == 0:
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

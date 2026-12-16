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
# optionally followed by a history of earlier (user, assistant) turns (loss on the last answer only).
Example = tuple  # (str, list, str, bool[, list[tuple[str, str]]])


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
    resume: bool = False  # continue after the last completed epoch (needs <out_dir>/state.pt)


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


def _peak(prev: float = 0.0):
    if not torch.cuda.is_available():
        return None
    return max(prev, torch.cuda.max_memory_allocated() / 1024**3)


def _load_adapter(model, path: Path) -> None:
    """Load a saved LoRA adapter (save_pretrained output) into the live PEFT model in place."""
    from peft import set_peft_model_state_dict

    if (path / "adapter_model.safetensors").exists():
        from safetensors.torch import load_file

        sd = load_file(str(path / "adapter_model.safetensors"))
    else:
        sd = torch.load(path / "adapter_model.bin", map_location="cpu")
    set_peft_model_state_dict(model, sd)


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
    start_epoch, prev_peak = 0, 0.0
    state_f = out / "state.pt"
    if cfg.resume and state_f.exists():
        st = torch.load(state_f, map_location="cpu", weights_only=False)  # trusted file written by train()
        _load_adapter(model, out / f"epoch{st['epoch']}")
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_epoch, step, update, history = st["epoch"], st["step"], st["update"], st["history"]
        prev_peak = st.get("peak_vram_gb") or 0.0
        t0 = time.time() - st["train_time_s"]
        print(f"[resume] from epoch {start_epoch} (update {update}, step {step})", flush=True)
    elif cfg.resume:
        print(f"[resume] no {state_f}, starting from scratch", flush=True)
    done = bool(cfg.max_steps and update >= cfg.max_steps)  # resumed a run that already hit max_steps

    def _log(epoch: int, **extra) -> None:
        """Append the running mean since the last record to the history and reset it."""
        nonlocal run_loss, run_acc, run_n
        rec = {"epoch": epoch, "update": update, "step": step,
               "loss": run_loss / run_n, "acc": run_acc / run_n,
               "lr": sched.get_last_lr()[0], "elapsed_s": time.time() - t0, **extra}
        if torch.cuda.is_available():
            rec["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        history.append(rec)
        print(rec, flush=True)
        run_loss = run_acc = run_n = 0.0

    def _after_update(epoch: int) -> bool:
        """Count one optimizer update, log it at update 1 (the thesis's start-of-training point,
        L8110-8123) and every log_every; True once max_steps is reached.
        Shared by full windows and the epoch-end flush of a partial window."""
        nonlocal update
        update += 1
        if (update == 1 or update % cfg.log_every == 0) and run_n:
            _log(epoch)
        return bool(cfg.max_steps and update >= cfg.max_steps)

    for epoch in range(start_epoch, start_epoch if done else cfg.epochs):
        ep_steps, cut = 0, False
        for ex in examples_for_epoch(epoch):
            content, images, answer, add_eos = ex[:4]
            turns = ex[4] if len(ex) > 4 else ()  # earlier (user, assistant) turns; `history` is the log
            batch, labels = build_train_inputs(vlm, content, images, answer, add_eos, turns)
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                loss_full, acc = answer_loss(core, batch, labels)
                loss = loss_full / cfg.grad_accum
            scaler.scale(loss).backward()
            run_acc += acc
            run_loss += loss_full.item()
            run_n += 1
            step += 1
            ep_steps += 1
            win += 1
            if win == cfg.grad_accum:
                win = 0
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                if _after_update(epoch):
                    done, cut = True, True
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
            win = 0
            done = _after_update(epoch)  # same logging / max_steps cap as a full window
        # The epoch's last record is flagged epoch_end only if the whole epoch ran; one cut short by
        # max_steps is flagged truncated, so the report never shows a partial epoch as its end point.
        flag = {"truncated": True} if cut and ep_steps < n_examples else {"epoch_end": True}
        if run_n:  # end-of-epoch running mean
            _log(epoch, **flag)
        elif history and history[-1].get("epoch") == epoch and history[-1].get("update") == update:
            history[-1].update(flag)  # the last update was just logged (log_every); flag that record
        model.save_pretrained(out / f"epoch{epoch + 1}")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "step": step, "update": update, "history": history,
                    "train_time_s": time.time() - t0, "peak_vram_gb": _peak(prev_peak)}, state_f)
        if done:
            break
    model.save_pretrained(out / "final")
    summary = {"config": asdict(cfg), "updates": update, "examples_seen": step,
               "train_time_s": time.time() - t0, "history": history,
               "peak_vram_gb": _peak(prev_peak), "lora": getattr(vlm, "lora_info", None)}
    write_json(out / "train_log.json", summary)
    model.eval()
    return summary

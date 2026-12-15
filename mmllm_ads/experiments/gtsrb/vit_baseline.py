"""Specialised baseline (Ch.5): ViT-Base/16 (ImageNet pre-trained) fine-tuned on GTSRB.

The thesis does not list the ViT hyper-parameters; the defaults below are standard
fine-tuning values and are recorded in the output metrics.json.

  python -m mmllm_ads.experiments.gtsrb.vit_baseline --epochs 3
"""

from __future__ import annotations

import argparse
import time

import torch
from torch.utils.data import DataLoader, Dataset

from ...common.paths import CHECKPOINTS, RESULTS
from ...common.stats import macro_f1, summary
from ...common.utils import Meter, seed_everything, write_json
from .data import test_items, train_items


class GTSRBSet(Dataset):
    def __init__(self, items, processor):
        self.items, self.proc = items, processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image

        path, label = self.items[i]
        px = self.proc(Image.open(path).convert("RGB"), return_tensors="pt").pixel_values[0]
        return px, label


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/vit-base-patch16-224")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-dtype", choices=["fp32", "fp16"], default="fp32",
                   help="inference precision (thesis 0.36 GB is consistent with fp32 ViT-B weights)")
    a = p.parse_args()
    seed_everything(a.seed)
    from transformers import ViTForImageClassification, ViTImageProcessor, get_cosine_schedule_with_warmup

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = ViTImageProcessor.from_pretrained(a.model)
    model = ViTForImageClassification.from_pretrained(a.model, num_labels=43, ignore_mismatched_sizes=True).to(dev)
    tr = DataLoader(GTSRBSet(train_items(), proc), batch_size=a.batch_size, shuffle=True, num_workers=a.workers)
    te_items = test_items()
    te = DataLoader(GTSRBSet(te_items, proc), batch_size=1, num_workers=a.workers)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    total = a.epochs * len(tr)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        for i, (x, y) in enumerate(tr):
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = model(pixel_values=x, labels=y).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if i % 100 == 0:
                print(f"epoch {ep} it {i}/{len(tr)} loss {loss.item():.4f}", flush=True)
    train_time = time.time() - t0
    model.save_pretrained(CHECKPOINTS / "gtsrb_vit")

    # evaluation at batch size 1 -> per-image latency and peak VRAM comparable to the VLM.
    # Free the training state first (AdamW moments ~0.7 GB, grads) so the inference peak
    # counts only the model + activations.
    model.zero_grad(set_to_none=True)
    del opt, sched, scaler
    import gc

    gc.collect()
    half = dev == "cuda" and a.eval_dtype == "fp16"
    model.eval()
    if half:
        model.half()
    if dev == "cuda":
        torch.cuda.empty_cache()
    meter, y_true, y_pred = Meter(), [], []
    with torch.no_grad():
        for x, y in te:
            x = x.to(dev)
            if half:
                x = x.half()
            with meter.time():
                logits = model(pixel_values=x).logits
            y_pred.append(int(logits.argmax(-1)))
            y_true.append(int(y))
    res = summary(sum(a_ == b for a_, b in zip(y_true, y_pred)), len(y_true),
                  macro_f1=macro_f1(y_true, y_pred, labels=list(range(43))))
    res.update(efficiency=meter.report(), train_time_s=train_time, hparams=vars(a))
    write_json(RESULTS / "gtsrb" / "vit_base16" / "metrics.json", res)
    print(res)


if __name__ == "__main__":
    main()

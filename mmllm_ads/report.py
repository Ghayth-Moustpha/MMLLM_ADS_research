"""Collect results/*/*/metrics.json and checkpoints/*_qlora/train_log.json into
results/SUMMARY.md next to the thesis numbers. Smoke-test runs (`*_limitN`) are skipped.

  python -m mmllm_ads.report
"""

from __future__ import annotations

import json

from .common.paths import CHECKPOINTS, RESULTS

THESIS = {
    ("gtsrb", "zeroshot_subset215"): "Acc 21.9% [16.9, 27.9], ~2370 ms, 4.72 GB",
    ("gtsrb", "qlora"): "Acc 92.6% [92.1, 93.0], F1 0.927, ~769 ms, 4.49 GB",
    ("gtsrb", "vit_base16"): "Acc 93.0% [92.5, 93.4], F1 0.927, ~21 ms, 0.36 GB",
    ("bddx", "zs_4f"): "36.0%, 1.1 s",
    ("bddx", "zs_4f_rag"): "40.0%, 1.3 s",
    ("bddx", "zs_full"): "54.0%, 3.74 s",
    ("bddx", "ft_4f"): "40.0%, 1.2 s",
    ("bddx", "ft_4f_rag"): "38.0%, 1.2 s",
    ("bddx", "ft_uniform_pairs"): "52.0%, 3.74 s",
    ("bddx", "ft_full"): "70.68% [69.1, 72.2], 3.74 s/sample, 0.624 s/pair, 2.5 GB, unanimous 74.1%, clear-majority 19.3%",
    ("bddx", "llava7b_q4_0"): "49.14% [47.4, 50.9], 3.20 s, 4.1 GB",
    ("bddx", "open_action_1f"): "B1 10.24 R-L 10.80 M 7.75",
    ("bddx", "open_action_justification_1f"): "B1 13.00 R-L 13.71 M 10.04",
    ("bddx", "open_p_natural_1f"): "B1 15.64 R-L 15.85 M 12.76",
    ("bddx", "open_p_best_native_1f"): "B1 15.47 R-L 16.36 M 12.38",
    ("bddx", "open_why_1f"): "B1 19.94 R-L 20.33 M 16.38",
    ("bddx", "open_why_2f"): "B1 20.75 R-L 20.98 M 17.17",
    ("bddx", "open_why_2f_rag"): "B1 25.18 B2 20.52 B3 19.36 B4 18.98 R-L 26.36 M 21.16",
    ("drivelm", "zeroshot"): "very low",
    ("drivelm", "qlora_language_only"): "~0.26 behaviour acc",
}

# chance level per experiment (thesis L7735-7744; Table 10 row "random guess 25.0")
CHANCE = {"gtsrb": 1 / 43, "bddx": 0.25, "drivelm": 0.25}

# training cost (thesis: GTSRB L8065-8073, BDD-X ~L8890-8905, DriveLM ~L9639)
THESIS_TRAIN = {
    "gtsrb": "19.5 h, ~5.4 GB peak; loss 2.47 -> 0.025 (ep1) -> 0.010 (ep2), acc 0.728 -> 0.992 -> 0.997; "
             "7,569,408 / 1,205,810,176 trainable (0.63%)",
    "bddx": "~12 h, ~5.6 GB",
    "drivelm": "~5.8 GB peak",
}


def headline_mode(m: dict) -> tuple[str, str]:
    """GTSRB headline matcher: lenient (alias) for zero-shot free-form answers, strict otherwise.

    The thesis's zero-shot per-class counts (e.g. Speed limit 50 km/h 5/5, Bicycles crossing 5/5)
    are only reachable with alias matching; the QLoRA model outputs exact class names, so strict
    is used there. Returns (headline, secondary).
    """
    if str(m.get("setting", "")).startswith("zeroshot"):
        return "lenient", "strict"
    return "strict", "lenient"


def _fmt(m: dict) -> str:
    def acc(d):
        lo, hi = d["wilson95"]
        return f"{100 * d['accuracy']:.2f}% [{100 * lo:.1f}, {100 * hi:.1f}] (n={d['total']})"

    parts = []
    if "lenient" in m:
        key, other = headline_mode(m)
        parts += [f"Acc {acc(m[key])} ({key})", f"F1 {m[key]['macro_f1']:.3f}",
                  f"{other} {100 * m[other]['accuracy']:.1f}%"]
    elif "behavior_safeauto" in m:
        parts += [f"Beh {acc(m['behavior_safeauto'])}", f"strict {100 * m['behavior_strict']['accuracy']:.1f}%"]
    elif "BLEU-1" in m:
        b23 = "".join(f" B{n} {m[f'BLEU-{n}']:.2f}" for n in (2, 3) if m.get(f"BLEU-{n}") is not None)
        parts += [f"B1 {m['BLEU-1']:.2f}{b23} B4 {m['BLEU-4']:.2f} R-L {m['ROUGE-L']:.2f} M {m['METEOR']:.2f}"]
    elif "accuracy" in m:
        parts.append(acc(m))
        if "macro_f1" in m:
            parts.append(f"F1 {m['macro_f1']:.3f}")
        if m.get("mean_sample_latency_s") is not None:
            lat = f"{m['mean_sample_latency_s']:.2f} s/sample"
            if m.get("mean_pair_latency_s") is not None:
                lat += f", {m['mean_pair_latency_s']:.3f} s/pair"
            parts.append(lat)
        if m.get("unanimous_frac") is not None:  # pair voting (thesis L8853-8856)
            parts.append(f"unanimous {100 * m['unanimous_frac']:.1f}%, "
                         f"clear-majority {100 * m['clear_majority_frac']:.1f}%")
    eff = m.get("efficiency") or {}
    if eff.get("mean_latency_ms"):
        parts.append(f"{eff['mean_latency_ms']:.0f} ms")
    if eff.get("peak_vram_allocated_gb"):
        parts.append(f"{eff['peak_vram_allocated_gb']:.2f} GB")
    if m.get("peak_gpu_mem_gb_nvidia_smi"):
        parts.append(f"{m['peak_gpu_mem_gb_nvidia_smi']:.2f} GB (nvidia-smi)")
    return ", ".join(parts)


def _fmt_epoch(e: int, r: dict) -> str:
    """'end' only for a trainer-flagged end-of-epoch record; a max_steps-truncated epoch or an
    old log (before end-of-epoch records existed) shows its last logged update instead."""
    vals = f"loss {r['loss']:.3f}/acc {r['acc']:.3f}"
    if r.get("epoch_end"):
        return f"ep{e + 1} end {vals}"
    at = f" (update {r['update']})" if "update" in r else ""
    return f"ep{e + 1} {'truncated' if r.get('truncated') else 'last logged'}{at} {vals}"


def _fmt_train(t: dict) -> str:
    parts = []
    if t.get("train_time_s") is not None:
        parts.append(f"{t['train_time_s'] / 3600:.1f} h")
    if t.get("peak_vram_gb") is not None:
        parts.append(f"peak {t['peak_vram_gb']:.2f} GB")
    if t.get("updates") is not None:
        parts.append(f"{t['updates']} updates")
    hist = t.get("history") or []
    if hist:
        parts.append(f"loss {hist[0]['loss']:.3f}->{hist[-1]['loss']:.3f}, acc {hist[0]['acc']:.3f}->{hist[-1]['acc']:.3f}")
        last = {r["epoch"]: r for r in hist if "epoch" in r}  # last record of each epoch
        if last:
            parts.append("; ".join(_fmt_epoch(e, r) for e, r in sorted(last.items())))
    lora = t.get("lora") or {}
    if lora.get("trainable") and lora.get("total"):
        parts.append(f"{lora['trainable']:,} / {lora['total']:,} trainable "
                     f"({100 * lora['trainable'] / lora['total']:.2f}%)")
    return ", ".join(parts)


def _gtsrb_ratios(ms: dict) -> str | None:
    """ViT vs QLoRA vs zero-shot latency / VRAM ratios (thesis Sec. 5-4: ~36x, ~112x, ~12.5x)."""
    vit, ql, zs = ms.get("vit_base16"), ms.get("qlora"), ms.get("zeroshot_subset215")
    if not (vit and ql and zs):
        return None
    e = {k: v.get("efficiency") or {} for k, v in (("vit", vit), ("ql", ql), ("zs", zs))}
    try:
        lv, lq, lz = (e[k]["mean_latency_ms"] for k in ("vit", "ql", "zs"))
        vv, vq = e["vit"]["peak_vram_allocated_gb"], e["ql"]["peak_vram_allocated_gb"]
        out = (f"GTSRB ratios: QLoRA/ViT latency {lq / lv:.1f}x, zero-shot/ViT latency {lz / lv:.1f}x, "
               f"QLoRA/ViT VRAM {vq / vv:.1f}x, QLoRA vs zero-shot latency -{100 * (1 - lq / lz):.0f}%, "
               f"ViT-QLoRA accuracy gap {100 * (vit['accuracy'] - ql['strict']['accuracy']):.1f} pp")
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    return out + " (thesis: ~36x, ~112x, ~12.5x, -67%, 0.4 pp)"


def _bddx_derived(ms: dict) -> str | None:
    """BDD-X-MCQ fine-tuning gain and LLaVA comparison (thesis L9008-9045, L9188-9190)."""
    ft, zs, ll = ms.get("ft_full"), ms.get("zs_full"), ms.get("llava7b_q4_0")
    if not (ft and zs):
        return None
    try:
        out = (f"BDD-X-MCQ: ft_full - zs_full {100 * (ft['accuracy'] - zs['accuracy']):.2f} pp "
               f"(relative +{100 * (ft['accuracy'] / zs['accuracy'] - 1):.0f}%)")
        if ll:
            (flo, fhi), (llo, lhi) = ft["wilson95"], ll["wilson95"]
            overlap = "yes" if flo <= lhi and llo <= fhi else "no"
            out += (f", ft_full - llava7b_q4_0 {100 * (ft['accuracy'] - ll['accuracy']):.2f} pp, "
                    f"Wilson CIs overlap: {overlap}")
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return out + " (thesis: +16.68 pp, ~31%, 21.5 pp, non-overlapping)"


def main():
    lines = ["| exp | setting | reproduced | thesis |", "|---|---|---|---|"]
    gtsrb, bddx = {}, {}
    for f in sorted(RESULTS.glob("*/*/metrics.json")):
        exp, setting = f.parent.parent.name, f.parent.name
        if "_limit" in setting:  # smoke-test runs
            continue
        m = json.loads(f.read_text())
        if exp == "gtsrb":
            gtsrb[setting] = m
        elif exp == "bddx":
            bddx[setting] = m
        lines.append(f"| {exp} | {setting} | {_fmt(m)} | {THESIS.get((exp, setting), '')} |")
    for f in sorted(CHECKPOINTS.glob("*_qlora/train_log.json")):
        exp = f.parent.name[: -len("_qlora")]
        lines.append(f"| {exp} | train | {_fmt_train(json.loads(f.read_text()))} | {THESIS_TRAIN.get(exp, '')} |")
    lines.append(f"| bddx | random_guess | {100 * CHANCE['bddx']:.1f}% (chance) | 25.0 |")
    lines += ["", f"Chance levels: GTSRB {100 * CHANCE['gtsrb']:.1f}% (1/43), BDD-X-MCQ {100 * CHANCE['bddx']:.0f}%, "
                  f"DriveLM behaviour {100 * CHANCE['drivelm']:.0f}%"]
    rl = RESULTS / "bddx" / "retrieval_latency.json"
    if rl.exists():
        r = json.loads(rl.read_text())
        if r.get("mean_ms") is not None:
            lines += ["", f"BDD-X MCQ retrieval latency: mean {r['mean_ms']:.1f} ms, p95 {r['p95_ms']:.1f} ms "
                          f"per query (n={r['n']}, {r.get('device', '')}) (thesis: <10 ms)"]
    ratios = _gtsrb_ratios(gtsrb)
    if ratios:
        lines += ["", ratios]
    derived = _bddx_derived(bddx)
    if derived:
        lines += ["", derived]
    out = RESULTS / "SUMMARY.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()

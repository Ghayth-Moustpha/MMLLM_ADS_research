"""Collect results/*/*/metrics.json into results/SUMMARY.md next to the thesis numbers.

  python -m mmllm_ads.report
"""

from __future__ import annotations

import json

from .common.paths import RESULTS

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
    ("bddx", "ft_full"): "70.68% [69.1, 72.2], 3.74 s/sample, 0.624 s/pair, 2.5 GB",
    ("bddx", "llava7b_q4_0"): "49.14% [47.4, 50.9], 3.20 s, 4.1 GB",
    ("bddx", "open_action_1f"): "B1 10.24 R-L 10.80 M 7.75",
    ("bddx", "open_action_justification_1f"): "B1 13.00 R-L 13.71 M 10.04",
    ("bddx", "open_p_natural_1f"): "B1 15.64 R-L 15.85 M 12.76",
    ("bddx", "open_p_best_native_1f"): "B1 15.47 R-L 16.36 M 12.38",
    ("bddx", "open_why_1f"): "B1 19.94 R-L 20.33 M 16.38",
    ("bddx", "open_why_2f"): "B1 20.75 R-L 20.98 M 17.17",
    ("bddx", "open_why_2f_rag"): "B1 25.18 B4 18.98 R-L 26.36 M 21.16",
    ("drivelm", "zeroshot"): "very low",
    ("drivelm", "qlora_language_only"): "~0.26 behaviour acc",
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
        parts += [f"B1 {m['BLEU-1']:.2f} B4 {m['BLEU-4']:.2f} R-L {m['ROUGE-L']:.2f} M {m['METEOR']:.2f}"]
    elif "accuracy" in m:
        parts.append(acc(m))
        if "macro_f1" in m:
            parts.append(f"F1 {m['macro_f1']:.3f}")
        if "mean_pair_latency_s" in m:
            parts.append(f"{m['mean_sample_latency_s']:.2f} s/sample, {m['mean_pair_latency_s']:.3f} s/pair")
    eff = m.get("efficiency") or {}
    if eff.get("mean_latency_ms"):
        parts.append(f"{eff['mean_latency_ms']:.0f} ms")
    if eff.get("peak_vram_allocated_gb"):
        parts.append(f"{eff['peak_vram_allocated_gb']:.2f} GB")
    return ", ".join(parts)


def main():
    lines = ["| exp | setting | reproduced | thesis |", "|---|---|---|---|"]
    for f in sorted(RESULTS.glob("*/*/metrics.json")):
        exp, setting = f.parent.parent.name, f.parent.name
        m = json.loads(f.read_text())
        lines.append(f"| {exp} | {setting} | {_fmt(m)} | {THESIS.get((exp, setting), '')} |")
    out = RESULTS / "SUMMARY.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()

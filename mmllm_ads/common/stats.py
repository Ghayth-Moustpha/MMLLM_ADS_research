"""Metrics used across the thesis (pure Python, no numpy needed)."""

from __future__ import annotations

import math
from collections import Counter


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval (the thesis reports these for every headline result)."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (centre - half, centre + half)


def macro_f1(y_true: list, y_pred: list, labels: list | None = None) -> float:
    labels = labels if labels is not None else sorted(set(y_true))
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def majority_vote(votes: list):
    """Most common vote; ties are broken by first occurrence (deterministic)."""
    votes = [v for v in votes if v is not None]
    if not votes:
        return None
    counts = Counter(votes)
    best = max(counts.values())
    for v in votes:
        if counts[v] == best:
            return v


def summary(correct: int, total: int, **extra) -> dict:
    lo, hi = wilson_ci(correct, total)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else 0.0,
            "wilson95": [lo, hi], **extra}

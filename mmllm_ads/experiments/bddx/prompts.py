"""Prompt templates for the BDD-X experiments.

The thesis gives the structure (frames first, retrieved examples, action, 4 options,
single-letter answer) and the open-ended variants by name; where it does not print
the literal text, the wording below is ours and is kept fixed for all runs.
"""

from __future__ import annotations

from ...models.deepseek import image_placeholders
from .data import LETTERS


def examples_block(examples: list[dict]) -> str:
    if not examples:
        return ""
    lines = ["Here are similar driving situations from experience:"]
    for i, e in enumerate(examples, 1):
        lines.append(f"Example {i}: Action: {e['action']} Justification: {e['justification']}")
    return "\n".join(lines) + "\n\n"


def mcq_prompt(action: str, options: list[str], examples: list[dict], n_images: int,
               with_placeholders: bool = True) -> str:
    head = image_placeholders(n_images) + "\n" if with_placeholders else ""
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options))
    return (f"{head}These are frames from the ego car's front camera.\n"
            f"{examples_block(examples)}"
            f"The ego car's action: {action}\n"
            f"Which option is the correct justification for this action?\n{opts}\n"
            f"Answer with the option letter only.")


def _lc(action: str) -> str:
    a = action.strip().rstrip(".")
    return a[0].lower() + a[1:] if a else a


# Open-ended justification prompts compared in Table 12
OPEN_PROMPTS = {
    "action": "{action}",
    "action_justification": "Action: {action}. Justification:",
    # BDD-X actions already carry their subject ("The car slows down"), so insert them verbatim
    "p_natural": "{action}. Looking at the driving scene, can you explain in one "
                 "sentence the reason why the ego car is doing this?",
    "p_best_native": "You are an autonomous-driving assistant. Based on the dashcam frames, give the "
                     "justification for the ego car's action in one short sentence.\n"
                     "Action: {action}\nJustification:",
    "why": "Why {action_lc}?",
}


def open_prompt(variant: str, action: str, examples: list[dict], n_images: int) -> str:
    q = OPEN_PROMPTS[variant].format(action=action.strip().rstrip("."), action_lc=_lc(action))
    return f"{image_placeholders(n_images)}\n{examples_block(examples)}{q}"

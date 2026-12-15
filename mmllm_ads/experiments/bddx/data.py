"""BDD-X loading, 80/20 split and BDD-X-MCQ construction (pure Python).

Thesis Sec. 6.3.1:
  * BDD-X annotations as processed by SafeAuto: 16,390 samples
  * 80/20 split at video(clip) level, seed 42 -> 13,112 train / 3,278 test
  * each free-form justification -> 4-option MCQ: the correct justification plus
    3 distractors drawn from the SAME action category but DIFFERENT clips; option
    order shuffled per sample to remove position bias
  * retrieval only ever reads the training split
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from ...common.paths import BDDX_DIR

# Same exclusion list as SafeAuto (corrupted / duplicated clips)
BROKEN_VIDEOS = {
    "10af6ba8-167c93c2_11906.mp4", "1036b362-92000280_11763.mp4", "22f325ef-1cafcfb4_21220.mp4",
    "231bdb08-2859bb11_21308.mp4", "23102cfb-b94e3ca0_21269.mp4", "2332ba2c-628e84e7_21390.mp4",
    "2332ba2c-628e84e7_21391.mp4", "22b4f5e6-a1859104_21148.mp4", "22b4f5e6-a1859104_21147.mp4",
    "231bdb08-2859bb11_21307.mp4", "22f325ef-1cafcfb4_21219.mp4",
}
LETTERS = "ABCD"
EXPECTED = {"total": 16_390, "train": 13_112, "test": 3_278}

# Action categories (first match wins). Used only to draw same-category distractors.
CATEGORIES: list[tuple[str, str]] = [
    ("stop", r"\bstop|stopped|stationary|halt|not moving|parked|at rest|remains still|standing still|"
             r"sitting still|motionless|\bidle|\bwait|paus|doesn't move|does not move|comes to rest|"
             r"sitting at|\bparks?\b|parking"),
    ("slow", r"slow|decelerat|brak|reduc|decreas|pull(s|ing)? over"),
    ("accelerate", r"accelerat|speeds? up|speeding up|pick\w* up (its )?speed|gains? speed|resum|takes? off|faster|increas\w* (its )?speed|"
                   r"(begins|starts|beginning|starting) (to )?(move|moving|drive|driving|go)|pulls? (out|away|forward)"),
    ("turn_left", r"turn\w*( slightly)?( to the)? left|left( hand)? turn|(makes|making) a (slight )?left|u[- ]?turn|"
                  r"turn(s|ing)? around"),
    ("turn_right", r"turn\w*( slightly)?( to the)? right|right( hand)? turn|(makes|making) a (slight )?right|"
                   r"curv\w* .*right|exits? right"),
    ("lane_left", r"(merg|chang|switch|mov|veer|steer|shift|swerv|drift|pull|pass)\w* .*left|left lane"),
    ("lane_right", r"(merg|chang|switch|mov|veer|steer|shift|swerv|drift|pull|pass)\w* .*right|right lane"),
    ("lane", r"\blanes?\b"),
    ("reverse", r"revers|backs? up|backing"),
    ("forward", r"forward|drives?|driving|straight|moving|moves|proceed|cruis|continu|travel|goes|going|"
                r"head(s|ing)? (down|along|up|through|on|into|toward)|maintain|steady|constant|"
                r"stays? (to the )?(left|right|in)|staying|keeps?|follow|speeds? (down|along)"),
]


def action_category(action: str) -> str:
    a = action.lower()
    for name, pat in CATEGORIES:
        if re.search(pat, a):
            return name
    return "other"


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


# --------------------------------------------------------------------------- loading
def load_records(root: Path = BDDX_DIR, parts: tuple[str, ...] = ("BDDX_Processed",)) -> list[dict]:
    """SafeAuto BDD-X info files as flat records.

    The thesis uses SafeAuto's processed set only: 16,390 samples (BDDX_Processed minus
    the 11 broken clips; identical to SafeAuto's conversation_bddx_train.json). The
    2,123-sample BDDX_Test split is explicitly NOT used by the thesis.
    """
    recs = []
    for part in parts:
        info_root = root / part / "info"
        if not info_root.exists():
            raise FileNotFoundError(f"{info_root} missing: run `bash scripts/download_datasets.sh bddx`")
        for p in sorted(info_root.rglob("*.json")):
            info = json.loads(p.read_text())
            name = Path(info["video"]).name
            if name in BROKEN_VIDEOS:
                continue
            action = info["comment"][0]["action"].strip()
            recs.append({
                "id": f"{part}/{info['id']}",
                "video": str(info_root.parent / "videos" / name),
                "clip": name,
                "action": action,
                "justification": info["comment"][1]["justification"].strip(),
                "category": action_category(action),
                "car_info": {k: v for k, v in info["car_info"].items() if isinstance(v, list)},
                "source_split": part,
            })
    return recs


def split_by_clip(recs: list[dict], test_frac: float = 0.2, seed: int = 42,
                  group: str = "clip") -> tuple[list[dict], list[dict]]:
    """80/20 at video level. group='clip' (one BDD-X clip = one video file, reproduces
    13,112/3,278) or 'source' (group all clips cut from the same BDD100K drive)."""
    key = (lambda r: r["clip"]) if group == "clip" else (lambda r: r["clip"].rsplit("_", 1)[0])
    groups = sorted({key(r) for r in recs})
    random.Random(seed).shuffle(groups)
    n_test = round(len(groups) * test_frac)
    test_g = set(groups[:n_test])
    train = [r for r in recs if key(r) not in test_g]
    test = [r for r in recs if key(r) in test_g]
    return train, test


def build_mcq(recs: list[dict], pool: list[dict], seed: int = 42) -> list[dict]:
    """Attach `options` (4 justifications) and `answer` (letter) to each record.

    Distractors come from `pool` (the same split), same action category, different clip,
    and textually different from the correct justification.
    """
    by_cat: dict[str, list[dict]] = {}
    for r in pool:
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    out = []
    for r in recs:
        correct = r["justification"]
        seen = {_norm(correct)}
        cands = by_cat.get(r["category"], [])
        distractors = []
        for src in (cands, pool):  # fall back to the whole pool for tiny categories
            idx = list(range(len(src)))
            rng.shuffle(idx)
            for i in idx:
                c = src[i]
                if c["clip"] == r["clip"] or _norm(c["justification"]) in seen:
                    continue
                distractors.append(c["justification"])
                seen.add(_norm(c["justification"]))
                if len(distractors) == 3:
                    break
            if len(distractors) == 3:
                break
        options = [correct] + distractors
        rng.shuffle(options)
        out.append({**r, "options": options, "answer": LETTERS[options.index(correct)]})
    return out


def shuffle_options(options: list[str], answer: str, rng: random.Random) -> tuple[list[str], str]:
    """Re-shuffle options (done per frame pair before voting)."""
    correct = options[LETTERS.index(answer)]
    new = options[:]
    rng.shuffle(new)
    return new, LETTERS[new.index(correct)]


def parse_letter(text: str, options: list[str] | None = None) -> str | None:
    """Option letter from a model answer.

    1) a leading letter: 'B', '(B)', 'B.', 'A because ...' (the prompt asks for the letter
       only and fine-tuning supervises only that first token, so a leading A-D is the answer)
    2) 'answer/option is B'
    3) a standalone capital A-D elsewhere, except an article 'A' before a lowercase word
    4) the answer echoes one option's full text
    """
    t = text.strip()
    m = re.match(r"^\W*([A-D])(?:$|[\s).:,\]])", t)
    if m:
        return m.group(1)
    m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\b", t, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([B-D])\b|\b(A)\b(?!\s+[a-z])", t)
    if m:
        return m.group(1) or m.group(2)
    if options:
        nt = _norm(t)
        hits = [i for i, o in enumerate(options) if _norm(o) and _norm(o) in nt]
        if len(hits) == 1:
            return LETTERS[hits[0]]
    return None

"""GTSRB loading + answer->class matching (pure Python; PIL only needed to open images)."""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from pathlib import Path

from ...common.paths import GTSRB_DIR

CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)", "Speed limit (60km/h)",
    "Speed limit (70km/h)", "Speed limit (80km/h)", "End of speed limit (80km/h)", "Speed limit (100km/h)",
    "Speed limit (120km/h)", "No passing", "No passing for vehicles over 3.5 metric tons",
    "Right-of-way at the next intersection", "Priority road", "Yield", "Stop", "No vehicles",
    "Vehicles over 3.5 metric tons prohibited", "No entry", "General caution",
    "Dangerous curve to the left", "Dangerous curve to the right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead", "Turn left ahead", "Ahead only",
    "Go straight or right", "Go straight or left", "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing by vehicles over 3.5 metric tons",
]
assert len(CLASS_NAMES) == 43

PROMPT = "<image_placeholder>\nWhat does this traffic sign mean ?"  # thesis Sec. 5.3.2, verbatim


# --------------------------------------------------------------------------- files
def _find_dir(root: Path, name: str) -> Path:
    hits = [p for p in root.rglob(name) if p.is_dir()]
    if not hits:
        raise FileNotFoundError(f"'{name}' not found under {root}; run the gtsrb download first")
    return sorted(hits, key=lambda p: len(p.parts))[0]


def train_items(root: Path = GTSRB_DIR) -> list[tuple[str, int]]:
    """Official training set, GTSRB/Final_Training/Images/000NN/*.ppm (39,209 images)."""
    tdir = _find_dir(root, "Final_Training") / "Images"
    return [(str(p), int(p.parent.name)) for p in sorted(tdir.glob("[0-9]" * 5 + "/*.ppm"))]


def test_items(root: Path = GTSRB_DIR) -> list[tuple[str, int]]:
    gt = next(root.rglob("GT-final_test.csv"))
    img_dir = _find_dir(root, "Final_Test") / "Images"
    with open(gt) as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    return [(str(img_dir / r["Filename"]), int(r["ClassId"])) for r in rows]


def balanced_subset(items, per_class: int = 5, seed: int = 42):
    """215-image subset (5 per class, seed 42) used for the zero-shot evaluation."""
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it[1]].append(it)
    rng = random.Random(seed)
    out = []
    for c in sorted(by_cls):
        out += rng.sample(by_cls[c], min(per_class, len(by_cls[c])))
    return out


# --------------------------------------------------------------------------- matching
def _norm(s: str) -> str:
    s = s.lower().replace("km/h", "kmh").replace("km / h", "kmh").replace("-", " ")
    s = re.sub(r"[^a-z0-9./ ]", " ", s)
    s = re.sub(r"(\d+)\s*kmh", r"\1kmh", s)  # '50 km/h' == '50km/h'
    return re.sub(r"\s+", " ", s).strip()


_NORM_NAMES = [_norm(n) for n in CLASS_NAMES]

# keyword aliases for lenient matching of free-form zero-shot answers. match_lenient takes the
# earliest mention in a sentence; table order (most specific first) only decides between
# overlapping matches. The speed number ranks right after the six 'end of ...' rows: widen
# those regexes, do not insert rows above them.
_ALIASES: list[tuple[str, int]] = [
    (r"end of (the )?no (passing|overtaking).*(3.5|truck|lorr|heavy)", 42),
    (r"end of (the )?no (passing|overtaking)", 41),
    (r"end of (all )?(speed|restriction).*(passing|limits)|end of all (restrictions|limits)", 32),
    (r"end of speed limit|end of .*80", 6),
    (r"no (passing|overtaking).*(3.5|truck|lorr|heavy)", 10),
    (r"(3.5|truck|lorr|heavy).*(prohibit|no |not allowed)|no (truck|lorr|heavy)", 16),
    (r"no (passing|overtaking)", 9),
    (r"right of way", 11),  # bare 'intersection' is a weak alias (see _WEAK_ALIASES)
    (r"priority road|main road", 12),
    (r"yield|give way", 13),
    (r"\bstop\b", 14),
    (r"no entry|do not enter|wrong way", 17),
    (r"no vehicles|closed to (all )?vehicles", 15),
    (r"double curve|winding|\bs ?curve|series of curves", 21),
    (r"curve.*left|left curve|bend.*left", 19),
    (r"curve.*right|right curve|bend.*right", 20),
    (r"bump|uneven", 22),
    (r"slippery|skid", 23),
    (r"narrow", 24),
    (r"road ?work|construction|men at work", 25),
    (r"traffic (signal|light)", 26),
    (r"pedestrian", 27),
    (r"child", 28),
    (r"bicycl|cycl|bike", 29),
    (r"\bice\b|snow|frost", 30),
    (r"animal|deer", 31),
    (r"straight (ahead )?or (turn |go )?right|ahead or (turn )?right", 36),
    (r"straight (ahead )?or (turn |go )?left|ahead or (turn )?left", 37),
    (r"turn right", 33),
    (r"turn left", 34),
    (r"ahead only|straight ahead|go straight", 35),
    (r"keep right|pass on (the )?right", 38),
    (r"keep left|pass on (the )?left", 39),
    (r"roundabout", 40),
]
# generic words, used only when no sentence of the answer has another signal ('Caution, slippery road' -> 23)
_WEAK_ALIASES: list[tuple[str, int]] = [
    (r"\bschool", 28),
    (r"intersection|crossroad", 11),
    (r"\bcaution\b", 18),  # not 'danger/warning': every triangle sign is a warning sign
]
_ALIAS_PAT = {cls: pat for pat, cls in reversed(_ALIASES)}  # first (most specific) row per class

# A strict hit on a generic name ('no passing', 'no vehicles', 'turn right ahead') can sit
# inside a phrase that names a more specific sibling ('no passing for trucks' -> 10).
# match_lenient re-checks these siblings, in order, before returning the strict hit, but only
# when a sibling match covers the strict mention itself and stays inside its clause: a later
# sentence that mentions trucks or 'end of no passing' must not relabel a correct answer.
_CLAUSE_GAP = r"(?:[^.]|\.(?=\d))*"  # any text up to a clause break ('.'), but '3.5' is fine


def _clause_pat(pat: str) -> str:
    return pat.replace(".*", _CLAUSE_GAP)


_REFINE_PAT = {
    42: _clause_pat(_ALIAS_PAT[42]),
    41: _clause_pat(_ALIAS_PAT[41]),
    10: _clause_pat(_ALIAS_PAT[10]),
    16: _clause_pat(r"no vehicles.*(3.5|truck|lorr|heavy)|" + _ALIAS_PAT[16]),
    36: _clause_pat(_ALIAS_PAT[36]),
    37: _clause_pat(_ALIAS_PAT[37]),
}
_REFINE = {9: (42, 41, 10), 41: (42,), 15: (16,), 33: (36,), 34: (37,)}
_SPEED = {20: 0, 30: 1, 50: 2, 60: 3, 70: 4, 80: 5, 100: 7, 120: 8}


def _strict_best(a: str) -> tuple[int, int] | None:
    """(start, class) of the earliest, then longest, whole-word class name in normalised `a`."""
    best = None  # (start, -len, class)
    for i, n in enumerate(_NORM_NAMES):
        m = re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", a)
        if m and (best is None or (m.start(), -len(n)) < best[:2]):
            best = (m.start(), -len(n), i)
    return None if best is None else (best[0], best[2])


def match_strict(answer: str) -> int | None:
    """Class whose full name appears in the answer as whole words ('stop' does not match
    'stopping'). The earliest mention wins ('yield to pedestrians' -> Yield); at the same
    position the longest name wins ('end of no passing ...' over 'no passing')."""
    best = _strict_best(_norm(answer))
    return None if best is None else best[1]


# Sentence breaks for match_lenient: '.', '!', '?' or a newline, but not the '.' in '3.5'.
_SENT_SPLIT = r"\.(?!\d)|(?<!\d)\.|[!?\n]"
_SPEED_RE = r"\b(20|30|50|60|70|80|100|120)\s*(kmh|km|kph|mph)?\b"


def _lenient_candidates(a: str) -> tuple[list[tuple[int, int, float, int]], int | None]:
    """(start, end, rank, class) for every strong signal in normalised sentence `a`, plus a
    deferred speed class. rank orders specificity: strict class name (-1), then _ALIASES rows
    in table order, with the speed number slotted after the six 'end of ...' rows (5.5). A
    speed number is strong only with a unit or when its own sentence says speed/limit; a bare
    number is returned as the deferred class, which match_lenient uses only if no sentence has
    a strong signal ('The sign shows 80 crossed out. End of speed limit 80.' -> 6)."""
    cands = []
    strict = _strict_best(a)
    if strict is not None:
        cands.append((strict[0], strict[0] + len(_NORM_NAMES[strict[1]]), -1, strict[1]))
    for r, (pat, cls) in enumerate(_ALIASES):
        m = re.search(pat, a)
        if m:
            cands.append((m.start(), m.end(), r, cls))
    deferred = None
    m = re.search(_SPEED_RE, a)
    if m:
        if m.group(2) or re.search(r"speed|limit", a):
            cands.append((m.start(), m.end(), 5.5, _SPEED[int(m.group(1))]))
        else:
            deferred = _SPEED[int(m.group(1))]
    return cands, deferred


def _refine_strict(sentence: str, hit: int) -> int:
    # clause breaks (; : , ! ?) become '.', which _norm keeps, so refinement stays in one clause
    c = _norm(re.sub(r"[;:,!?]", ".", sentence))
    best = _strict_best(c)
    if best is not None and best[1] == hit:
        for cls in _REFINE.get(hit, ()):  # sibling must cover the strict mention itself
            if any(m.start() <= best[0] < m.end() for m in re.finditer(_REFINE_PAT[cls], c)):
                return cls
    return hit


def match_lenient(answer: str) -> int | None:
    """Alias matching for free-form answers. Sentences are scored in order and the first one
    with a strong signal (class name, alias, or speed number with a unit or a speed/limit word
    in the same sentence) decides, so trailing advice ('... be prepared to stop', '... safety
    of pedestrians') never relabels the sign named first. Inside a sentence the earliest
    mention wins ('Pedestrian crossing ahead, yield to pedestrians' -> 27); a later signal
    whose span overlaps the earliest one wins only if it is more specific ('go straight or
    right' -> 36, 'no passing for trucks' -> 10). Only when no sentence has a strong signal
    do the fallbacks apply, over the whole answer: first a bare speed number when the answer
    says speed/limit somewhere ('This is a speed limit sign. It shows 80.' -> 5), then the
    earliest weak generic word (_WEAK_ALIASES: caution, intersection, school), so
    'Caution! Slippery road ahead.' -> 23."""
    speed_ctx = bool(re.search(r"speed|limit", _norm(answer)))
    speed_fb = weak_fb = None
    for sent in re.split(_SENT_SPLIT, answer):
        a = _norm(sent)
        if not a:
            continue
        cands, deferred = _lenient_candidates(a)
        if cands:
            first = min(cands)
            overl = [c for c in cands if c[0] < first[1] and first[0] < c[1]]
            _, _, rank, hit = min(overl, key=lambda c: (c[2], c[0]))
            return _refine_strict(sent, hit) if rank == -1 else hit
        if speed_fb is None and speed_ctx and deferred is not None:
            speed_fb = deferred
        if weak_fb is None:
            weak_fb = next((cls for pat, cls in _WEAK_ALIASES if re.search(pat, a)), None)
    return speed_fb if speed_fb is not None else weak_fb

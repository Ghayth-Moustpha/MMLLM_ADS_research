"""DriveLM-nuScenes (SafeAuto release) loading + SafeAuto behaviour-accuracy protocol.

Official split: 4,072 train key-frames / 799 val key-frames. The behaviour question is
4-way multiple choice (chance 25%); SafeAuto's scorer skips answers with no option letter.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from ...common.paths import DRIVELM_DIR

CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
QA_TYPES = ["perception", "prediction", "planning", "behavior"]
BEHAVIOR_KEY = "Predict the behavior of the ego vehicle"
SPEED_DESCRIPTIONS = ["driving fast", "driving very fast", "driving slowly", "driving with normal speed",
                      "not moving"]
COURSE_DESCRIPTIONS = ["slightly steering to the left", "slightly steering to the right",
                       "steering to the left", "steering to the right", "going straight"]
ANSWERS_FILE = DRIVELM_DIR / "drivelm_val_answers.json"
# SafeAuto scores only the ids in its val conversation file (685 key-frames that have a full
# 6-step future trajectory); evaluate_drivelm.py skips everything else.
SAFEAUTO_VAL_CONV = DRIVELM_DIR / "conversation_drivelm_val.json"
SAFE_ACTIONS_KEY = "what are safe actions"
SAFEAUTO_PREDICT_LEN = 6  # SafeAuto drops frames without a 6-step future trajectory


@lru_cache(maxsize=None)
def _image_index(root: str) -> dict[str, str]:
    idx = {}
    for p in Path(root).rglob("*.jpg"):
        idx.setdefault(p.name, str(p))
    return idx


def resolve_images(images, cams: list[str], root: Path = DRIVELM_DIR) -> list[str]:
    """Map the (author-machine) image paths in the json to local files by basename."""
    if isinstance(images, dict):
        paths = [images[c] for c in cams if c in images]
    else:  # list in CAMS order
        paths = [images[CAMS.index(c)] for c in cams if CAMS.index(c) < len(images)]
    idx = _image_index(str(root))
    out = []
    for p in paths:
        name = Path(p.replace(" ", "")).name
        if name not in idx:
            raise FileNotFoundError(f"image {name} not found under {root}")
        out.append(idx[name])
    return out


def load_train(root: Path = DRIVELM_DIR) -> list[dict]:
    info_root = root / "DriveLM_train" / "info"
    if not info_root.exists():
        raise FileNotFoundError(f"{info_root} missing: run `bash scripts/download_datasets.sh drivelm`")
    out = []
    for p in sorted(info_root.glob("*.json")):
        info = json.loads(p.read_text())
        qa = [(t, q["Q"], q["A"]) for t in info["QA"] for q in info["QA"][t] if q.get("A")]
        fut = (info.get("future_info") or {}).get("positions") or []
        out.append({"key": f"{info['scene_token']}_{info['sample_token']}", "images": info["images"], "qa": qa,
                    "qa_safeauto": safeauto_qa(info["QA"]),
                    "full_future": len(fut[1:SAFEAUTO_PREDICT_LEN + 1]) == SAFEAUTO_PREDICT_LEN})
    return out


def safeauto_qa(qa_data: dict) -> list[tuple[str, str, str]]:
    """SafeAuto create_conversation_drivelm.get_qa_pair: the 'what are safe actions' QA(s) of any
    type, then the behaviour QA(s), in that order (empty answers dropped)."""
    safe = [(t, q["Q"], q["A"]) for t in qa_data for q in qa_data[t] if SAFE_ACTIONS_KEY in q["Q"].lower()]
    beh = [("behavior", q["Q"], q["A"]) for q in qa_data.get("behavior", [])]
    return [x for x in safe + beh if x[2]]


def safeauto_val_conversations(conv: Path = SAFEAUTO_VAL_CONV) -> dict[str, dict]:
    return {e["id"]: e for e in json.loads(Path(conv).read_text())}


def safeauto_prior_questions(entry: dict | None) -> list[str]:
    """Questions SafeAuto's eval_custom_predsig_drivelm.py asks *before* the behaviour question
    in the same conversation (normally the 'safe actions' question). The camera preamble of the
    first turn is stripped; it is rebuilt by prompt() with DeepSeek-VL placeholders."""
    if not entry:
        return []
    qs = [c["value"] for c in entry["conversations"][::2]]
    out = []
    for q in qs:
        if BEHAVIOR_KEY.lower() in q.lower():
            return out
        out.append(q.split("\n")[-1].strip())
    return []  # no behaviour turn: nothing to prepend


def safeauto_val_ids(conv: Path = SAFEAUTO_VAL_CONV) -> set[str]:
    return {e["id"] for e in json.loads(Path(conv).read_text())}


def load_val_behavior(answers: Path = ANSWERS_FILE, subset: str = "safeauto") -> list[dict]:
    """subset='safeauto' -> SafeAuto's evaluated key-frames (685, the thesis protocol);
    subset='all' -> every key-frame with a behaviour question (799)."""
    data = json.loads(Path(answers).read_text())
    keep = safeauto_val_ids() if subset == "safeauto" else None
    out = []
    for scene, sc in data.items():
        for frame, fr in sc["key_frames"].items():
            beh = fr["QA"].get("behavior") or []
            if not beh or (keep is not None and f"{scene}_{frame}" not in keep):
                continue
            out.append({"key": f"{scene}_{frame}", "Q": beh[0]["Q"], "A": beh[0]["A"],
                        "images": fr["image_paths"]})
    return out


def prompt(question: str, n_cams_or_cams) -> str:
    cams = n_cams_or_cams if isinstance(n_cams_or_cams, list) else CAMS[:n_cams_or_cams]
    views = ", ".join(f"{c}: <image_placeholder>" for c in cams)
    return f"Following multi-view images record the driving scenario: {views}\n{question}"


# --------------------------------------------------------------------------- scoring (SafeAuto)
def parse_option_letter(answer: str) -> str | None:
    m = re.search(r"\b([A-D])\b", answer)
    return m.group(1) if m else None


def get_option(text: str, letter: str) -> str | None:
    m = re.search(rf"{letter}\.\s(.+?)(?=\s[A-Z]\.|$)", text, re.DOTALL)
    return m.group(1).strip() if m else None


def split_speed_course(desc: str):
    speed = next((d for d in SPEED_DESCRIPTIONS if d in desc), None)
    course = next((d for d in COURSE_DESCRIPTIONS if d in desc), None)
    return speed, course

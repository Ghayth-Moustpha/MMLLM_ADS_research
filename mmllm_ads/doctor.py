"""Environment + data sanity check:  python -m mmllm_ads.doctor"""

from __future__ import annotations

import importlib
import json

from .common.paths import BDDX_DIR, DRIVELM_DIR, GTSRB_DIR


def _ok(flag: bool, msg: str) -> bool:
    print(f"  {'✓' if flag else '✗'} {msg}")
    return flag


def main() -> int:
    good = True
    print("== python packages")
    for mod in ["torch", "transformers", "peft", "bitsandbytes", "accelerate", "deepseek_vl",
                "sentence_transformers", "faiss", "cv2", "PIL", "nltk", "rouge_score"]:
        try:
            m = importlib.import_module(mod if mod != "deepseek_vl" else "mmllm_ads.models.deepseek")
            if mod == "deepseek_vl":
                importlib.import_module("deepseek_vl.models")
            good &= _ok(True, f"{mod} {getattr(m, '__version__', '')}")
        except Exception as e:
            good &= _ok(False, f"{mod}: {e!r}")

    print("== GPU")
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            _ok(True, f"{p.name}  {p.total_memory / 1024**3:.1f} GB  (thesis: RTX 2060 6 GB)")
            if p.total_memory / 1024**3 > 6.5:
                print("    note: to emulate the 6 GB budget: "
                      "torch.cuda.set_per_process_memory_fraction(6/total) via MMLLM_ADS_VRAM_GB=6")
        else:
            good &= _ok(False, "no CUDA GPU (bitsandbytes 8/4-bit needs one)")
    except ImportError:
        pass

    print("== datasets (.data)")
    good &= _ok(any(GTSRB_DIR.rglob("GT-final_test.csv")) if GTSRB_DIR.exists() else False, f"gtsrb  {GTSRB_DIR}")
    for d in ("BDDX_Processed/info", "BDDX_Processed/videos"):  # BDDX_Test is not used by the thesis
        good &= _ok((BDDX_DIR / d).exists(), f"bddx   {BDDX_DIR / d}")
    for d in ("DriveLM_train/info", "DriveLM_val", "drivelm_val_answers.json", "conversation_drivelm_val.json"):
        good &= _ok((DRIVELM_DIR / d).exists(), f"drivelm {DRIVELM_DIR / d}")
    ans = DRIVELM_DIR / "drivelm_val_answers.json"
    if ans.exists():
        n = sum(len(v["key_frames"]) for v in json.loads(ans.read_text()).values())
        _ok(n == 799, f"drivelm val key-frames: {n} (expected 799; SafeAuto-scored subset: 685)")
    info = BDDX_DIR / "BDDX_Processed" / "info"
    if info.exists():
        n = sum(1 for _ in info.rglob("*.json"))
        _ok(n >= 16390, f"bddx info files: {n} (16,390 after dropping SafeAuto's 11 broken clips)")
    print("\nall good" if good else "\nsome checks failed (see ✗ above)")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())

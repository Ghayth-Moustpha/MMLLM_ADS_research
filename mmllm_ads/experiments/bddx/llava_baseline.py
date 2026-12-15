"""Baseline (Sec. 6.3.7): LLaVA-7B-v1.5 quantised to 4-bit (q4_0), zero-shot, same
pipeline (LightRAG retrieval + sensor-guided pairs + majority voting). Thesis: 49.14%.

Served by Ollama (the q4_0 GGUF tag):
    ollama pull llava:7b-v1.5-q4_0 && ollama serve
    python -m mmllm_ads.experiments.bddx.llava_baseline [--limit N]
"""

from __future__ import annotations

import argparse
import base64
import io
import subprocess

import requests

from ...common.paths import PROCESSED, RESULTS
from ...common.utils import read_jsonl, write_json, write_jsonl
from .run import run_mcq


def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def _gpu_mem_gb() -> float | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        return float(out.decode().split()[0]) / 1024
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llava:7b-v1.5-q4_0")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--frames", choices=["sensor", "uniform"], default="sensor")
    p.add_argument("--no-retrieval", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()

    recs = read_jsonl(PROCESSED / "bddx" / "test.jsonl")[: a.limit or None]
    peak = [0.0]

    def predict(content, images):
        r = requests.post(f"{a.host}/api/generate", timeout=600, json={
            "model": a.model, "prompt": content, "images": [_b64(i) for i in images], "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 4},
        })
        r.raise_for_status()
        g = _gpu_mem_gb()
        if g:
            peak[0] = max(peak[0], g)
        return r.json()["response"]

    rows, res = run_mcq(predict, recs, a.frames, "pairs", not a.no_retrieval, placeholders=False)
    res.update(model=a.model, thesis_accuracy_pct=49.14, peak_gpu_mem_gb_nvidia_smi=peak[0] or None)
    out = RESULTS / "bddx" / ("llava7b_q4_0" + (f"_limit{a.limit}" if a.limit else ""))
    write_jsonl(out / "predictions.jsonl", rows)
    write_json(out / "metrics.json", res)
    print(res)


if __name__ == "__main__":
    main()

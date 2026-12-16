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
import threading

import requests

from ...common.paths import PROCESSED, RESULTS
from ...common.utils import read_jsonl, write_json, write_jsonl
from .run import prep_limit_suffix, run_mcq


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


class GpuMemPoller:
    """Polls nvidia-smi in a background thread so the sampling cost stays out of the timed
    predict() calls (Ollama runs out of process, so torch cannot see its memory)."""

    def __init__(self, interval_s: float = 1.0, probe=_gpu_mem_gb):
        self.interval, self.probe, self.peak = interval_s, probe, 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while True:
            g = self.probe()
            if g:
                self.peak = max(self.peak, g)
            if self._stop.wait(self.interval):
                return

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llava:7b-v1.5-q4_0")
    p.add_argument("--host", default="http://localhost:11434")
    p.add_argument("--frames", choices=["sensor", "uniform"], default="sensor")
    p.add_argument("--no-retrieval", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()

    recs = read_jsonl(PROCESSED / "bddx" / "test.jsonl")[: a.limit or None]
    def predict(content, images):
        r = requests.post(f"{a.host}/api/generate", timeout=600, json={
            "model": a.model, "prompt": content, "images": [_b64(i) for i in images], "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_predict": 4},
        })
        r.raise_for_status()
        return r.json()["response"]

    with GpuMemPoller() as poller:
        rows, res = run_mcq(predict, recs, a.frames, "pairs", not a.no_retrieval, placeholders=False)
    res.update(model=a.model, thesis_accuracy_pct=49.14, peak_gpu_mem_gb_nvidia_smi=poller.peak or None)
    out = RESULTS / "bddx" / ("llava7b_q4_0" + (f"_limit{a.limit}" if a.limit else "")
                              + prep_limit_suffix(PROCESSED / "bddx"))
    write_jsonl(out / "predictions.jsonl", rows)
    write_json(out / "metrics.json", res)
    print(res)


if __name__ == "__main__":
    main()

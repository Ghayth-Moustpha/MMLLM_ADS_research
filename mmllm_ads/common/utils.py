from __future__ import annotations

import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"[saved] {path}")


class Meter:
    """Latency + peak-VRAM meter (the two efficiency metrics of the thesis)."""

    def __init__(self) -> None:
        self.times: list[float] = []
        try:
            import torch

            self._cuda = torch.cuda.is_available()
            if self._cuda:
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            self._cuda = False

    @contextmanager
    def time(self):
        if self._cuda:
            import torch

            torch.cuda.synchronize()
        t0 = time.perf_counter()
        yield
        if self._cuda:
            import torch

            torch.cuda.synchronize()
        self.times.append(time.perf_counter() - t0)

    def report(self) -> dict:
        out = {"n_timed": len(self.times),
               "mean_latency_ms": 1000 * sum(self.times) / len(self.times) if self.times else None}
        if self._cuda:
            import torch

            out["peak_vram_allocated_gb"] = torch.cuda.max_memory_allocated() / 1024**3
            out["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 1024**3
        return out


def run_info(args) -> dict:
    """Provenance recorded in every metrics.json: CLI args, system-prompt toggle, GPU name."""
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {"args": {k: (v if isinstance(v, (int, float, bool, type(None))) else str(v))
                     for k, v in vars(args).items()},
            "system_prompt": not os.environ.get("MMLLM_ADS_NO_SYSTEM_PROMPT"),
            "gpu": gpu}

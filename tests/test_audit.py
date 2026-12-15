"""CPU-only tests for the overnight-audit fixes (no torch / data needed).

    python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mmllm_ads import report as R
from mmllm_ads.experiments.gtsrb import data as G
from mmllm_ads.experiments.gtsrb import run as GR


def _summ(acc, n=215):
    return {"accuracy": acc, "wilson95": [acc - 0.05, acc + 0.05], "total": n, "macro_f1": acc}


class GtsrbHeadline(unittest.TestCase):
    def test_free_form_needs_lenient(self):
        for ans in ("The sign indicates a speed limit of 50 km/h.", "Bicycle crossing"):
            self.assertIsNone(G.match_strict(ans))
            self.assertIsNotNone(G.match_lenient(ans))

    def test_headline_mode(self):
        self.assertEqual(R.headline_mode({"setting": "zeroshot_subset215"}), ("lenient", "strict"))
        self.assertEqual(R.headline_mode({"setting": "zeroshot_full"}), ("lenient", "strict"))
        self.assertEqual(R.headline_mode({"setting": "qlora"}), ("strict", "lenient"))
        m = {"setting": "zeroshot_subset215", "strict": _summ(0.05), "lenient": _summ(0.22)}
        self.assertTrue(R._fmt(m).startswith("Acc 22.00%"))
        m["setting"] = "qlora"
        self.assertTrue(R._fmt(m).startswith("Acc 5.00%"))

    def test_per_class_both_modes(self):
        rows = [{"label": 2, "pred_strict": None, "pred_lenient": 2},
                {"label": 2, "pred_strict": 2, "pred_lenient": 2},
                {"label": 29, "pred_strict": None, "pred_lenient": 29}]
        s, l = GR.per_class_counts(rows, "strict"), GR.per_class_counts(rows, "lenient")
        self.assertEqual(s[G.CLASS_NAMES[2]], "1/2")
        self.assertEqual(l[G.CLASS_NAMES[2]], "2/2")
        self.assertEqual(s[G.CLASS_NAMES[29]], "0/1")


class Report(unittest.TestCase):
    def test_single_pass_latency_and_nvidia_smi(self):
        m = {"accuracy": 0.36, "wilson95": [0.3, 0.4], "total": 50, "mean_sample_latency_s": 1.1,
             "mean_pair_latency_s": None, "efficiency": {"mean_latency_ms": None}}
        self.assertIn("1.10 s/sample", R._fmt(m))
        self.assertNotIn("s/pair", R._fmt(m))
        m.update(mean_pair_latency_s=0.5, peak_gpu_mem_gb_nvidia_smi=4.1)
        self.assertIn("1.10 s/sample, 0.500 s/pair", R._fmt(m))
        self.assertIn("4.10 GB (nvidia-smi)", R._fmt(m))

    def test_ratios(self):
        ms = {"vit_base16": {"accuracy": 0.930, "efficiency": {"mean_latency_ms": 21, "peak_vram_allocated_gb": 0.36}},
              "qlora": {"strict": {"accuracy": 0.926}, "efficiency": {"mean_latency_ms": 769, "peak_vram_allocated_gb": 4.49}},
              "zeroshot_subset215": {"efficiency": {"mean_latency_ms": 2370, "peak_vram_allocated_gb": 4.72}}}
        r = R._gtsrb_ratios(ms)
        self.assertIn("QLoRA/ViT latency 36.6x", r)
        self.assertIn("zero-shot/ViT latency 112.9x", r)
        self.assertIn("QLoRA/ViT VRAM 12.5x", r)
        self.assertIn("-68%", r)
        self.assertIn("gap 0.4 pp", r)
        self.assertIsNone(R._gtsrb_ratios({"qlora": ms["qlora"]}))

    def test_main_skips_limit_and_adds_train_rows(self):
        with tempfile.TemporaryDirectory() as d:
            res, ck = Path(d, "results"), Path(d, "checkpoints")
            for setting, acc in (("ft_full", 0.7), ("ft_full_limit3", 1.0)):
                (res / "bddx" / setting).mkdir(parents=True)
                (res / "bddx" / setting / "metrics.json").write_text(json.dumps(
                    {"accuracy": acc, "wilson95": [0, 1], "total": 3, "mean_sample_latency_s": 3.7}))
            (ck / "gtsrb_qlora").mkdir(parents=True)
            (ck / "gtsrb_qlora" / "train_log.json").write_text(json.dumps(
                {"train_time_s": 70200, "peak_vram_gb": 5.4, "updates": 78418,
                 "history": [{"loss": 2.47, "acc": 0.728}, {"loss": 0.01, "acc": 0.997}]}))
            with mock.patch.object(R, "RESULTS", res), mock.patch.object(R, "CHECKPOINTS", ck), \
                    mock.patch("builtins.print"):
                R.main()
            out = (res / "SUMMARY.md").read_text()
        self.assertIn("| bddx | ft_full |", out)
        self.assertNotIn("_limit", out)
        self.assertIn("| gtsrb | train | 19.5 h, peak 5.40 GB, 78418 updates", out)
        self.assertIn("19.5 h, ~5.4 GB", out)


class Provenance(unittest.TestCase):
    def test_run_info(self):
        import argparse
        from mmllm_ads.common.utils import run_info
        ns = argparse.Namespace(seed=42, bits=8, adapter=None, out=Path("/x"), cams=["A", "B"])
        with mock.patch.dict("os.environ", {"MMLLM_ADS_NO_SYSTEM_PROMPT": "1"}):
            info = run_info(ns)
        self.assertEqual(info["args"]["seed"], 42)
        self.assertIsNone(info["args"]["adapter"])
        self.assertEqual(info["args"]["out"], "/x")
        self.assertFalse(info["system_prompt"])
        json.dumps(info)


class LlavaPoller(unittest.TestCase):
    def test_poller_tracks_peak_off_thread(self):
        try:
            from mmllm_ads.experiments.bddx.llava_baseline import GpuMemPoller
        except ImportError as e:  # requests not installed on this machine
            self.skipTest(str(e))
        vals = iter([1.0, 3.5, None, 2.0] + [0.5] * 1000)
        with GpuMemPoller(interval_s=0.001, probe=lambda: next(vals)) as p:
            import time
            time.sleep(0.05)
        self.assertEqual(p.peak, 3.5)
        self.assertFalse(p._t.is_alive())


if __name__ == "__main__":
    unittest.main()

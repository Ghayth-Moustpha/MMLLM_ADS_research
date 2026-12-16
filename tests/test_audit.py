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
        self.assertNotIn("unanimous", R._fmt(m))
        m.update(unanimous_frac=0.741, clear_majority_frac=0.193)
        self.assertIn("unanimous 74.1%, clear-majority 19.3%", R._fmt(m))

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
        self.assertIn("| bddx | random_guess | 25.0% (chance) | 25.0 |", out)
        self.assertIn("Chance levels: GTSRB 2.3% (1/43), BDD-X-MCQ 25%, DriveLM behaviour 25%", out)


class RetrievalLatency(unittest.TestCase):  # finding CC-06
    def test_stats_and_query_latency(self):
        from mmllm_ads.experiments.bddx import retrieval as RT
        self.assertEqual(RT.latency_stats([]), {"mean_ms": None, "p95_ms": None, "n": 0})
        st = RT.latency_stats([float(i) for i in range(1, 21)])
        self.assertEqual((st["mean_ms"], st["p95_ms"], st["n"]), (10.5, 19.0, 20))

        class Arr(list):
            def astype(self, t):
                return self
        ret = RT.SbertRetriever.__new__(RT.SbertRetriever)
        ret.model = mock.Mock(device="cpu", encode=mock.Mock(return_value=Arr([[0.0]])))
        ret.index = mock.Mock()
        out = ret.query_latency([{"action": "a"}] * 5, k=3, n=3)
        self.assertEqual((out["n"], out["device"]), (3, "cpu"))
        self.assertEqual(ret.index.search.call_count, 3)
        self.assertEqual(ret.index.search.call_args[0][1], 4)

    def test_report_line(self):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d, "results")
            (res / "bddx").mkdir(parents=True)
            (res / "bddx" / "retrieval_latency.json").write_text(json.dumps(
                {"mean_ms": 7.25, "p95_ms": 9.5, "n": 200, "device": "cuda:0"}))
            with mock.patch.object(R, "RESULTS", res), mock.patch.object(R, "CHECKPOINTS", Path(d, "ck")), \
                    mock.patch("builtins.print"):
                R.main()
            out = (res / "SUMMARY.md").read_text()
        self.assertIn("retrieval latency: mean 7.2 ms, p95 9.5 ms per query (n=200, cuda:0) (thesis: <10 ms)", out)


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


class DriveLMSafeAutoProtocol(unittest.TestCase):
    QA = {"perception": [{"Q": "What are the important objects?", "A": "a car"}],
          "planning": [{"Q": "In this scenario, what are safe actions to take for the ego vehicle?",
                        "A": "Keep going."},
                       {"Q": "What is the priority?", "A": "x"}],
          "behavior": [{"Q": "Predict the behavior of the ego vehicle. A. a B. b", "A": "A"}]}

    def test_safeauto_qa_order(self):
        from mmllm_ads.experiments.drivelm import data as D
        qa = D.safeauto_qa(self.QA)
        self.assertEqual([t for t, _, _ in qa], ["planning", "behavior"])
        self.assertEqual(qa[0][2], "Keep going.")

    def test_prior_questions(self):
        from mmllm_ads.experiments.drivelm import data as D
        e = {"conversations": [
            {"from": "human", "value": "Following multi-view images record the driving scenario: "
                                       "CAM_FRONT: <image>\nIn this scenario, what are safe actions to take?"},
            {"from": "gpt", "value": ""},
            {"from": "human", "value": "Predict the behavior of the ego vehicle. Please select ..."},
            {"from": "gpt", "value": ""},
            {"from": "human", "value": "Predict the position of the ego vehicle."},
            {"from": "gpt", "value": ""}]}
        self.assertEqual(D.safeauto_prior_questions(e), ["In this scenario, what are safe actions to take?"])
        self.assertEqual(D.safeauto_prior_questions({"conversations": e["conversations"][2:]}), [])
        self.assertEqual(D.safeauto_prior_questions(None), [])

    def test_load_train_future_filter(self):
        from mmllm_ads.experiments.drivelm import data as D
        with tempfile.TemporaryDirectory() as d:
            info = Path(d, "DriveLM_train", "info")
            info.mkdir(parents=True)
            for i, n in enumerate((7, 5)):
                info.joinpath(f"{i}.json").write_text(json.dumps(
                    {"scene_token": "s", "sample_token": str(i), "images": [], "QA": self.QA,
                     "future_info": {"positions": [[0, 0]] * n}}))
            fr = D.load_train(Path(d))
        self.assertEqual([f["full_future"] for f in fr], [True, False])
        self.assertEqual(len(fr[0]["qa"]), 4)
        self.assertEqual(len(fr[0]["qa_safeauto"]), 2)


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

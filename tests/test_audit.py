"""CPU-only tests for the overnight-audit fixes (no torch / data needed).

    python -m unittest discover -s tests -v
"""

import unittest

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

"""CPU-only tests for the round-5 overnight-audit report fixes (SUMMARY.md rows vs the thesis).

    python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mmllm_ads import report as R


def _summary(files: dict) -> str:
    """Write {relative path: json obj} under a temp root, run report.main(), return SUMMARY.md."""
    with tempfile.TemporaryDirectory() as d:
        for rel, obj in files.items():
            f = Path(d, rel)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(obj))
        res = Path(d, "results")
        with mock.patch.object(R, "RESULTS", res), mock.patch.object(R, "CHECKPOINTS", Path(d, "ck")), \
                mock.patch("builtins.print"):
            R.main()
        return (res / "SUMMARY.md").read_text()


class TrainRowEpochEndsAndParams(unittest.TestCase):  # gap GC-R4-1 (thesis L7888-7897, L8110-8123)
    def test_train_row(self):
        hist = [{"epoch": 0, "update": 1, "loss": 2.47, "acc": 0.728},
                {"epoch": 0, "update": 50, "loss": 0.1, "acc": 0.95},
                {"epoch": 0, "update": 70, "loss": 0.025, "acc": 0.992, "epoch_end": True},
                {"epoch": 1, "update": 140, "loss": 0.010, "acc": 0.997, "epoch_end": True}]
        log = {"train_time_s": 3600, "updates": 140, "history": hist,
               "lora": {"trainable": 7569408, "total": 1205810176}}
        out = _summary({"ck/gtsrb_qlora/train_log.json": log})
        self.assertIn("loss 2.470->0.010, acc 0.728->0.997", out)
        self.assertIn("ep1 end loss 0.025/acc 0.992; ep2 end loss 0.010/acc 0.997", out)
        self.assertIn("7,569,408 / 1,205,810,176 trainable (0.63%)", out)
        self.assertIn("2.47 -> 0.025 (ep1) -> 0.010 (ep2)", out)

    def test_old_log_without_total(self):
        log = {"history": [{"epoch": 0, "loss": 1.0, "acc": 0.5}], "lora": {"trainable": 10}}
        row = R._fmt_train(log)
        self.assertIn("ep1 end loss 1.000/acc 0.500", row)
        self.assertNotIn("trainable", row)


class OpenEndedBleu23(unittest.TestCase):  # gap BDDX-COV-1 (thesis ~L9336-9364, Table 12)
    M = {"BLEU-1": 25.18, "BLEU-2": 20.52, "BLEU-3": 19.36, "BLEU-4": 18.98, "ROUGE-L": 26.36, "METEOR": 21.16}

    def test_row(self):
        out = _summary({"results/bddx/open_why_2f_rag/metrics.json": self.M})
        row = "B1 25.18 B2 20.52 B3 19.36 B4 18.98 R-L 26.36 M 21.16"
        self.assertIn(f"| bddx | open_why_2f_rag | {row} | {row} |", out)

    def test_old_metrics_without_b23(self):
        m = {k: v for k, v in self.M.items() if k not in ("BLEU-2", "BLEU-3")}
        self.assertEqual(R._fmt(m), "B1 25.18 B4 18.98 R-L 26.36 M 21.16")


if __name__ == "__main__":
    unittest.main()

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
        self.assertIn("ep1 last logged loss 1.000/acc 0.500", row)
        self.assertNotIn("end loss", row)
        self.assertNotIn("trainable", row)

    def test_unflagged_last_record_not_called_end(self):  # finding R5-REG-1 (log before d8ed3db)
        hist = [{"epoch": 0, "update": 1, "loss": 2.0, "acc": 0.7},
                {"epoch": 0, "update": 50, "loss": 0.1, "acc": 0.95}]
        row = R._fmt_train({"history": hist})
        self.assertIn("ep1 last logged (update 50) loss 0.100/acc 0.950", row)
        self.assertNotIn("end loss", row)

    def test_flagged_and_truncated_epochs(self):  # finding R5-REG-1
        hist = [{"epoch": 0, "update": 70, "loss": 0.025, "acc": 0.992, "epoch_end": True},
                {"epoch": 1, "update": 90, "loss": 0.02, "acc": 0.99, "truncated": True}]
        row = R._fmt_train({"history": hist})
        self.assertIn("ep1 end loss 0.025/acc 0.992; ep2 truncated (update 90) loss 0.020/acc 0.990", row)


class OpenEndedBleu23(unittest.TestCase):  # gap BDDX-COV-1 (thesis ~L9336-9364, Table 12)
    M = {"BLEU-1": 25.18, "BLEU-2": 20.52, "BLEU-3": 19.36, "BLEU-4": 18.98, "ROUGE-L": 26.36, "METEOR": 21.16}

    def test_row(self):
        out = _summary({"results/bddx/open_why_2f_rag/metrics.json": self.M})
        row = "B1 25.18 B2 20.52 B3 19.36 B4 18.98 R-L 26.36 M 21.16"
        self.assertIn(f"| bddx | open_why_2f_rag | {row} | {row} |", out)

    def test_old_metrics_without_b23(self):
        m = {k: v for k, v in self.M.items() if k not in ("BLEU-2", "BLEU-3")}
        self.assertEqual(R._fmt(m), "B1 25.18 B4 18.98 R-L 26.36 M 21.16")


class BddxDerivedLine(unittest.TestCase):  # gap BDDX-COV-2 (thesis L9008-9045, L9188-9190)
    def test_line(self):
        out = _summary({
            "results/bddx/zs_full/metrics.json": {"accuracy": 0.54, "wilson95": [0.4, 0.67], "total": 50},
            "results/bddx/ft_full/metrics.json": {"accuracy": 0.7068, "wilson95": [0.691, 0.722], "total": 3278},
            "results/bddx/llava7b_q4_0/metrics.json": {"accuracy": 0.4914, "wilson95": [0.474, 0.509],
                                                       "total": 3278}})
        line = next(x for x in out.splitlines() if x.startswith("BDD-X-MCQ:"))
        self.assertIn("ft_full - zs_full 16.68 pp (relative +31%)", line)
        self.assertIn("ft_full - llava7b_q4_0 21.54 pp, Wilson CIs overlap: no", line)
        self.assertTrue(line.endswith("(thesis: +16.68 pp, ~31%, 21.5 pp, non-overlapping)"))

    def test_partial(self):
        zs = {"accuracy": 0.54, "wilson95": [0.4, 0.67]}
        ft = {"accuracy": 0.7068, "wilson95": [0.5, 0.8]}
        self.assertIsNone(R._bddx_derived({"ft_full": ft}))
        line = R._bddx_derived({"ft_full": ft, "zs_full": zs})
        self.assertNotIn("llava", line)
        self.assertIn("overlap: yes", R._bddx_derived(
            {"ft_full": ft, "zs_full": zs, "llava7b_q4_0": {"accuracy": 0.6, "wilson95": [0.55, 0.65]}}))
        self.assertIsNone(R._bddx_derived({"ft_full": ft, "zs_full": {"accuracy": 0.0}}))


if __name__ == "__main__":
    unittest.main()

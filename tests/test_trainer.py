"""CPU-only tests of the training loop bookkeeping in models/trainer.py.

torch / transformers / the DeepSeek wrapper are replaced by tiny stand-ins, so only the
loop logic (log list, multi-turn examples, resume) is exercised, not the maths.

    python -m unittest discover -s tests -v
"""

import contextlib
import importlib
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _State:
    def __init__(self, *a, **k):
        self.n = 0

    def state_dict(self):
        return {"n": self.n}

    def load_state_dict(self, d):
        self.n = d["n"]


class _Opt(_State):
    def step(self):
        self.n += 1

    def zero_grad(self, set_to_none=True):
        pass


class _Scaler(_State):
    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def step(self, opt):
        opt.step()

    def update(self):
        pass


class _Sched(_State):
    def step(self):
        self.n += 1

    def get_last_lr(self):
        return [1e-4]


class _Loss:
    def __truediv__(self, k):
        return self

    def backward(self):
        pass

    def item(self):
        return 0.5


class _Model:
    def __init__(self):
        self.saved = []

    def parameters(self):
        return [types.SimpleNamespace(requires_grad=True, grad=None)]

    def train(self):
        pass

    def eval(self):
        pass

    def save_pretrained(self, path):
        self.saved.append(Path(path).name)


def _fake_modules(calls):
    torch = types.ModuleType("torch")
    torch.optim = types.SimpleNamespace(AdamW=_Opt)
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, reset_peak_memory_stats=lambda: None,
                                       amp=types.SimpleNamespace(GradScaler=_Scaler))
    torch.autocast = lambda *a, **k: contextlib.nullcontext()
    torch.float16 = "float16"
    torch.nn = types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda *a, **k: None))

    def save(obj, f):
        with open(f, "wb") as fh:
            pickle.dump(obj, fh)

    def load(f, map_location=None, weights_only=None):
        with open(f, "rb") as fh:
            return pickle.load(fh)

    torch.save, torch.load = save, load
    tf = types.ModuleType("transformers")
    tf.get_cosine_schedule_with_warmup = lambda opt, warm, total: _Sched()
    ds = types.ModuleType("mmllm_ads.models.deepseek")
    ds.VLM = object

    def build_train_inputs(vlm, content, images, answer, add_eos, history=()):
        calls.append(history)
        return "batch", "labels"

    ds.build_train_inputs = build_train_inputs
    return {"torch": torch, "transformers": tf, "mmllm_ads.models.deepseek": ds}


class TrainerLoop(unittest.TestCase):
    def setUp(self):
        self.calls = []
        patcher = mock.patch.dict(sys.modules, _fake_modules(self.calls))
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("mmllm_ads.models.trainer", None)
        self.T = importlib.import_module("mmllm_ads.models.trainer")
        self.T.answer_loss = lambda core, batch, labels: (_Loss(), 1.0)
        self.T._load_adapter = lambda model, path: None
        self.tmp = Path(tempfile.mkdtemp())

    def _vlm(self):
        return types.SimpleNamespace(model=_Model(), core=None, lora_info=None)

    def _check_log(self, summary, n):
        self.assertIsInstance(summary["history"], list)
        self.assertEqual(len(summary["history"]), n)
        for rec in summary["history"]:
            self.assertIsInstance(rec, dict)
            self.assertIn("loss", rec)
        on_disk = json.loads((self.tmp / "train_log.json").read_text())["history"]
        self.assertTrue(all(isinstance(r, dict) and "loss" in r for r in on_disk))

    def test_single_turn_log_not_clobbered(self):  # findings RM-1 / RP-1 / DT-1 / CC-01
        exs = [("q <image_placeholder>", ["img"], "a", True)] * 3
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=1, log_every=1)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self._check_log(s, 3)
        self.assertEqual(self.calls, [(), (), ()])

    def test_multi_turn_log_not_clobbered(self):
        turns = [("safe actions?", "keep going")]
        exs = [("behaviour?", ["img"], "B", True, list(turns))] * 2
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=1, log_every=1)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self._check_log(s, 2)
        self.assertEqual(self.calls, [turns, turns])

    def test_resume_after_max_steps_is_noop(self):  # finding RM-3
        exs = [("q", ["img"], "a", True)] * 4
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=3, max_steps=2, log_every=1, resume=True)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self.assertEqual(s["updates"], 2)
        n_calls = len(self.calls)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self.assertEqual(s["updates"], 2)
        self.assertEqual(len(self.calls), n_calls)
        self._check_log(s, 2)

    def test_partial_window_flush_logs_and_respects_max_steps(self):  # finding XC-F1-1
        turns = [("safe actions?", "keep going")]
        exs = [("behaviour?", ["img"], "B", True, list(turns))] * 4
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=3, grad_accum=8, max_steps=2, log_every=1)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self.assertEqual(s["updates"], 2)
        self.assertEqual(s["examples_seen"], 8)
        self._check_log(s, 2)
        self.assertEqual([r["update"] for r in s["history"]], [1, 2])

    def test_full_and_flushed_windows_both_logged(self):
        exs = [("q", ["img"], "a", True)] * 5
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=2, grad_accum=2, log_every=1)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self.assertEqual(s["updates"], 6)  # 2 full + 1 flushed per epoch
        self._check_log(s, 6)

    def test_first_update_and_epoch_end_logged(self):  # gap GC-R4-1 (thesis L8110-8123)
        exs = [("q", ["img"], "a", True)] * 3
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=2, log_every=50)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self.assertEqual(s["updates"], 6)
        h = s["history"]
        self.assertEqual([(r["epoch"], r["update"]) for r in h], [(0, 1), (0, 3), (1, 6)])
        self.assertEqual(h[0]["step"], 1)  # the single first update, not a 50-update mean
        self.assertNotIn("epoch_end", h[0])
        self.assertTrue(h[1]["epoch_end"] and h[2]["epoch_end"])
        self._check_log(s, 3)

    def test_epoch_end_not_duplicated_after_logged_update(self):
        exs = [("q", ["img"], "a", True)] * 4
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=1, log_every=2)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        self.assertEqual([r["update"] for r in s["history"]], [1, 2, 4])
        self.assertTrue(s["history"][-1]["epoch_end"])  # the update-4 record is the epoch's end point

    def test_max_steps_mid_epoch_marked_truncated(self):  # finding R5-REG-1
        exs = [("q", ["img"], "a", True)] * 4
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=2, max_steps=3, log_every=50)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        h = s["history"]
        self.assertEqual([r["update"] for r in h], [1, 3])
        self.assertTrue(h[-1]["truncated"])
        self.assertNotIn("epoch_end", h[-1])

    def test_max_steps_at_epoch_boundary_is_epoch_end(self):  # finding R5-REG-1
        exs = [("q", ["img"], "a", True)] * 4
        cfg = self.T.TrainConfig(out_dir=str(self.tmp), epochs=2, max_steps=4, log_every=50)
        s = self.T.train(self._vlm(), lambda e: exs, len(exs), cfg)
        h = s["history"]
        self.assertTrue(h[-1]["epoch_end"])
        self.assertNotIn("truncated", h[-1])


if __name__ == "__main__":
    unittest.main()

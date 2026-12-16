"""CPU-only tests for the round-2 overnight-audit fixes (torch / peft replaced by stand-ins).

    python -m unittest discover -s tests -v
"""

import importlib
import sys
import types
import unittest
from unittest import mock


def _import_with_fake_torch(name):
    """Import a module that does `import torch` at top level, with a stand-in torch."""
    torch = types.ModuleType("torch")
    torch.float32 = "float32"
    torch.no_grad = lambda: (lambda f: f)
    patcher = mock.patch.dict(sys.modules, {"torch": torch})
    patcher.start()
    for m in [k for k in sys.modules if k == name or k.startswith("mmllm_ads.models.deepseek")]:
        sys.modules.pop(m, None)
    try:
        return importlib.import_module(name), patcher
    except Exception:
        patcher.stop()
        raise


class AddLoraBits16(unittest.TestCase):  # finding MODEL-R1-01
    def setUp(self):
        self.ds, patcher = _import_with_fake_torch("mmllm_ads.models.deepseek")
        self.addCleanup(patcher.stop)
        self.addCleanup(self._forget)

    @staticmethod
    def _forget():
        sys.modules.pop("mmllm_ads.models.deepseek", None)
        pkg = sys.modules.get("mmllm_ads.models")
        if pkg is not None and hasattr(pkg, "deepseek"):
            delattr(pkg, "deepseek")

    def _peft(self):
        """Mimic peft 0.10.0: non-quantised + grad-ckpt -> model.enable_input_require_grads()."""
        peft = types.ModuleType("peft")
        peft.LoraConfig = lambda **k: k

        def get_peft_model(model, cfg):
            if model.is_gradient_checkpointing and not getattr(model, "is_loaded_in_8bit", False):
                model.enable_input_require_grads()
            return model

        peft.get_peft_model = get_peft_model
        return peft

    def _model(self, quantised=False):
        embed = object()

        class LM:
            def get_input_embeddings(self):
                return embed

        class MultiModality:  # PreTrainedModel defaults, as for MultiModalityCausalLM
            is_gradient_checkpointing = True

            def __init__(self):
                self.language_model = LM()
                self.hooked = None
                if quantised:
                    self.is_loaded_in_8bit = True

            def get_input_embeddings(self):
                raise NotImplementedError

            def enable_input_require_grads(self):
                self.hooked = self.get_input_embeddings()

            def parameters(self):
                return [types.SimpleNamespace(requires_grad=True, dtype="float32", numel=lambda: 4)]

        return MultiModality(), embed

    def test_bits16_does_not_raise(self):
        model, embed = self._model()
        vlm = types.SimpleNamespace(model=model)
        with mock.patch.dict(sys.modules, {"peft": self._peft()}):
            out = self.ds.add_lora(vlm)
        self.assertEqual(out.lora_info["r"], 8)
        self.assertIs(out.model.get_input_embeddings(), embed)

    def test_bits16_no_input_grad_hook(self):  # finding MODEL-R2-01
        # The hook would make the frozen embedding output a leaf requiring grad, and DeepSeek-VL's
        # in-place image splice on it raises under grad mode; add_lora must keep it out.
        model, _ = self._model()
        with mock.patch.dict(sys.modules, {"peft": self._peft()}):
            out = self.ds.add_lora(types.SimpleNamespace(model=model))
        self.assertIsNone(out.model.hooked)
        self.assertNotIn("enable_input_require_grads", vars(out.model))  # class method restored

    def test_stray_hook_removed(self):  # finding MODEL-R2-01 (defensive path)
        model, _ = self._model()
        removed = []
        model._require_grads_hook = types.SimpleNamespace(remove=lambda: removed.append(1))
        with mock.patch.dict(sys.modules, {"peft": self._peft()}):
            out = self.ds.add_lora(types.SimpleNamespace(model=model))
        self.assertEqual(removed, [1])
        self.assertFalse(hasattr(out.model, "_require_grads_hook"))

    def test_quantised_path_unchanged(self):
        model, _ = self._model(quantised=True)
        with mock.patch.dict(sys.modules, {"peft": self._peft()}):
            out = self.ds.add_lora(types.SimpleNamespace(model=model))
        self.assertIsNone(out.model.hooked)


class BddxOpenPrompts(unittest.TestCase):  # finding BDDX-OPEN-P1
    def setUp(self):
        sys.modules.pop("mmllm_ads.experiments.bddx.prompts", None)
        self.P, patcher = _import_with_fake_torch("mmllm_ads.experiments.bddx.prompts")
        self.addCleanup(patcher.stop)
        self.addCleanup(AddLoraBits16._forget)
        self.addCleanup(self._forget)

    @staticmethod
    def _forget():
        sys.modules.pop("mmllm_ads.experiments.bddx.prompts", None)
        pkg = sys.modules.get("mmllm_ads.experiments.bddx")
        if pkg is not None and hasattr(pkg, "prompts"):
            delattr(pkg, "prompts")

    def test_no_duplicated_subject(self):
        for v in self.P.OPEN_PROMPTS:
            q = self.P.open_prompt(v, "The car slows down.", [], 1)
            self.assertNotIn("ego car the car", q.lower(), v)
            self.assertNotIn("..", q, v)
        q = self.P.open_prompt("p_natural", "The car slows down.", [], 1)
        self.assertIn("The car slows down. Looking at the driving scene", q)
        self.assertIn("Why the car slows down?", self.P.open_prompt("why", "The car slows down.", [], 1))


class GtsrbLenientPhrasings(unittest.TestCase):  # finding GDD-2
    def test_phrasings(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {"Go straight or turn right": 36, "Go straight or turn left": 37,
                 "straight ahead or right": 36, "end of all restrictions": 32, "No trucks allowed": 16,
                 "Turn right ahead": 33, "turn left": 34, "go straight ahead": 35, "speed limit 80": 5,
                 "end of speed limit 80": 6, "end of all speed and passing limits": 32,
                 "No overtaking for trucks": 10, "no passing": 9}
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)


class GtsrbIntersectionAndBoundaries(unittest.TestCase):  # finding GDD-R2-1
    def test_lenient(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {"This sign indicates a roundabout intersection.": 40,
                 "Traffic lights ahead at the intersection": 26,
                 "Turn right at the next intersection": 33,
                 "Go straight through the intersection": 35,
                 "Keep left at the intersection": 39,
                 "Right-of-way at the next intersection": 11,
                 "You have the right of way": 11,
                 "Dangerous crossroads ahead": 11,
                 "This is a yield to pedestrians sign": 13}
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)
        self.assertNotEqual(G.match_lenient("No stopping"), 14)

    def test_strict(self):
        from mmllm_ads.experiments.gtsrb import data as G
        self.assertIsNone(G.match_strict("No stopping"))
        self.assertEqual(G.match_strict("This is a yield to pedestrians sign"), 13)
        self.assertEqual(G.match_strict("No passing for vehicles over 3.5 metric tons"), 10)
        self.assertEqual(G.match_strict("End of no passing by vehicles over 3.5 metric tons"), 42)
        for i, name in enumerate(G.CLASS_NAMES):
            self.assertEqual(G.match_strict(name), i, name)


class GtsrbLenientRefinesGenericStrictHit(unittest.TestCase):  # finding GDD-R3-1
    def test_specific_sibling_wins(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {"No passing for trucks": 10, "No passing for heavy goods vehicles": 10,
                 "No passing for lorries": 10, "No passing for vehicles over 3.5 tons": 10,
                 "No vehicles over 3.5 tonnes": 16, "End of no passing for trucks": 42,
                 "End of no passing for heavy vehicles": 42,
                 "This sign indicates the end of the no passing zone": 41,
                 "end of the no overtaking zone": 41,
                 "Go straight or turn right ahead": 36, "You may go straight or turn left ahead": 37}
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)

    def test_plain_names_unchanged(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {"No passing": 9, "No vehicles": 15, "Turn right ahead": 33, "Turn left ahead": 34,
                 "End of no passing": 41, "Stop": 14}
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)
        for i, name in enumerate(G.CLASS_NAMES):
            self.assertEqual(G.match_lenient(name), i, name)


class BddxLimitedPrepare(unittest.TestCase):  # finding SRD-1
    def setUp(self):
        for m in ("mmllm_ads.experiments.bddx.run", "mmllm_ads.experiments.bddx.prompts"):
            sys.modules.pop(m, None)
        self.R, patcher = _import_with_fake_torch("mmllm_ads.experiments.bddx.run")
        self.addCleanup(patcher.stop)
        self.addCleanup(AddLoraBits16._forget)
        self.addCleanup(BddxOpenPrompts._forget)
        self.addCleanup(lambda: sys.modules.pop("mmllm_ads.experiments.bddx.run", None))

    def test_suffix(self):
        import json
        import tempfile
        from pathlib import Path

        d = Path(tempfile.mkdtemp())
        self.assertEqual(self.R.prep_limit_suffix(d), "")  # no marker (older prepare)
        (d / "prep_meta.json").write_text(json.dumps({"limit": None, "train": 1, "test": 1}))
        self.assertEqual(self.R.prep_limit_suffix(d), "")
        (d / "prep_meta.json").write_text(json.dumps({"limit": 200, "train": 160, "test": 40}))
        suffix = self.R.prep_limit_suffix(d)
        self.assertEqual(suffix, "_limitprep200")
        self.assertIn("_limit", "zs_full" + suffix)  # report.py skips *_limit* settings

    def test_max_new_tokens_per_command(self):  # finding SRD-R2-1
        seen = {}
        for cmd in ("open", "eval"):
            for argv, want in (([], 48 if cmd == "open" else 4), (["--max-new-tokens", "64"], 64)):
                with mock.patch.object(self.R, f"cmd_{cmd}", lambda a: seen.update(a=a)), \
                        mock.patch.object(self.R, "seed_everything", lambda s: None), \
                        mock.patch.object(sys, "argv", ["run", cmd] + argv):
                    self.R.main()
                self.assertEqual(seen["a"].max_new_tokens, want, (cmd, argv))


class DownloadCheckSkipsGated(unittest.TestCase):  # finding SRD-R2-2
    def test_check_without_token(self):
        stubs = {}
        for mod in ("requests", "tqdm"):  # stand-ins when not installed (no network is used)
            try:
                importlib.import_module(mod)
            except ImportError:
                stub = types.ModuleType(mod)
                stub.tqdm = lambda *a, **k: None
                stubs[mod] = stub
        with mock.patch.dict(sys.modules, stubs):
            sys.modules.pop("mmllm_ads.data.download", None)
            from mmllm_ads.data import download as D
        self.addCleanup(lambda: sys.modules.pop("mmllm_ads.data.download", None))
        checked = []
        fake_check = lambda ds, token: checked.append(ds.name) or True
        with mock.patch.object(D, "check_dataset", fake_check), \
                mock.patch.object(D, "resolve_token", lambda t: None):
            self.assertEqual(D.main(["--check"]), 0)
        gated = [k for k, d in D.DATASETS.items() if d.gated]
        self.assertTrue(gated)
        self.assertFalse(set(gated) & set(checked))
        self.assertTrue(set(D.DEFAULT_SET) <= set(checked))
        checked.clear()
        with mock.patch.object(D, "check_dataset", fake_check), \
                mock.patch.object(D, "resolve_token", lambda t: "tok"):
            D.main(["--check"])
        self.assertEqual(sorted(checked), sorted(D.DATASETS))


if __name__ == "__main__":
    unittest.main()

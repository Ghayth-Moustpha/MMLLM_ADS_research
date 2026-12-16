"""CPU-only tests for the round-3 overnight-audit fixes.

    python -m unittest discover -s tests -v
"""

import importlib
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock


class GtsrbRefinementAnchoredToStrictHit(unittest.TestCase):  # findings XC-1, TD-R1-1
    def test_later_mentions_do_not_relabel(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {
            "No passing. Once you see the end of no passing sign, you may overtake again.": 9,
            "This is a No passing sign. It stays in force until an End of no passing sign.": 9,
            "No passing. Cars and trucks must not overtake other vehicles.": 9,
            "No vehicles. This sign means no vehicles of any kind, including cars and trucks, may enter.": 15,
            "No vehicles: the sign prohibits all vehicles, from bicycles to heavy trucks.": 15,
            "Turn left ahead. Unlike the go straight or turn left sign, only left turns are allowed.": 34,
            "No vehicles sign: no vehicles of any kind, including trucks, may enter.": 15,
            "This is a no passing sign; trucks are also not allowed to overtake.": 9,
            "This is a No passing sign. It is not the end of no passing sign.": 9,
            "The sign means turn right ahead; it is not the go straight or right sign.": 33,
        }
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)
            self.assertEqual(G.match_strict(text), cls, text)

    def test_covering_sibling_still_refines(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {"No passing for trucks": 10, "The sign is no vehicles over 3.5 tons": 16,
                 "End of no passing by vehicles over 3.5 metric tons": 42,
                 "No passing for vehicles over 3.5 tons": 10, "No overtaking for trucks": 10,
                 "This sign is end of the no passing zone": 41, "Go straight or turn right ahead": 36,
                 "End of no passing for trucks. Cars may overtake.": 42,
                 "No vehicles over 3.5 tonnes. Trucks may not enter.": 16}
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)


class DownloadNoExtractNotStamped(unittest.TestCase):  # finding DATA-TRACE-1
    def setUp(self):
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
        self.D = D

    def test_no_extract_then_extract(self):
        from mmllm_ads.data.registry import Dataset, RemoteFile
        D = self.D
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = Dataset(name="toy", level="t", description="", files=(
                RemoteFile("pack.zip", 10, url="http://example.invalid/pack.zip"),
                RemoteFile("ann.json", 2, url="http://example.invalid/ann.json", extract=False)))
            (root / "toy").mkdir()

            def fake_http(rf, out):
                if rf.filename == "pack.zip":
                    with zipfile.ZipFile(out, "w") as zf:
                        zf.writestr("Final_Training/x.txt", "x")
                else:
                    out.write_text("{}")

            with mock.patch.object(D, "http_download", fake_http) as _:
                D.download_dataset(ds, root, None, extract=False, keep=False)
                self.assertFalse((root / "toy/.done/pack.zip").exists())
                self.assertTrue((root / "toy/.done/ann.json").exists())
                self.assertTrue((root / "toy/pack.zip").exists())
                with mock.patch.object(D, "http_download", side_effect=AssertionError("re-download")):
                    D.download_dataset(ds, root, None, extract=True, keep=False)
            self.assertTrue((root / "toy/Final_Training/x.txt").exists())
            self.assertTrue((root / "toy/.done/pack.zip").exists())
            self.assertFalse((root / "toy/pack.zip").exists())


if __name__ == "__main__":
    unittest.main()


class GtsrbLenientEarliestMention(unittest.TestCase):  # findings XC-R2-1, TD-R2-1
    def test_trailing_advice_does_not_relabel(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {
            "Pedestrian crossing ahead, yield to pedestrians.": 27,
            "This sign indicates a pedestrian crossing ahead. Drivers should reduce their speed "
            "and be prepared to stop within 50 meters.": 27,
            "A roundabout. Give way to traffic in the roundabout.": 40,
            "Bicycle crossing. Cyclists may cross; reduce speed to 30.": 29,
            "This sign indicates a roundabout ahead. Vehicles must turn right and travel "
            "counterclockwise.": 40,
            "The traffic sign indicates a speed limit of 50 kilometers per hour. This means drivers "
            "must not exceed 50 km/h in this area, which helps ensure the safety of pedestrians "
            "and other road users.": 2,
            "This sign indicates a speed limit of 100 km/h. Drivers should slow down and be "
            "prepared to stop if necessary.": 7,
            "The sign shows a bicycle symbol, indicating a bicycle crossing. Drivers should watch "
            "for cyclists and yield to them.": 29,
            "The speed limit is 30 km/h. This sign is commonly found near schools and areas with "
            "children crossing.": 1,
        }
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)

    def test_specificity_and_regressions(self):
        from mmllm_ads.experiments.gtsrb import data as G
        cases = {"speed limit 50 km/h": 2, "end of no passing by trucks": 42,
                 "yield to pedestrians": 13, "go straight or right": 36,
                 "Caution, slippery road ahead": 23, "Caution: road work ahead": 25,
                 "Caution sign": 18, "School zone, speed limit 30": 1, "Near a school": 28,
                 "This is a speed limit sign. It shows 50.": 2,
                 "End of speed limit 80 km/h": 6, "Vehicles over 3.5 tons prohibited": 16}
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)

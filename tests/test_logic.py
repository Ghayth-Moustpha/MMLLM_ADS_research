"""CPU-only tests of the pure-Python logic (no torch / data needed).

    python -m unittest discover -s tests -v
"""

import random
import unittest

from mmllm_ads.common.stats import macro_f1, majority_vote, wilson_ci
from mmllm_ads.experiments.bddx import data as B
from mmllm_ads.experiments.bddx import frames as F
from mmllm_ads.experiments.bddx.retrieval import open_ended_topk
from mmllm_ads.experiments.drivelm import data as D
from mmllm_ads.experiments.gtsrb import data as G


class Stats(unittest.TestCase):
    def test_wilson_matches_thesis(self):
        # thesis: LightRAG-Driver 2317/3278 -> [69.1, 72.2]; LLaVA 1611/3278 -> [47.4, 50.9]
        lo, hi = wilson_ci(2317, 3278)
        self.assertEqual((round(100 * lo, 1), round(100 * hi, 1)), (69.1, 72.2))
        lo, hi = wilson_ci(1611, 3278)
        self.assertEqual((round(100 * lo, 1), round(100 * hi, 1)), (47.4, 50.9))
        lo, hi = wilson_ci(47, 215)  # zero-shot GTSRB 21.9% -> [16.9, 27.9]
        self.assertEqual((round(100 * lo, 1), round(100 * hi, 1)), (16.9, 27.9))

    def test_macro_f1_and_vote(self):
        self.assertAlmostEqual(macro_f1([0, 1, 1], [0, 1, 1]), 1.0)
        self.assertEqual(majority_vote(["a", "b", "b", None, "a", "b"]), "b")
        self.assertEqual(majority_vote(["a", "b"]), "a")  # tie -> first
        self.assertIsNone(majority_vote([None, None]))


class Gtsrb(unittest.TestCase):
    def test_matching(self):
        self.assertEqual(G.match_strict("This is a Speed limit (50km/h) sign."), 2)
        self.assertEqual(G.match_strict("End of speed limit (80km/h)"), 6)  # earliest/longest wins over 'Speed limit (80km/h)'
        self.assertEqual(G.match_lenient("The speed limit is 100 km/h"), 7)
        self.assertEqual(G.match_lenient("It means you must stop."), 14)
        self.assertEqual(G.match_lenient("Give way to other traffic"), 13)
        self.assertEqual(G.match_lenient("Watch out for children"), 28)
        self.assertEqual(G.match_lenient("No overtaking for trucks"), 10)
        self.assertIsNone(G.match_lenient("a red and white sign"))
        self.assertIsNone(G.match_lenient("This is a warning sign"))  # too generic to credit
        self.assertEqual(G.match_strict("Speed limit (50 km/h)"), 2)

    def test_subset(self):
        items = [(f"{c}_{i}", c) for c in range(43) for i in range(20)]
        s = G.balanced_subset(items, 5, 42)
        self.assertEqual(len(s), 215)
        self.assertEqual(s, G.balanced_subset(items, 5, 42))


def _rec(i, action, just, clip=None):
    return {"id": str(i), "clip": clip or f"v{i}.mp4", "action": action, "justification": just,
            "category": B.action_category(action)}


class BddxMcq(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(B.action_category("The car slows down"), "slow")
        self.assertEqual(B.action_category("The car is stopped"), "stop")
        self.assertEqual(B.action_category("The car turns left"), "turn_left")
        self.assertEqual(B.action_category("The car merges into the right lane"), "lane_right")
        self.assertEqual(B.action_category("The car drives forward"), "forward")
        self.assertEqual(B.action_category("The car heads down the street"), "forward")
        self.assertEqual(B.action_category("The car is making a right hand turn"), "turn_right")
        self.assertEqual(B.action_category("The car is waiting at an intersection"), "stop")
        self.assertEqual(B.action_category("The car is picking up speed"), "accelerate")

    def test_split_sizes(self):
        recs = [_rec(i, "The car slows down", f"j{i}") for i in range(16390)]
        tr, te = B.split_by_clip(recs, 0.2, 42)
        self.assertEqual((len(tr), len(te)), (13112, 3278))  # thesis numbers
        self.assertFalse({r["clip"] for r in tr} & {r["clip"] for r in te})

    def test_mcq(self):
        acts = ["The car slows down", "The car accelerates", "The car turns left"]
        recs = [_rec(i, acts[i % 3], f"because reason {i}") for i in range(60)]
        mcq = B.build_mcq(recs, recs, 42)
        letters = set()
        for r, m in zip(recs, mcq):
            self.assertEqual(len(m["options"]), 4)
            self.assertEqual(len(set(m["options"])), 4)
            self.assertEqual(m["options"]["ABCD".index(m["answer"])], r["justification"])
            letters.add(m["answer"])
            by_just = {x["justification"]: x for x in recs}
            for o in m["options"]:  # distractors from the same category, other clips
                self.assertEqual(by_just[o]["category"], r["category"])
        self.assertEqual(letters, set("ABCD"))  # position bias removed

    def test_shuffle_and_parse(self):
        opts, ans = B.shuffle_options(["w", "x", "y", "z"], "C", random.Random(0))
        self.assertEqual(opts["ABCD".index(ans)], "y")
        self.assertEqual(B.parse_letter(" B"), "B")
        self.assertEqual(B.parse_letter("The answer is D."), "D")
        self.assertEqual(B.parse_letter("because the light is red", ["x", "because the light is red"]), "B")
        self.assertIsNone(B.parse_letter("no idea"))
        self.assertEqual(B.parse_letter("A because the light is red"), "A")  # leading letter wins
        self.assertIsNone(B.parse_letter("I see a car. A car is in front"))  # mid-text article
        self.assertEqual(B.parse_letter("(C) because the light is red"), "C")
        self.assertEqual(B.parse_letter("The correct answer is A."), "A")
        self.assertEqual(B.parse_letter("A"), "A")
        self.assertIsNone(B.parse_letter("because the", ["because the light is red", "because the car stopped"]))


class Frames(unittest.TestCase):
    def test_sensor_selection(self):
        n = 40
        speed = [10.0] * 20 + [10.0 - 0.5 * i for i in range(20)]  # braking from t=20
        course = [0.0] * 30 + [5.0 * i for i in range(10)]  # turn from t=30
        acc = [0.0] * 20 + [-2.0] * 20
        idx = F.sensor_indices({"speed": speed, "course": course, "acceleration": acc}, n, 4)
        self.assertEqual(len(idx), 4)
        self.assertEqual(idx, sorted(idx))
        self.assertTrue(all(i >= 20 for i in idx), idx)  # focuses on the decisive part
        flat = F.sensor_indices({"speed": [1.0] * 40}, n, 4)
        self.assertEqual(flat, F.uniform_indices(n, 4))  # flat signal -> uniform

    def test_short_clips_always_k(self):
        self.assertEqual(F.select_by_score([1.0, 2.0], 4), [0, 1, 1, 1])
        self.assertEqual(len(F.uniform_indices(2, 4)), 4)
        self.assertEqual(len(F.select_by_score([0.5] * 16, 1)), 1)

    def test_course_wraparound(self):
        s = F.sensor_scores({"course": [179.0, -179.0, -178.0]})
        self.assertLess(s[1], 0.6 * 2)  # 2 deg change, not 358

    def test_pairs(self):
        self.assertEqual(F.all_pairs(4), [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])


class Retrieval(unittest.TestCase):
    def test_open_ended(self):
        q = {"clip": "q", "action": "the car slows down", "color_sig": [1.0] * 192}
        pool = [{"clip": "q", "action": "the car slows down", "color_sig": [1.0] * 192},  # self, excluded
                {"clip": "a", "action": "the car slows down", "color_sig": [1.0] * 192},
                {"clip": "b", "action": "the car turns", "color_sig": [0.0] * 191 + [1.0]}]
        self.assertEqual(open_ended_topk(q, pool, 2), [1, 2])


class DriveLM(unittest.TestCase):
    Q = ("Predict the behavior of the ego vehicle. Please select the correct answer from the following "
         "options: A. The ego vehicle is steering to the right. The ego vehicle is driving with normal speed. "
         "B. The ego vehicle is slightly steering to the right. The ego vehicle is driving slowly.")

    def test_safeauto_parsing(self):
        self.assertEqual(D.parse_option_letter("B"), "B")
        opt = D.get_option(self.Q, "B")
        self.assertEqual(D.split_speed_course(opt), ("driving slowly", "slightly steering to the right"))

    def test_prompt_placeholders(self):
        p = D.prompt("Q?", D.CAMS)
        self.assertEqual(p.count("<image_placeholder>"), 6)


if __name__ == "__main__":
    unittest.main()

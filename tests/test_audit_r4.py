"""CPU-only tests for the round-4 overnight-audit fixes.

    python -m unittest discover -s tests -v
"""

import unittest

from mmllm_ads.experiments.gtsrb import data as G


class GtsrbWeakAliasesAreWholeAnswerFallback(unittest.TestCase):  # finding XC-R3-1
    def test_generic_word_in_earlier_sentence(self):
        cases = {
            "Caution! Slippery road ahead.": 23,
            "Caution. Children crossing ahead.": 28,
            "The sign warns drivers to approach the intersection with caution. "
            "It shows a traffic light.": 26,
            "This sign is usually placed before an intersection. It indicates that you must yield.": 13,
            "This sign is placed near schools. It warns of bicycles crossing.": 29,
        }
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)

    def test_weak_word_still_used_when_nothing_else(self):
        cases = {
            "This sign tells you to proceed with caution.": 18,
            "It is placed before an intersection. Drive carefully.": 11,
            "Drive carefully. This sign is near a school.": 28,
        }
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)


class GtsrbBareSpeedNumberIsFallback(unittest.TestCase):  # finding XC-R3-2
    def test_descriptive_number_first_then_end_of(self):
        cases = {
            "The sign shows the number 80 with a diagonal line through it. "
            "It indicates the end of the 80 km/h speed limit.": 6,
            "The traffic sign is a white circle with the number 80 crossed out by black lines. "
            "This means the end of the 80 km/h speed limit.": 6,
            "The sign shows 80 crossed out. End of speed limit 80.": 6,
        }
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)

    def test_bare_number_still_licensed_by_other_sentence(self):
        self.assertEqual(G.match_lenient("This is a speed limit sign. It shows 80."), 5)
        self.assertEqual(G.match_lenient("It shows 30. This is a speed limit sign."), 1)
        self.assertEqual(G.match_lenient("The limit is 60."), 3)
        self.assertIsNone(G.match_lenient("The sign has 80 dots."))


class GtsrbDangerousCurveNotDoubleCurve(unittest.TestCase):  # finding XC-R3-3
    def test_dangerous_curve_paraphrases(self):
        cases = {
            "The sign warns drivers of a dangerous curve on the left.": 19,
            "The sign warns drivers of a dangerous curve on the right.": 20,
            "This is a dangerous curve sign. The curve bends to the left.": 19,
            "Warning: dangerous curve ahead, curving left.": 19,
            "Double curve ahead.": 21,
            "An S-curve ahead.": 21,
            "The road has an S curve.": 21,
        }
        for text, cls in cases.items():
            self.assertEqual(G.match_lenient(text), cls, text)


if __name__ == "__main__":
    unittest.main()

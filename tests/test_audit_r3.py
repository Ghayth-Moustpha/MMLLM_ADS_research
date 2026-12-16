"""CPU-only tests for the round-3 overnight-audit fixes.

    python -m unittest discover -s tests -v
"""

import unittest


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


if __name__ == "__main__":
    unittest.main()

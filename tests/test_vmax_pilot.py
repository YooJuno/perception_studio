from types import SimpleNamespace
import unittest

from tools.vmax_pilot import matched_updates


class MatchedTrainingTests(unittest.TestCase):
    @staticmethod
    def events(il, rl, last=1280):
        series = {"train/il_gradient_steps": [SimpleNamespace(step=1280, value=il)],
                  "train/rl_gradient_steps": [SimpleNamespace(step=last, value=rl)]}
        return SimpleNamespace(Scalars=series.__getitem__)

    def test_budget_and_update_mix(self):
        self.assertEqual(matched_updates(self.events(80, 0), "imitation", 1280, 1)["il_gradient_steps"], 80)
        self.assertEqual(matched_updates(self.events(40, 40), "hybrid", 1280, 2)["rl_gradient_steps"], 40)
        for counts in [(80, 0), (41, 39), (40, 41), (40, 40, 960), (39.9, 40)]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                matched_updates(self.events(*counts), "hybrid", 1280, 2)

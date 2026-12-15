import unittest

import numpy as np

from tools.parking_sequence import last_available
from tools.parking_temporal import CausalEntrances
from tools.parking_tracks import compare_entrances


def proposal(frame):
    return dict(score=0.9, polygon=[[90 + frame * 8, 80], [190 + frame * 8, 80]])


class ParkingCausalTests(unittest.TestCase):
    def setUp(self):
        self.tracker = CausalEntrances(40)
        self.move = [[1, 0, 8], [0, 1, 0]]

    def step(self, i, *, seen=True, reset=False):
        return self.tracker.step(i * 100_000_000, None if reset else self.move, [proposal(i)] if seen else [])

    def test_past_sensor_only(self):
        samples = np.array([[100, 5], [148, 7], [148, 8]])
        self.assertIsNone(last_available(samples, 99, 50))
        self.assertEqual(last_available(samples, 147, 50)[0], 5)
        self.assertEqual(last_available(samples, 148, 50)[0], 8)
        self.assertIsNone(last_available(samples, 199, 50))

    def test_no_backfill_and_short_coast(self):
        output = [self.step(i, seen=i < 3) for i in range(6)]
        self.assertEqual(output[:2], [[], []])
        self.assertFalse(output[2][0]["inferred"])
        for i in [3, 4]:
            self.assertTrue(output[i][0]["inferred"])
            self.assertEqual(output[i][0]["polygon"][:2], proposal(i)["polygon"])
        self.assertFalse(output[5])

    def test_discontinuities_and_bounded_memory(self):
        for i in range(12):
            result = self.step(i)
        self.assertEqual(result[0]["support"], 7)
        self.assertFalse(self.step(12, reset=True))
        self.assertFalse(self.step(13))
        self.assertTrue(self.step(14))
        self.assertFalse(self.step(17))
        with self.assertRaises(ValueError):
            self.step(17)

    def test_count_each_label_separately_exclude_unscored_frames(self):
        current = [dict(pairs=[(0, 2), (1, 0)]), dict(pairs=None), dict(pairs=[])]
        single = [dict(pairs=[(0, 1), (1, 2)]), dict(pairs=None), dict(pairs=[(0, 1)])]
        self.assertEqual(compare_entrances(current, single), dict(gained=1, lost=2, shared=1))

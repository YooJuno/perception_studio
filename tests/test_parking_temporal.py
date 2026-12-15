import unittest
from pathlib import Path

from tools.parking_temporal import consensus
from tools.parking_sequence import recording_root


def proposed(i, score=0.85):
    return dict(score=score, polygon=[[90 + 12 * i, 120], [190 + 12 * i, 120]])


def inputs(n):
    return (
        [i * 100_000_000 for i in range(n)],
        [None] + [[[1, 0, 12], [0, 1, 0]]] * (n - 1),
        [[proposed(i)] for i in range(n)],
    )


class TemporalTests(unittest.TestCase):
    def test_short_hole_and_projection_limit(self):
        stamps, motion, props = inputs(9)
        props[2] = []
        props[6:] = [[], [], []]
        out = consensus(stamps, motion, props, 40)
        self.assertEqual(out[2][0]["polygon"][:2], proposed(2)["polygon"])
        self.assertEqual(out[2][0]["support"], 5)
        self.assertTrue(out[2][0]["inferred"])
        self.assertFalse(out[3][0]["inferred"])
        self.assertTrue(out[7][0]["inferred"])
        self.assertFalse(out[8])

    def test_no_votes_across_resets_or_long_gaps(self):
        stamps, motion, props = inputs(6)
        self.assertTrue(all(consensus(stamps, motion, props, 40)))
        motion[3] = None
        self.assertFalse(any(consensus(stamps, motion, props, 40)))
        motion[3] = motion[2]
        stamps[3:] = [t + 101_000_000 for t in stamps[3:]]
        self.assertFalse(any(consensus(stamps, motion, props, 40)))
        stamps[3] = stamps[2]
        with self.assertRaises(ValueError):
            consensus(stamps, motion, props, 40)

    def test_same_frame_duplicates_and_weak_evidence(self):
        stamps, motion, props = inputs(5)
        self.assertFalse(any(consensus(stamps, motion, [props[0] * 8, [], [], [], []], 40)))
        self.assertFalse(any(consensus(stamps, motion, [[proposed(i, 0.75)] for i in range(5)], 40)))
        props[1][0]["polygon"].reverse()
        self.assertFalse(any(consensus(stamps, motion, props, 40)))

    def test_separate_recordings(self):
        base = Path("home")
        self.assertEqual(recording_root(base, "data3"), base / "parking-sequences")
        self.assertEqual(recording_root(base, "data1"), base / "parking-sequences" / "data1")
        with self.assertRaises(ValueError):
            recording_root(base, "../data1")

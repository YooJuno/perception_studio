from types import SimpleNamespace
import unittest

import numpy as np

from tools.fusion_temporal import TemporalReview
from test_fusion_sweeps import person


def evaluate(scores=(.9, .8, .3, .75), *, speed=1., positions=None, duplicate=None,
             coasting=False, filtered=False, other_class=False, ticks=(0., .5, 1., 1.5)):
    review = TemporalReview()
    frames, groups = [], []
    for i, score in enumerate(scores):
        stamp = round(ticks[i] * 1.e9)
        x = 11. + ticks[i]
        raw = dict(person(x, score), id="proposal")
        live = SimpleNamespace(box=raw, last_lidar=stamp, identity="track-2", pedestrian=not other_class,
                               confirmed=True, state=np.array([x, 0., .7, speed, 0.]))
        current = [live]
        if i == 2 and duplicate is not None:
            current.append(SimpleNamespace(box=person(x+duplicate, .81), last_lidar=stamp, identity="track-1",
                                           pedestrian=True))
        if i == 2 and coasting:
            live.last_lidar -= 500_000_000
        review.observe(stamp, current)
        frames.append(dict(world_from_ego=np.eye(4), timestamp_ns=stamp))
        track = dict(person(positions if i == 2 and positions else x), id="track-2", coasting=i == 2 and coasting)
        if filtered:
            track.update(surface_review={})
        groups.append([track])
    return review.finish(frames, groups), groups


class TemporalTests(unittest.TestCase):
    def test_only_real_measurement_is_added_and_score_is_retained(self):
        extras, tracks = evaluate(positions=12.4)
        self.assertEqual([len(group) for group in extras], [0, 0, 1, 0])
        proposal, = extras[2]
        self.assertEqual(proposal["id"], "proposal")
        self.assertEqual(proposal["temporal_track"], "track-2")
        self.assertEqual(proposal["confidence"], .3)
        self.assertEqual(proposal["center"][0], 12.)
        track, = tracks[2]
        self.assertEqual(track["center"][0], 12.4)
        self.assertEqual(track["confidence"], .9)
        self.assertEqual(track["temporal_support"], proposal["temporal_support"])
        self.assertEqual(track["temporal_support"]["observations"], 3)

    def test_skips_duplicate_filtered_unobserved_stationary_and_displaced(self):
        for option in (dict(duplicate=.75), dict(filtered=True), dict(coasting=True), dict(speed=.3),
                       dict(speed=6.), dict(other_class=True), dict(positions=12.6)):
            with self.subTest(option=option):
                extras, tracks = evaluate(**option)
                self.assertFalse(any(extras))
                self.assertNotIn("temporal_support", tracks[2][0])

    def test_needs_sufficient_recent_measured_support(self):
        for option in (dict(scores=(.92, .9, .3)), dict(scores=(.45, .45, .3, .45)),
                       dict(ticks=(0., .5, 1.9, 3.2)), dict(ticks=(0., .5, 2.7, 3.2))):
            with self.subTest(option=option):
                extras, _ = evaluate(**option)
                self.assertFalse(any(extras))

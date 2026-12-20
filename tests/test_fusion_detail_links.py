from copy import deepcopy
import unittest

from tools.fusion_detail_links import reconnect


def pedestrian(key, i, y=0., x=0.):
    return dict(id=key, center=[x + i * .5, y, 1.], confidence=.6, class_name="pedestrian",
                velocity=[1., 0.], coasting=False)


def sample():
    frames = [dict(timestamp_ns=i * 500_000_000) for i in range(10)]
    groups = [[pedestrian("track-5", i)] if i < 4 else [] for i in range(10)]
    extra = [[pedestrian("detail-0", i)] if i >= 7 else [] for i in range(10)]
    return frames, groups, extra


class DetailLinksTests(unittest.TestCase):
    def test_attach_actual_hits_after_a_gap_without_changing_earlier_ids(self):
        frames, groups, extra = sample()
        groups[4].append(dict(pedestrian("track-5", 4), coasting=True))
        original = deepcopy(groups)
        self.assertEqual(reconnect(frames, groups, extra), 3)
        self.assertEqual(groups[:7], original[:7])
        for i in range(7, 10):
            b, = groups[i]
            self.assertEqual(b["id"], "track-5")
            self.assertFalse(b["coasting"])
            self.assertEqual(b["detail_link"], dict(observations=3, gap_s=2.))
            self.assertEqual(extra[i][0]["detail_track"], "track-5")
            self.assertEqual(extra[i][0]["id"], "detail-0")
            self.assertAlmostEqual(extra[i][0]["velocity"][0], 1.)
        self.assertEqual(reconnect(frames, groups, extra), 0)

    def test_rejects_crossings_and_overlaps_at_either_end(self):
        for mode in ("ambiguous", "parallel", "present", "nearby", "crossing", "reversed", "coasting"):
            with self.subTest(mode=mode):
                frames, groups, extra = sample()
                if mode == "ambiguous":
                    for i in range(4):
                        groups[i].append(pedestrian("track-6", i, y=.15))
                if mode == "parallel":
                    for i in range(7, 10):
                        extra[i][0]["center"][1] += .5
                if mode == "present":
                    groups[9].append(pedestrian("track-5", 9, y=10.))
                if mode == "nearby":
                    groups[8].append(pedestrian("track-8", 8, y=.55))
                if mode == "crossing":
                    extra[8].append(pedestrian("detail-1", 8, y=.1))
                if mode == "reversed":
                    for i in range(7, 10):
                        extra[i][0]["center"][0] -= i - 7
                if mode == "coasting":
                    groups[2][0]["coasting"] = groups[3][0]["coasting"] = True
                original = deepcopy((groups, extra))
                self.assertEqual(reconnect(frames, groups, extra), 0)
                self.assertEqual((groups, extra), original)

    def test_requires_three_consecutive_unassigned_observations_and_real_time(self):
        for mode in ("missing", "taken", "late", "long_gap", "turn"):
            with self.subTest(mode=mode):
                frames, groups, extra = sample()
                if mode == "missing":
                    extra[8].clear()
                if mode == "taken":
                    extra[8][0]["detail_track"] = "track-9"
                if mode == "late":
                    frames[9]["timestamp_ns"] += 400_000_000
                if mode == "long_gap":
                    for row in frames[7:]:
                        row["timestamp_ns"] += 500_000_000
                if mode == "turn":
                    extra[9][0]["center"][:2] = [4., .8]
                self.assertEqual(reconnect(frames, groups, extra), 0)

    def test_unmatched_single_frame_does_not_create_a_trajectory(self):
        frames, groups, extra = sample()
        groups = [[] for _ in frames]
        self.assertEqual(reconnect(frames, groups, extra), 0)
        self.assertFalse(any(groups))


if __name__ == "__main__":
    unittest.main()

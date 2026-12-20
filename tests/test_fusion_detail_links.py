from copy import deepcopy
import unittest

from tools.fusion_detail_links import extend, reconnect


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


def endpoints_case():
    frames = [dict(timestamp_ns=i * 500_000_000) for i in range(8)]
    groups = [[] for _ in frames]
    extra = [[] for _ in frames]
    for i in range(8):
        track = dict(pedestrian("track-5", i), size=[.55, .6, 1.7])
        if 2 <= i <= 5:
            groups[i].append(track)
        else:
            extra[i].append(dict(track, id="detail-0", detail_score=.31, detail_returns=4))
    return frames, groups, extra


class EndpointTests(unittest.TestCase):
    def test_one_measured_frame_per_side_without_recursion(self):
        frames, groups, extra = endpoints_case()
        original = deepcopy(groups)
        self.assertEqual(extend(frames, groups, extra), 2)
        self.assertEqual(groups[2:6], original[2:6])
        self.assertEqual(extend(frames, groups, extra), 0)
        self.assertFalse(groups[0] or groups[7])
        for i, offset in [(1, -.5), (6, .5)]:
            track, = groups[i]
            self.assertEqual(track["id"], "track-5")
            self.assertFalse(track["coasting"])
            self.assertEqual(extra[i][0]["detail_track"], track["id"])
            self.assertEqual(extra[i][0]["id"], "detail-0")
            self.assertEqual(track["detail_extension"]["source"], "crop")
            self.assertAlmostEqual(track["detail_extension"]["offset_s"], offset)
            self.assertAlmostEqual(track["detail_extension"]["residual_m"], 0.)
            self.assertEqual(track["detail_extension"]["observations"], 4)

    def test_prediction_is_never_an_independent_observation(self):
        for mode in ("consistent", "drift", "gap", "few"):
            with self.subTest(mode=mode):
                frames, groups, extra = endpoints_case()
                for row in extra[:2]:
                    row.clear()
                groups[5][0]["coasting"] = True
                if mode == "drift":
                    groups[5][0]["center"][1] += .7
                if mode == "few":
                    groups[4][0]["coasting"] = True
                if mode == "gap":
                    groups[5].clear()
                self.assertEqual(extend(frames, groups, extra), int(mode == "consistent"))
                if mode == "consistent":
                    self.assertEqual(groups[6][0]["detail_extension"]["observations"], 3)
                    self.assertEqual(groups[6][0]["detail_extension"]["offset_s"], 1.)
                    self.assertTrue(groups[5][0]["coasting"])

    def test_near_ties_existing_id_and_invalid_geometry_abstain(self):
        for case in ("tie", "rival", "size", "height", "time", "late", "assigned", "existing"):
            with self.subTest(case=case):
                frames, groups, extra = endpoints_case()
                extra[1].clear()
                box = extra[6][0]
                if case == "tie":
                    extra[6].append(dict(box, id="detail-1", center=[3., .15, 1.]))
                if case == "rival":
                    for group in groups[2:6]:
                        other = deepcopy(group[0])
                        other["center"][1] += .15
                        group.append(dict(other, id="track-9"))
                if case == "size":
                    box["size"][0] *= 2
                if case == "height":
                    box["center"][2] += 1.
                if case == "time":
                    frames[6]["timestamp_ns"] = frames[5]["timestamp_ns"]
                if case == "late":
                    frames[6]["timestamp_ns"] += 300_000_000
                if case == "assigned":
                    box["detail_track"] = "track-9"
                if case == "existing":
                    groups[6].append(dict(pedestrian("track-5", 6), surface_review={}))
                before = deepcopy((groups, extra))
                self.assertEqual(extend(frames, groups, extra), 0)
                self.assertEqual((groups, extra), before)


if __name__ == "__main__":
    unittest.main()

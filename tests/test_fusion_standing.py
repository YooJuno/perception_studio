"""Regression scenes for offline ID swaps around stationary people."""
from copy import deepcopy
import unittest

from tools import fusion_standing


def waiting(count=10, switch=5):
    times = [{"timestamp_ns": 500_000_000 * i} for i in range(count)]
    rows = []
    for i in range(count):
        group = []
        for j, x in enumerate((0., 1., 2.)):
            key = 1 - j if i >= switch and j < 2 else j
            group.append(dict(id=f"track-{key}", center=[x, 0., 1.], coasting=False,
                              velocity=[2., 0.], class_name="pedestrian", confidence=.8))
        rows.append(group)
    return times, rows


class Standing(unittest.TestCase):
    def test_reciprocal_swap_preserves_boxes_and_ids(self):
        times, rows = waiting()
        original = deepcopy(rows)
        stats = fusion_standing.refine(times, rows)
        self.assertEqual((stats["locations"], stats["pairs"], stats["relinked_boxes"]), (3, 1, 10))
        for group, old in zip(rows, original, strict=True):
            self.assertEqual([b["id"] for b in group], ["track-0", "track-1", "track-2"])
            for b, prior in zip(group, old, strict=True):
                for field in ("center", "coasting", "confidence"):
                    self.assertEqual(b[field], prior[field])
            self.assertEqual(group[2], old[2])
        self.assertEqual(rows[5][0]["standing_link"],
                         dict(previous="track-1", step_m=1., linked_m=0., repeated=True))
        self.assertEqual(rows[5][0]["velocity"], [0., 0.])
        self.assertEqual(rows[5][0]["standing_speed"], 5)
        self.assertNotIn("standing_link", rows[6][0])

    def test_predictions_cannot_authorize_a_swap_or_vote_for_speed(self):
        times, rows = waiting()
        rows[5][0]["coasting"] = True
        baseline = deepcopy(rows)
        self.assertEqual(fusion_standing.refine(times, rows)["pairs"], 0)
        self.assertEqual(rows, baseline)
        times, rows = waiting()
        rows[6][0].update(coasting=True, center=[10., 0., 1.])
        fusion_standing.refine(times, rows)
        self.assertEqual(rows[5][0]["standing_speed"], 4)
        self.assertEqual(rows[5][0]["velocity"], [0., 0.])

    def test_short_isolated_or_moving_group_does_not_vote(self):
        for case in ("short", "single", "moving", "vehicle", "excluded", "coast", "break"):
            with self.subTest(case=case):
                times, rows = waiting(4, 2) if case == "short" else waiting()
                for i, row in enumerate(rows):
                    if case == "single":
                        row.pop()
                    elif case == "moving":
                        for b in row:
                            b["center"][1] = .4 * i
                    elif case == "vehicle":
                        row[2]["class_name"] = "car"
                    elif case == "excluded":
                        row[2]["surface_review"] = {}
                    elif case == "coast":
                        row[2]["coasting"] = i % 2 == 0 or i == 1
                    elif case == "break" and i >= 5:
                        times[i]["timestamp_ns"] += 2_000_000_000
                baseline = deepcopy(rows)
                self.assertEqual(fusion_standing.refine(times, rows)["pairs"], 0)
                self.assertEqual(rows, baseline)

    def test_leave_queue_and_brief_position_error(self):
        times, rows = waiting(switch=99)
        for i, group in enumerate(rows[6:]):
            group[0]["center"][1] += .8 * (i + 1)
        baseline = deepcopy(rows)
        self.assertEqual(fusion_standing.refine(times, rows)["pairs"], 0)
        self.assertEqual(rows, baseline)
        times, rows = waiting(switch=99)
        rows[4][0]["center"][0] = .8
        rows[4][1]["center"][0] = .4
        self.assertEqual(fusion_standing.refine(times, rows)["pairs"], 0)

    def test_order_independent_and_two_swaps_restore_identity(self):
        times, rows = waiting()
        for group in rows[8:]:
            group[0]["id"], group[1]["id"] = group[1]["id"], group[0]["id"]
        for group in rows[::2]:
            group.reverse()
        stats = fusion_standing.refine(times, rows)
        self.assertEqual(stats["pairs"], 2)
        for group in rows:
            for b in group:
                self.assertEqual(b["id"], "track-" + str(int(b["center"][0])))

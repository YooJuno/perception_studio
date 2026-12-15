import unittest

from tools.surround_metrics import occlusion_review


class VisibilityTests(unittest.TestCase):
    def test_only_low_visibility_with_both_endpoints_is_reviewable(self):
        events = {
            "matched": [(1, "4", (1, 2)), (2, "2", None), (3, "1", None), (4, "3", (1, 1))],
            "switch": [(0, "3", (11, 2)), (1, "1", (11, 2)), (2, "4", (14, 2))],
            "lost": [(0, "3", (12, 0)), (1, "1", None), (2, "4", None)],
            "never": [(0, "3", None), (1, "1", None), (2, "4", None)],
        }
        m = occlusion_review(events)
        self.assertEqual((m["total"], m["observed_before"], m["observed_both"], m["retained"]), (4, 3, 2, 1))
        self.assertEqual([e["switched"] for e in m["events"]], [True, False])
        self.assertEqual(m["events"][1]["old_camera"], 2)

    def test_breaks_at_unknown_or_missing_labels(self):
        events = {
            "gap": [(1, "4", (1, 2)), (3, "1", None), (4, "3", (1, 1))],
            "unknown": [(1, "4", (1, 2)), (2, "", None), (3, "1", None), (4, "3", (1, 1))],
            "partial": [(0, "3", (11, 2)), (1, "2", (11, 2)), (2, "4", (14, 2))],
        }
        self.assertEqual(occlusion_review(events)["total"], 0)

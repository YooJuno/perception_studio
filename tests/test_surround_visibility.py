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


class CrossingTests(unittest.TestCase):
    def test_endpoints_not_detected_and_coasting_are_not_id_switches(self):
        from tools.surround_metrics import crossings

        a, b = dict(camera=0, uv=[0.2, 0.7]), dict(camera=2, uv=[0.9, 0.1])
        sequences = {
            i: [(1, 0, a, x), (2, 500000000, b, y)]
            for i, (x, y) in enumerate([(2, 3), (2, 2), (None, 1), (1, None), (None, None)])
        }
        result = crossings(sequences)
        self.assertEqual([result[k] for k in ("total", "retained", "switched", "missing")], [5, 1, 1, 3])
        self.assertTrue(result["events"][0]["switched"])
        self.assertEqual(result["events"][0]["old_uv"], a["uv"])

    def test_reject_invalid_transitions(self):
        from tools.surround_metrics import crossings

        a, b = dict(camera=0, uv=[0.2, 0.7]), dict(camera=2, uv=[0.9, 0.1])
        for index, stamp, target in [(3, 1, b), (2, 0, b), (2, 750000001, b), (2, 1, None), (2, 1, a)]:
            self.assertEqual(crossings({"test": [(1, 0, a, 1), (index, stamp, target, 1)]})["total"], 0)

    def test_project_reference_without_camera_detections(self):
        import numpy as np
        from tools.surround_tracking import reference_view

        k = np.array([[100, 0, 50, 0], [0, 100, 50, 0], [0, 0, 1, 0]])
        shifted = k.copy()
        shifted[0, 3] = -20
        cameras = [(shifted, (100, 100)), (k, (100, 100))]
        self.assertEqual(reference_view([0, 0, 2], cameras), dict(camera=1, uv=[0.5, 0.5]))
        self.assertIsNone(reference_view([1, 0, -1], cameras))
        self.assertIsNone(reference_view([0, 1, 2], cameras))

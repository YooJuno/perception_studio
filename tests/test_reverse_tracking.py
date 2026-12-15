import unittest
import numpy as np
from tools.reverse_tracking import signals, evaluate, visible_labels
from tools.reverse_data import Parts


class ReverseTests(unittest.TestCase):
    def test_direction_requires_two_fresh_signals(self):
        monitor = [dict(utime=0, gear_position=1)]

        def sample(t, v):
            return signals(t, monitor, [dict(utime=t, vel=[v, 0, 0])])["direction"]

        self.assertEqual(sample(20, -0.5), "reverse")
        self.assertEqual(sample(20, 0), "slow")
        self.assertEqual(sample(20, 0.5), "unknown")
        self.assertEqual(sample(260001, -0.5), "unknown")
        self.assertEqual(signals(0, monitor, [dict(utime=30001, vel=[-0.5, 0, 0])])["direction"], "unknown")
        monitor[0]["gear_position"] = 7
        self.assertEqual(sample(0, -0.8), "unknown")
        self.assertEqual(sample(0, 0.8), "forward")

    def test_one_to_one_and_no_credit_across_missed_frames(self):
        def prediction(i, kind="car"):
            return dict(id=i, xy=[1.0, 0], kind=kind, views=[dict(box=[0, 0, 10, 10])])

        labels = [dict(kind="car", xy=np.array([1, 0]), token="A", pixel=[10.0, 30.0])]
        r, h = evaluate([prediction(1), prediction(2), prediction(3, "person")], labels, {})
        self.assertEqual((r["matched"], r["kept"], r["switches"]), (1, 0, 0))
        r, h = evaluate([prediction(h["A"])], labels, h)
        self.assertEqual(r["kept"], 1)
        r, h = evaluate([prediction(4)], labels, h)
        self.assertEqual(r["switches"], 1)
        r, h = evaluate([dict(prediction(4), views=[])], labels, h)
        self.assertEqual(len(r["missed"]), 1)
        r, h = evaluate([prediction(5)], labels, h)
        self.assertEqual((r["kept"], r["switches"]), (0, 0))

    def test_labels_outside_front_view_are_excluded(self):
        rows = [
            dict(category="vehicle.car", translation=t, instance_token=str(i))
            for i, t in enumerate([[1, 1, 1], [1, 1, -1], [31, 2, 1], [-1, 0, 1], [0, 10, 0.001]])
        ]
        labels = visible_labels(dict(annotations=rows), np.eye(4), np.eye(4), np.eye(3))
        self.assertEqual([r["token"] for r in labels], ["0"])

    def test_unavailable_camera_ranges_are_rejected(self):
        parts = Parts({})
        parts.blocks = [(50, b"abc")]
        parts.seek(51)
        self.assertEqual(parts.read(2), b"bc")
        with self.assertRaises(ValueError):
            parts.read(3)

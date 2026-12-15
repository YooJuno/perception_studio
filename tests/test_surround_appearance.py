import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np

from tools.surround_appearance import association_cost, describe
from tools.surround_filter import Tracker


def sample(x, color):
    return dict(
        kind="car",
        xy=np.array([float(x), 0.0]),
        views=[dict(camera=0, box=[0, 0, 30, 30])],
        sigma=0.5,
        appearance=(np.eye(2)[color],),
    )


class AppearanceTests(unittest.TestCase):
    def test_ambiguous_association_preserves_color_and_does_not_bypass_motion_gate(self):
        tracker = Tracker(False)
        tracker.step(0.0, [sample(0, 0), sample(1, 1)])
        active = tracker.step(0.5, [sample(0.35, 1), sample(0.65, 0)])
        self.assertGreater(active[0]["xy"][0], active[1]["xy"][0])
        self.assertNotIn("appearance", active[0])
        far = tracker.step(1.0, [sample(28, 0)])
        self.assertEqual(far[-1]["id"], 3)
        self.assertTrue(far[0]["coasting"])
        self.assertEqual(association_cost((), (np.ones(1),)), 0.0)

    def test_image_cues_do_not_modify_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "camera.png"
            cv2.imwrite(str(path), np.full((60, 60, 3), 80, np.uint8))
            cam = dict(image=path, image_size=[60, 60])
            obj = sample(2, 0)
            del obj["appearance"]
            result = describe([obj], [cam])
            self.assertNotIn("appearance", obj)
            self.assertAlmostEqual(float(np.linalg.norm(result[0]["appearance"][0])), 1.0)
            with self.assertRaises(ValueError):
                describe([obj], [dict(cam, image_size=[100, 100])])

    def test_compare_uses_projected_target_even_if_failure_order_changes(self):
        from tools.surround_metrics import compare_crossings

        def event(u, current):
            return dict(
                index=3,
                camera=1,
                old_uv=[0.5, 0.5],
                uv=[u, 0.5],
                old_id=1,
                id=current,
                switched=current is not None and current != 1,
            )

        kf = [event(0.3, 2), event(0.6, None), event(0.4, 1)]
        alt = [event(0.4, None), event(0.3, 1), event(0.6, None)]
        scores = {
            name: dict(crossings=dict(events=events))
            for name, events in (("depth_kf", kf), ("depth_visual", alt))
        }
        compare_crossings(scores)
        self.assertEqual([e.get("kf_outcome") for e in alt], ["kept", "switched", None])
        self.assertEqual(scores["depth_visual"]["crossings"]["different"], 2)
        alt.pop()
        with self.assertRaises(ValueError):
            compare_crossings(scores)

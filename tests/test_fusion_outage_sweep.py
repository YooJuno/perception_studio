import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import fusion_outage_sweep as sweep


class FusionOutageSweepTests(unittest.TestCase):
    def test_configured_policies_keep_their_source_and_exact_values(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "policy.json"
            content = b'{"camera_scale": 1.2, "pedestrian_motion": true}'
            config.write_bytes(content)
            name, policy, source = sweep.policy_input("candidate", None, config)
        self.assertEqual(name, "custom-candidate")
        self.assertEqual(policy.camera_scale, 1.2)
        self.assertTrue(policy.pedestrian_motion)
        self.assertEqual(source, dict(file=str(config), sha256=sha256(content).hexdigest()))
        self.assertEqual(sweep.policy_input("baseline", None, None)[0], "mini")

    def test_recovery_totals_compare_same_reference_objects(self):
        def row(target, result, category="car"):
            return dict(target=target, category=category, normal={"outcome": "same_id"}, lidar_dropout={"outcome": result})

        result = sweep.common_recovery({
            "mini": {"objects": [row("shared", "new_id"), row("pedestrian", "same_id", "person"),
                                 row("baseline-only", "same_id")]},
            "mini-vehicle": {"objects": [row("shared", "same_id"), row("pedestrian", "missing", "person"),
                                         row("candidate-only", "missing")]},
        })
        self.assertEqual(result["shared_objects"], 2)
        self.assertEqual(result["excluded"], {"mini": 1, "mini-vehicle": 1})
        self.assertEqual(result["counts"]["mini"]["lidar_dropout"], dict(same_id=1, new_id=1, missing=0))
        self.assertEqual(result["counts"]["mini-vehicle"]["lidar_dropout"], dict(same_id=1, new_id=0, missing=1))
        self.assertEqual(result["transitions"]["lidar_dropout"]["car"]["new_id"]["same_id"], 1)
        self.assertEqual(result["transitions"]["lidar_dropout"]["person"]["same_id"]["missing"], 1)

    def test_coast_metrics_reject_measured_tracks_during_outage(self):
        frames = [dict(world_from_ego=np.eye(4))] * 3
        truth = [[dict(id="label", kind="car", xy=[3., 0.])]] * 3
        predicted = dict(id="track", class_name="car", center=[3., 0., 0.], coasting=True)
        unmatched = dict(predicted, id="stray", center=[8., 0., 0.])
        rows = [{}, dict(lidar_status="missing", detected=[], tracks=[predicted, unmatched]), {}]
        self.assertEqual(sweep.coast_counts(frames, truth, rows, 2, 1), dict(matched=1, unmatched=1))
        rows[1]["tracks"] = [dict(predicted, coasting=False)]
        with self.assertRaisesRegex(ValueError, "LiDAR observation"):
            sweep.coast_counts(frames, truth, rows, 2, 1)

    def test_outage_window_requires_one_based_preceding_sample(self):
        self.assertEqual(sweep.window_arg("2:8"), (2, 8))
        for invalid in ("1:1", "2:0", "2", "2:3:4", "bad:4"):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                sweep.window_arg(invalid)


if __name__ == "__main__":
    unittest.main()

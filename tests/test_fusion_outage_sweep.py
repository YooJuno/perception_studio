import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import fusion_outage_sweep as sweep
from tools.fusion_occlusion import annotation_visibility, recovery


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

    def test_natural_occlusion_requires_a_shared_measured_anchor_and_counts_a_coast_as_missing(self):
        frames = [dict(frame=f"frame-{i}", sample_token=f"sample-{i}", timestamp_ns=i, scene="scene",
                       world_from_ego=np.eye(4)) for i in range(3)]
        targets = [dict(id="label", kind="car", xy=[10., 0.]), dict(id="other-label", kind="car", xy=[14., 0.])]
        labels = ["v80-100", "v0-40", "v60-80"]
        observations = [dict(frame=frame["frame"], timestamp_ns=frame["timestamp_ns"],
                             dataset_annotation={"visibility": level, "sample_token": frame["sample_token"]})
                        for frame, level in zip(frames, labels, strict=True)]
        tracklets = [dict(scene="scene", source="ground_truth", track_id=target["id"], observations=observations)
                     for target in targets]
        visibility = annotation_visibility("\n".join(map(json.dumps, tracklets)).encode(), frames)
        first = dict(class_name="car", id="first", center=[10., 0., 0.], coasting=False)
        other = dict(first, id="other", center=[14., 0., 0.])
        baseline = [dict(tracks=[first, other]), dict(tracks=[]), dict(tracks=[first, other])]
        candidate = [dict(tracks=[first]), dict(tracks=[]), dict(tracks=[dict(first, coasting=True), other])]
        result = recovery(frames, [targets] * 3, dict(base=baseline, candidate=candidate), visibility)
        self.assertEqual(result["windows"]["car"], 2)
        self.assertEqual(result["skipped"]["car"], 1)
        self.assertEqual(result["counts"]["base"]["car"]["same_id"], 1)
        self.assertEqual(result["counts"]["candidate"]["car"]["missing"], 1)
        case, = result["cases"]
        self.assertEqual((case["first_frame"], case["restored_frame"], case["target"]), (1, 3, "label"))
        observations[0]["dataset_annotation"]["sample_token"] = "wrong"
        with self.assertRaisesRegex(ValueError, "recorded keyframe"):
            annotation_visibility(json.dumps(tracklets[0]).encode(), frames)

    def test_outage_window_requires_one_based_preceding_sample(self):
        self.assertEqual(sweep.window_arg("2:8"), (2, 8))
        for invalid in ("1:1", "2:0", "2", "2:3:4", "bad:4"):
            with self.subTest(invalid=invalid), self.assertRaises(argparse.ArgumentTypeError):
                sweep.window_arg(invalid)

    def test_natural_occlusion_locates_measured_matches_to_other_objects(self):
        frames = [dict(frame=f"capture-{i}", world_from_ego=np.eye(4)) for i in range(4)]
        car = dict(id="subject", kind="car", xy=[10., 0.])
        adjacent = dict(id="adjacent", kind="car", xy=[14., 0.])
        truth = [[car, adjacent] for _ in frames]
        visibility = {(frame["frame"], "subject"): level for frame, level in zip(frames, "3114", strict=True)}
        first = dict(class_name="car", id="first", center=[10., 0., 0.], coasting=False)
        other = dict(first, id="second", center=[14., 0., 0.])
        departed = dict(first, center=other["center"])
        returned = dict(other, center=first["center"])
        runs = {
            "swapped": [dict(tracks=tracks) for tracks in ([first, other], [other], [departed], [returned])],
            "reused": [dict(tracks=tracks) for tracks in ([first], [departed], [], [first])],
            "coasted": [dict(tracks=tracks) for tracks in ([first], [dict(departed, coasting=True)], [], [first])],
        }
        result = recovery(frames, truth, runs, visibility)
        case, = result["cases"]
        self.assertEqual(case["outcomes"]["swapped"]["outcome"], "new_id")
        self.assertEqual(case["outcomes"]["swapped"]["departed_id_reused"],
                         dict(track_id="first", target="adjacent", frame=3, capture="capture-2"))
        self.assertEqual(case["outcomes"]["swapped"]["returning_id_from_other"],
                         dict(track_id="second", target="adjacent", frame=2, capture="capture-1"))
        self.assertEqual(case["outcomes"]["reused"]["outcome"], "same_id")
        self.assertEqual(result["transfers"]["reused"]["car"], dict(departed_id_reused=1, returning_id_from_other=0))
        self.assertEqual(result["transfers"]["coasted"]["car"], dict(departed_id_reused=0, returning_id_from_other=0))


if __name__ == "__main__":
    unittest.main()

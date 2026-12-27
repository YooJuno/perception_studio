from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import driving_perception as drive, fusion_sweeps as sweeps
from tools.driving_inference_cache import InferenceCache
from tools.fusion_tracker import FusionTracker, mini_policy
from test_fusion_replay import car


def person(x=12., score=.9):
    return dict(car(x, score), class_name="pedestrian", size=[.65, .6, 1.7])


class SweepTests(unittest.TestCase):
    def test_causal_history_resolves_only_current_and_linked_earlier_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tables = root / "v1.0-mini"
            tables.mkdir()
            manifest = root / "frames.jsonl"
            manifest.write_text("\n".join(json.dumps(dict(scene="scene", sample_token=token, timestamp_ns=stamp))
                                           for token, stamp in (("start", 1_000_000), ("now", 101_000_000),
                                                                ("later", 201_000_000))), encoding="utf-8")
            captures = [("start", "start", 1000, True, "", "prior"),
                        ("prior", "now", 51000, False, "start", "now"),
                        ("now", "now", 101000, True, "prior", "future"),
                        ("future", "later", 151000, False, "now", "later"),
                        ("later", "later", 201000, True, "future", "")]
            rows = [dict(token=name, sample_token=sample, timestamp=stamp, is_key_frame=key, prev=prev, next=next_,
                         ego_pose_token=name, calibrated_sensor_token="lidar", filename=f"{name}.bin")
                    for name, sample, stamp, key, prev, next_ in captures]
            poses = [dict(token=name, timestamp=stamp, rotation=[1, 0, 0, 0], translation=[index, 0, 0])
                     for index, (name, _, stamp, *_) in enumerate(captures)]
            (tables / "sample_data.json").write_text(json.dumps(rows), encoding="utf-8")
            (tables / "ego_pose.json").write_text(json.dumps(poses), encoding="utf-8")
            (tables / "sensor.json").write_text(json.dumps([dict(token="top", channel="LIDAR_TOP")]), encoding="utf-8")
            mount = dict(token="lidar", sensor_token="top", rotation=[1, 0, 0, 0], translation=[0, 0, 2])
            (tables / "calibrated_sensor.json").write_text(json.dumps([mount]), encoding="utf-8")
            for name in ("start", "prior", "now"):
                (root / f"{name}.bin").touch()
            with patch.object(sweeps, "read_import_source", return_value=(root, "v1.0-mini")):
                history = sweeps.RecordedPastSweeps(manifest, "scene", count=4, max_age_ns=220_000_000)
            pose = np.eye(4)
            pose[:3, 3] = [2., 0., 2.]
            frame = dict(frame="now", sample_token="now", scene="scene", timestamp_ns=101_000_000,
                         cloud=root / "now.bin", world_from_lidar=pose)
            prior, = history.for_frame(frame)
            self.assertEqual(prior.path, root / "prior.bin")
            self.assertEqual(prior.age_ns, 50_000_000)
            np.testing.assert_allclose(prior.align(np.array([[3., 1., 0.]])), [[2., 1., 0.]])

            history.rows["now"]["prev"] = "future"
            with self.assertRaisesRegex(ValueError, "Invalid preceding LiDAR sweep link"):
                history.for_frame(frame)

    def test_supplement_preserves_decisions_and_cannot_spawn_pedestrians(self):
        original = [dict(car(5.), id="current"), dict(car(12., .2), id="weak")]
        saved = deepcopy(original)
        second = [car(5.3), car(12.1), car(12.2), car(22., .4), car(30.1), person(16.), person(16.05)]
        result = sweeps.supplement(original, second, [], None, [0., 0.])
        self.assertEqual(saved, original)
        self.assertEqual([b["id"] for b in result], ["current", "sweep-0", "sweep-1"])
        self.assertEqual(result[0], saved[0])
        self.assertEqual([b["confidence"] for b in result[1:]], [.55, .33])
        tracker = FusionTracker(mini_policy())
        tracks, strong = tracker.scan(0, result, np.eye(4))
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(strong), 2)
        self.assertFalse(any(t.pedestrian for t in tracker.live))
        tracks, _ = tracker.scan(500_000_000, result, np.eye(4))
        self.assertEqual(len(tracks), 2)

    def test_previous_scan_can_continue_an_existing_walk(self):
        tracker = FusionTracker(mini_policy())
        for t in (0, 500_000_000):
            tracks, _ = tracker.scan(t, [person()], np.eye(4))
        prior = tracks[0]["id"]
        weaker = sweeps.supplement([], [person()], [], None, [0., 0.])
        tracks, strong = tracker.scan(1_000_000_000, weaker, np.eye(4))
        self.assertEqual(strong, [])
        self.assertEqual(tracks[0]["id"], prior)
        self.assertTrue(tracks[0]["previous_sweep"])
        self.assertFalse(tracks[0]["coasting"])

    def test_cache_binds_both_scans_and_relative_pose(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            cache = InferenceCache(folder / "inference")
            a, b = folder / "a.bin", folder / "b.bin"
            a.write_bytes(b"older")
            b.write_bytes(b"current")
            frame = dict(cloud=b, detector_from_lidar=np.eye(4))
            pose = np.eye(4)
            def read():
                previous = sweeps.PreviousSweep(a, 50_000_000, pose)
                return sweeps.infer_pair(frame, previous, cache, {}, lambda: [1])[1]
            self.assertFalse(read())
            self.assertTrue(read())
            a.write_bytes(b"older changed")
            self.assertFalse(read())
            b.write_bytes(b"current changed")
            self.assertFalse(read())
            pose[0, 3] += .2
            self.assertFalse(read())
            previous = sweeps.PreviousSweep(a, 50_000_000, np.eye(4))
            with self.assertRaisesRegex(ValueError, "changed"):
                sweeps.infer_pair(frame, previous, cache, {"new": True}, lambda: a.write_bytes(b"different"))

    def test_replay_shares_one_worker_and_rejects_mismatched_scans(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cloud, previous = root / "lidar.bin", root / "past.bin"
            cloud.write_bytes(b"original")
            previous.write_bytes(b"previous")
            frame = dict(frame="key", scene="scene", timestamp_ns=80_000_000, cloud=cloud,
                         ego_from_lidar=np.eye(4), world_from_ego=np.eye(4),
                         world_from_lidar=np.eye(4), detector_from_lidar=np.eye(4))
            reference = dict(frame, lidar=str(cloud))
            history = sweeps.PreviousSweep(previous, 50_000_000, np.eye(4))
            args = (root / "frames.jsonl", "scene", "config", root, root, root)
            raw = dict(provider="CPU", model_ms=13., raw=[[20, 0, 0, 1, .6, 1.7, 0, .5, 0],
                                                        [90, 0, 0, 1, .6, 1.7, 0, .5, 0]])
            with (patch.object(drive, "load_recording", return_value=[frame]),
                  patch.object(sweeps, "previous_sweeps", return_value=[history]),
                  patch.object(drive, "RecordingLidar") as constructor,
                  patch.object(sweeps.sys, "path", sweeps.sys.path.copy())):
                worker = constructor.return_value
                worker.key = dict(weights_sha256={"model": "test"})
                worker.infer.return_value = (raw, True)
                for other in (dict(reference, timestamp_ns=1), dict(reference, lidar=str(previous)),
                              dict(reference, detector_from_lidar=2*np.eye(4))):
                    with self.assertRaisesRegex(ValueError, "calibrated keyframes"):
                        sweeps.replay_scans(*args, keyframes=[other])
                constructor.assert_not_called()
                current, pairs, stats = sweeps.replay_scans(*args, keyframes=[reference])
                constructor.assert_called_once()
                worker.close.assert_called_once()
                self.assertEqual(worker.infer.call_count, 2)
                self.assertEqual(current["providers"], ["CPU"])
                self.assertEqual(current["detector_ms"], [13.])
                self.assertEqual(current["boxes"][0], [dict(pairs[0][0], id="lidar-0")])
                self.assertEqual(stats["keyframes"], stats["keyframe_cache_hits"])
                self.assertEqual(stats["cache_hits"], 1)
                worker.reset_mock()
                training, stats = sweeps.replay_pairs(*args)
                worker.infer.assert_called_once_with(frame, 2, history)
                self.assertEqual(training, pairs)
                self.assertNotIn("keyframes", stats)

                def changed(*args):
                    cloud.write_bytes(b"modified after initial scan")
                    return raw, False

                worker.infer.side_effect = changed
                with self.assertRaisesRegex(ValueError, "changed"):
                    sweeps.replay_scans(*args, keyframes=[reference])
                self.assertEqual(worker.close.call_count, 2)

    def test_linked_history_uses_ego_motion_and_checks_pose_times(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            mounts = {"lidar": dict(rotation=[1, 0, 0, 0], translation=[0, 0, 2])}
            frames, rows, poses = [], [], []
            for i, stamp in enumerate((1000, 451000, 501000, 801000, 1001000)):
                token = str(i)
                path = root / f"{i}.bin"
                path.touch()
                rows.append(("scene", dict(token=token, filename=path.name, timestamp=stamp, is_key_frame=i%2==0,
                                           prev=str(i - 1) if i else "", calibrated_sensor_token="lidar", ego_pose_token=token)))
                poses.append(dict(token=token, timestamp=stamp, translation=[i, 0., 0.], rotation=[1, 0, 0, 0]))
                if i % 2 == 0:
                    pose = np.eye(4)
                    pose[:3, 3] = [i, 0., 2.]
                    frames.append(dict(dataset="nuscenes", scene="scene", frame=token, sample_token=token,
                                       timestamp_ns=stamp*1000, cloud=path, world_from_lidar=pose))
            with (patch.object(sweeps, "read_scene", return_value=(root, "v1.0-mini", frames)),
                  patch.object(sweeps.nusc, "_records", return_value=poses),
                  patch.object(sweeps.nusc, "_lidar_rows", return_value=(rows, mounts))):
                manifest = root / "frames.jsonl"
                first, previous, stale = sweeps.previous_sweeps(manifest, frames)
                self.assertIsNone(first)
                self.assertIsNone(stale)
                self.assertEqual(previous.age_ns, 50_000_000)
                np.testing.assert_allclose(previous.align(np.array([[3., 1., 0.]])), [[2., 1., 0.]])
                extended = sweeps.preceding_sweeps(manifest, frames, count=3, max_age_ns=220_000_000)
                self.assertEqual([[scan.age_ns for scan in group] for group in extended],
                                 [[], [50_000_000], [200_000_000]])
                poses[1]["timestamp"] += 1
                with self.assertRaisesRegex(ValueError, "timestamps"):
                    sweeps.previous_sweeps(manifest, frames)


if __name__ == "__main__":
    unittest.main()

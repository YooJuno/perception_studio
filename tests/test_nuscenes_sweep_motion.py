"""Exercise the opt-in measured sweep path with a linked keyframe recording."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.nuscenes_detection import read_scene
from tools.nuscenes_track_review import TRACK_COLUMNS, tracks_for_review, write_tracklets
from tools.perception_data import nusc, nusc_transform
from tools.research_results import records
from tools.static_scene import generate


def write_table(path, names, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(names)
        writer.writerows(rows)


def linked_recording(root):
    dataset = root / "official"
    metadata = dataset / "v1.0-mini"
    metadata.mkdir(parents=True)
    recording = root / "prepared"
    recording.mkdir()
    run = root / "result"
    (run / "track-review").mkdir(parents=True)
    (run / "native").mkdir()
    scene = "scene-0001"
    scene_token = "a" * 32
    mount = {"token": "mount", "sensor_token": "sensor", "rotation": [1., 0., 0., 0.], "translation": [0., 0., 2.]}
    ego = {"token": "ego", "rotation": [1., 0., 0., 0.], "translation": [0., 0., 0.]}
    matrix = nusc_transform(mount).tolist()
    rotation, shift = nusc._pose(mount, "LiDAR mount")
    frames, scans, native, timings, samples, sweep_rows = [], [], [], [], [], []
    for index in range(21):
        token = f"{index:032x}"
        sample = f"{100 + index // 10:032x}"
        sample_time_us = 1_530_000_000_000_000 + index * 100_000
        timestamp = sample_time_us * 1000
        keyframe = index % 10 == 0
        cloud = dataset / f"{token}.bin"
        moving_x = 5. + .2 * index
        np.array([[moving_x, 0, 0, .1, 1], [20, 2, 0, .2, 1]], dtype="<f4").tofile(cloud)
        sweep_rows.append({"token": token, "sample_token": sample, "is_key_frame": keyframe,
                           "timestamp": sample_time_us, "calibrated_sensor_token": mount["token"],
                           "ego_pose_token": ego["token"], "filename": cloud.name,
                           "prev": f"{index - 1:032x}" if index else "", "next": f"{index + 1:032x}" if index < 20 else ""})
        scans.append((scene, token, timestamp, int(keyframe), cloud, *nusc._rotation_matrix(rotation), *shift))
        native.append((scene, token, "studio", "1", 0, .8, moving_x, 0, 2, 1, 1, 1, 0, 1, int(index == 0)))
        timings.append((scene, token, "studio", .001))
        if keyframe:
            samples.append({"token": sample, "scene_token": scene_token})
            frames.append({"dataset": "nuscenes", "scene": scene, "frame": token, "sample_token": sample,
                           "timestamp_ns": timestamp, "timestamp_domain": "nuscenes_unix", "ego_timestamp_ns": timestamp,
                           "lidar": str(cloud), "cloud": str(cloud), "world_from_lidar": matrix,
                           "detector_from_lidar": matrix, "cameras": []})

    tables = {"scene": [{"name": scene, "token": scene_token}], "sample": samples, "sample_data": sweep_rows,
              "sensor": [{"token": "sensor", "channel": "LIDAR_TOP"}], "calibrated_sensor": [mount], "ego_pose": [ego],
              "sample_annotation": [{"token": "held-out", "sample_token": samples[0]["token"]}]}
    fingerprints = []
    for name, rows in tables.items():
        path = metadata / f"{name}.json"
        path.write_text(json.dumps(rows))
        stat = path.stat()
        fingerprints.append((name, stat.st_size, stat.st_mtime_ns))
    (recording / "import.json").write_text(json.dumps({"type": "NuScenesImport", "source": {
        "release": "v1.0-mini", "dataset": str(dataset), "tables": fingerprints}}))
    manifest = recording / "frames.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in frames))
    report = {"type": "NuScenesSceneDetection", "version": 1, "manifest": str(manifest), "scene": scene, "score": .35,
              "release": "v1.0-mini", "sweeps": True, "scans": len(scans), "labels": {"frames": len(frames)}}
    (run / "summary.json").write_text(json.dumps(report))
    write_table(run / "scans.tsv", nusc.MANIFEST_COLUMNS, scans)
    write_table(run / "native/tracks.tsv", TRACK_COLUMNS, native)
    write_table(run / "native/tracking-timings.tsv", ("scene", "frame", "profile", "tracking_ms"), timings)
    tracklets = run / "track-review/tracklets.jsonl"
    write_tracklets(tracklets, {"studio": tracks_for_review(run, frames, report)})
    return manifest, tracklets, run


class NuScenesSweepMotionTests(unittest.TestCase):
    def test_measured_sweeps_estimate_motion_without_expanding_keyframe_masks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, tracklets, run = linked_recording(root)
            before = generate(manifest, tracklets, root / "before", .3, 1., 0.)
            self.assertEqual(before["removed_points"], 0)
            self.assertNotIn("motion_estimation", before)

            output = root / "augmented"
            after = generate(manifest, tracklets, output, .3, 1., 0., sweep_motion_run=run)
            source = after["motion_estimation"]
            self.assertEqual(source["source"], "nuscenes_confirmed_measured_sweeps")
            self.assertEqual((source["input_sweeps"], source["support_sweeps"], source["support_observations"]), (21, 20, 20))
            self.assertEqual(after["predicted_gap_observations"], 1)
            self.assertEqual((after["frames"], after["changed_scans"], after["removed_points"]), (3, 2, 2))
            self.assertEqual([row["frame"] for row in records(output / "frames.jsonl")],
                             [row["frame"] for row in records(manifest)])
            motion = list(records(output / "motion.jsonl"))
            self.assertEqual({row["state"] for row in motion}, {"moving"})
            self.assertTrue(all(abs(row["speed_m_s"] - 2.) < 1e-8 for row in motion))

    def test_mixed_review_or_changed_sweep_inputs_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, tracklets, run = linked_recording(root)
            original = tracklets.read_text()
            output = root / "invalid"
            with self.assertRaisesRegex(ValueError, "without review-only options"):
                generate(manifest, tracklets, output, .3, 1., 0., approved_only=True, sweep_motion_run=run)
            edited = json.loads(original)
            edited["observations"][0]["state"] = "rejected"
            tracklets.write_text(json.dumps(edited) + "\n")
            with self.assertRaisesRegex(ValueError, "differ from the unedited keyframe tracks"):
                generate(manifest, tracklets, output, .3, 1., 0., sweep_motion_run=run)
            tracklets.write_text(original)
            timings = run / "native/tracking-timings.tsv"
            timings.write_text("\n".join(timings.read_text().splitlines()[:-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "does not cover every linked LiDAR sweep"):
                generate(manifest, tracklets, output, .3, 1., 0., sweep_motion_run=run)
            self.assertFalse(output.exists())

    def test_sweep_motion_requires_pose_metadata_and_is_independent_of_object_labels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, tracklets, run = linked_recording(root)
            original = generate(manifest, tracklets, root / "original", .3, 1., 0., sweep_motion_run=run)
            metadata = root / "official/v1.0-mini"
            (metadata / "sample_annotation.json").write_text("[]\n")
            rerun = generate(manifest, tracklets, root / "rerun", .3, 1., 0., sweep_motion_run=run)
            self.assertEqual(rerun["motion_estimation"], original["motion_estimation"])
            for name in ("frames.jsonl", "motion.jsonl", "map-poses.jsonl"):
                self.assertEqual((root / "rerun" / name).read_bytes(), (root / "original" / name).read_bytes())
            with self.assertRaisesRegex(ValueError, "source metadata changed"):
                read_scene(manifest.parent, "scene-0001")

            (metadata / "ego_pose.json").write_text("[]\n")
            with self.assertRaisesRegex(ValueError, "source metadata changed"):
                generate(manifest, tracklets, root / "invalid", .3, 1., 0., sweep_motion_run=run)


if __name__ == "__main__":
    unittest.main()

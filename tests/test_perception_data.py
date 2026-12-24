import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.boreas_recording import boxes as boreas_boxes, fill_annotation_gaps, poses as boreas_poses
from tools.nuscenes_import import import_recording
from tools.nuscenes_labels import export_labels
from tools.nuscenes_projection_audit import compare_reference, project_points
from tools.perception_data import CAMERAS, driving_ego_pose, lidar_pose_at, nusc, nusc_frames, project, rectified_camera, transform, write_recording


class PerceptionDataTests(unittest.TestCase):
    def test_projection_comparison_keeps_scan_order_and_detects_interior_mismatch(self):
        points = np.array([[0., 0., 2.], [0., 0., -2.], [100., 0., 2.]])
        intrinsic = [[50., 0., 20.], [0., 60., 30.], [0., 0., 1.]]
        pixels, depth, visible = project_points(points, np.eye(4), intrinsic, (80, 90))
        np.testing.assert_array_equal(visible, [True, False, False])
        studio = np.column_stack((pixels[visible], depth[visible]))
        reference = np.array([[1.0001, 40., 10.], [20.01, 30., 2.00001]])
        summary = compare_reference(studio, reference, (80, 90))
        self.assertEqual((summary["reference_matched_points"], summary["reference_boundary_points"]), (1, 1))
        self.assertAlmostEqual(summary["max_sdk_pixel_error_px"], .01)
        with self.assertRaisesRegex(ValueError, "interior"):
            compare_reference(studio, np.array([[25., 30., 2.]]), (80, 90))

    def test_boreas_gap_fill_keeps_only_recorded_sensor_times_and_all_labels(self):
        scans = list(range(0, 1_201_000, 100_000))
        labelled = [0, 200_000, 1_200_000]
        selected = fill_annotation_gaps(labelled, scans)
        self.assertEqual(selected, list(range(0, 1_201_000, 200_000)))
        self.assertTrue(set(labelled) <= set(selected) <= set(scans))

    def test_boreas_pose_and_box_keep_the_devkit_passive_yaw_convention(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "poses.csv").write_text(
                "ROSTime,easting,northing,altitude,roll,pitch,heading\n"
                "1598986289111738,1,2,3,0,0,1.5707963267948966\n"
            )
            (root / "labels.txt").write_text("track-id Car 4 2 1 10 2 -1 1.5707963267948966 9\n")
            pose = boreas_poses(root / "poses.csv")[1598986289111738]
            box, = boreas_boxes(root / "labels.txt")
            np.testing.assert_allclose(pose[:3, 0], [0, -1, 0], atol=1e-12)
            np.testing.assert_allclose(pose[:3, 3], [1, 2, 3])
            np.testing.assert_allclose(box["orientation_xyzw"], [0, 0, -2**-.5, 2**-.5])
            self.assertEqual(box["id"], "track-id")
            self.assertEqual(box["size"], [4., 2., 1.])

    def test_boreas_ego_axes_point_forward_for_legacy_and_new_recordings(self):
        lidar = transform(np.eye(3), (4., 5., 2.2))
        applanix = transform([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], (4., 5., 1.75))
        vehicle = driving_ego_pose("boreas-objects-v1", lidar, applanix)
        np.testing.assert_allclose(vehicle, transform(np.eye(3), (4., 5., 1.75)))
        np.testing.assert_allclose(driving_ego_pose("boreas-objects-v1", lidar, vehicle), vehicle)
        np.testing.assert_allclose(driving_ego_pose("nuscenes", lidar, applanix), applanix)

    def test_pose_interpolation_respects_time_coverage_and_shortest_rotation(self):
        def rotation(degrees):
            turn = np.deg2rad(degrees)
            c, s = np.cos(turn), np.sin(turn)
            return [[c, -s, 0], [s, c, 0], [0, 0, 1]]

        epoch = 1_532_401_191_234_567_890
        future = epoch + 100_000_000
        track = ([epoch, future], {epoch: transform(rotation(170), (0, 0, 0)),
                                  future: transform(rotation(-170), (2, 0, 0))})
        mid = lidar_pose_at(track, epoch + 50_000_000, 100_000_000)
        np.testing.assert_allclose(mid, transform(rotation(180), (1, 0, 0)), atol=1e-12)
        self.assertIsNone(lidar_pose_at(track, epoch - 1, 100_000_000))
        self.assertIsNone(lidar_pose_at(track, epoch + 50_000_000, 99_000_000))

    def test_nuscenes_cameras_use_their_own_ego_pose_and_exact_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            version = root / "v1.0-mini"
            version.mkdir()
            identity = [1, 0, 0, 0]
            lidar_token = "a" * 32
            channels = ("LIDAR_TOP", *CAMERAS)
            pose_rows = [
                {"token": "ego-scan", "translation": [0, 0, 0], "rotation": identity},
                {"token": "ego-camera", "translation": [2, 0, 0], "rotation": identity},
            ]
            sensors = [{"token": name, "channel": name} for name in channels]
            calibration = [
                {"token": name, "sensor_token": name, "rotation": identity,
                 "translation": [1, 0, 2] if name == "LIDAR_TOP" else [0, 0, 2],
                 "camera_intrinsic": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]}
                for name in channels
            ]
            capture = []
            for name in channels:
                lidar = name == "LIDAR_TOP"
                (root / name).write_bytes(b"\x00" * 20)
                capture.append({"token": lidar_token if lidar else name, "filename": name,
                    "sample_token": "sample", "is_key_frame": True, "calibrated_sensor_token": name,
                    "ego_pose_token": "ego-scan" if lidar else "ego-camera",
                    "timestamp": 1_532_401_191_234_567 + (0 if lidar else 23_000), "width": 640, "height": 480})
            tables = {
                "scene": [{"token": "scene", "name": "scene-0103", "first_sample_token": "sample",
                           "last_sample_token": "sample", "nbr_samples": 1}],
                "sample": [{"token": "sample", "scene_token": "scene", "prev": "", "next": "", "timestamp": 1}],
                "sensor": sensors, "calibrated_sensor": calibration, "sample_data": capture, "ego_pose": pose_rows,
                "category": [{"token": "car", "name": "vehicle.car"}],
                "instance": [{"token": "original-object-id", "category_token": "car"}],
                "visibility": [{"token": "4", "level": "v80-100"}],
                "sample_annotation": [{"token": "box", "sample_token": "sample", "instance_token": "original-object-id",
                                       "translation": [11, 3, 4], "size": [2, 4, 1.5], "rotation": [2**-.5, 0, 0, 2**-.5],
                                       "num_lidar_pts": 60, "num_radar_pts": 2, "visibility_token": "4"}],
            }
            for table, data in tables.items():
                (version / f"{table}.json").write_text(json.dumps(data))
            frame, = nusc_frames(root, version.name, None, None)
            self.assertEqual(frame["timestamp_ns"], 1_532_401_191_234_567_000)
            self.assertEqual(len(frame["cameras"]), 6)
            self.assertEqual(frame["cameras"][0]["timestamp_ns"] - frame["timestamp_ns"], 23_000_000)
            self.assertEqual(frame["cameras"][0]["T_camera_source"][0][3], -1)
            self.assertEqual(frame["cameras"][0]["T_camera_lidar_same_time"][0][3], 1)
            self.assertEqual(frame["cameras"][0]["sample_data_token"], CAMERAS[0])
            self.assertEqual(frame["detector_from_lidar"][0][3], 0)
            self.assertEqual(frame["detector_from_lidar"][2][3], 2)
            recording = root / "prepared"
            recording.mkdir()
            manifest = recording / "frames.jsonl"
            manifest.write_text(json.dumps(frame) + "\n")
            labels = recording / "labels"
            summary = export_labels(root, recording, version.name, labels)
            self.assertEqual((summary["boxes"], summary["tracks"]), (1, 1))
            scene = labels / "scene-0103"
            doc = json.loads((scene / lidar_token / "scene.json").read_text())
            self.assertEqual(doc["source"], "ground_truth")
            box, = doc["boxes"]
            self.assertEqual(box["id"], "original-object-id")
            self.assertEqual(box["center"], [10, 3, 2])
            self.assertEqual(box["size"], [4, 2, 1.5])
            np.testing.assert_allclose(box["orientation_xyzw"], [0, 0, 2**-.5, 2**-.5])
            track = json.loads((scene / "tracklets.jsonl").read_text())
            self.assertEqual((track["source"], track["track_id"]), ("ground_truth", box["id"]))
            self.assertEqual(track["observations"][0]["dataset_annotation"]["lidar_points"], 60)
            manifest.write_text(json.dumps(dict(frame, timestamp_ns=frame["timestamp_ns"] + 1)) + "\n")
            other_labels = recording / "other-labels"
            with self.assertRaisesRegex(ValueError, "LiDAR capture or pose differs"):
                export_labels(root, recording, version.name, other_labels)
            self.assertFalse(other_labels.exists())

            imported = import_recording(root, version.name, ["scene-0103"], root / "imports")
            published = Path(imported["recording"])
            self.assertFalse(imported["reused"])
            self.assertEqual((imported["frames"], imported["boxes"], imported["tracks"]), (1, 1, 1))
            saved_review = published / "labels" / "scene-0103" / lidar_token / "reviews" / "draft.json"
            saved_review.parent.mkdir()
            saved_review.write_text("{}")
            reopened = import_recording(root, version.name, ["scene-0103"], root / "imports")
            self.assertTrue(reopened["reused"])
            self.assertEqual(reopened["recording"], imported["recording"])
            self.assertTrue(saved_review.is_file())

            sensor_only = root / "v1.0-test"
            sensor_only.mkdir()
            for key in ("scene", "sample", "sensor", "calibrated_sensor", "sample_data", "ego_pose"):
                (sensor_only / f"{key}.json").write_text(json.dumps(tables[key]))
            test_import = import_recording(root, sensor_only.name, [], root / "imports")
            self.assertEqual((test_import["frames"], test_import["boxes"]), (1, 0))
            self.assertFalse((Path(test_import["recording"]) / "labels").exists())

            (root / CAMERAS[0]).unlink()
            other_cache = root / "failed-imports"
            with self.assertRaisesRegex(ValueError, "Missing nuScenes data file"):
                import_recording(root, version.name, ["scene-0103"], other_cache)
            self.assertEqual(list(other_cache.iterdir()), [])

    def test_predictions_stay_unreviewed_and_timestamps_filter_cameras(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording = root / "recording"
            recording.mkdir()
            output = root / "out"
            output.mkdir()
            run = root / "run"
            run.mkdir()
            token = "b" * 32
            ns = 1_532_401_191_234_567_890
            optical_from_lidar = transform([[0, -1, 0], [0, 0, -1], [1, 0, 0]], (0, 0, 0))
            cameras = [
                rectified_camera(name, "fixture", root / "frame.png", ns + delta, "fixture_clock",
                    [[500, 0, 320], [0, 500, 240], [0, 0, 1]], (640, 480), optical_from_lidar)
                for name, delta in (("front", 0), ("late", 60_000_000))
            ]
            record = {"scene": "scene-example", "frame": token, "dataset": "fixture",
                "timestamp_ns": ns, "timestamp_domain": "fixture_clock", "cloud": str(root / "scan.bin"),
                "detector_from_lidar": transform(np.eye(3), (0, 0, 2)).tolist(), "cameras": cameras}
            self.assertEqual(write_recording(recording, iter([record])), 1)
            with (run / "detections.tsv").open("w", newline="") as file:
                writer = csv.writer(file, delimiter="\t")
                writer.writerow("scene frame class_id score x y z length width height yaw".split())
                writer.writerow(("scene-example", token, 0, .88, 10, 0, 2, 4, 2, 2, 0))
                writer.writerow(("scene-example", token, 0, .15, 12, 0, 2, 4, 2, 2, 0))
            (run / "timings.tsv").write_text(f"scene\tframe\tdetector_ms\nscene-example\t{token}\t1\n")
            report = project(recording, run, output, "test-model", 50_000_000, .35, False)
            self.assertEqual(report, {"frames": 1, "camera_views": 1, "candidates": 1, "skipped_camera_views": 1})
            review = json.loads((output / "scene-example" / token / "front.json").read_text())
            self.assertTrue(review["time_alignment_verified"])
            item, = review["candidates"]
            self.assertEqual(item["review_state"], "unreviewed")
            self.assertFalse(item["human_ground_truth"])
            np.testing.assert_allclose(item["bbox_xyxy"], [257.5, 177.5, 382.5, 302.5])
            snapshot = json.loads((output / "scene-example" / token / "scene.json").read_text())
            self.assertEqual(len(snapshot["boxes"]), 2)
            filtered = root / "filtered"
            project(recording, run, filtered, "test-model", 50_000_000, .35, False, filter_snapshot=True)
            snapshot = json.loads((filtered / "scene-example" / token / "scene.json").read_text())
            self.assertEqual([box["confidence"] for box in snapshot["boxes"]], [.88])
            (run / "timings.tsv").write_text("scene\tframe\tdetector_ms\n")
            with self.assertRaisesRegex(ValueError, "same processed scans"):
                project(recording, run, output, "test-model", 50_000_000, .35, False)

    def test_camera_labels_use_the_benchmark_transform_and_ignore_sweeps(self):
        with tempfile.TemporaryDirectory() as temporary:
            recording = Path(temporary)
            frame = {"scene": "scene-0103", "frame": "a" * 32, "dataset": "nuscenes", "timestamp_ns": 42,
                     "timestamp_domain": "nuscenes_unix", "cloud": str(recording / "keyframe.bin"),
                     "ego_timestamp_ns": 42, "world_from_ego": np.eye(4).tolist(),
                     "world_from_lidar": transform(np.eye(3), (1, 0, 2)).tolist(),
                     "detector_from_lidar": np.eye(4).tolist(), "cameras": []}
            write_recording(recording, [dict(frame, detector_from_lidar=transform(np.eye(3), (0, 0, 2)).tolist())])
            scene, token = frame["scene"], frame["frame"]
            sweep = "b" * 32
            (recording / "timings.tsv").write_text(f"scene\tframe\tdetector_ms\n{scene}\t{token}\t1\n{scene}\t{sweep}\t1\n")
            det = "scene frame class_id score x y z length width height yaw".replace(" ", "\t")
            (recording / "detections.tsv").write_text(
                det + f"\n{scene}\t{token}\t0\t.9\t11\t2\t3\t4\t2\t1\t0\n"
                      f"{scene}\t{token}\t0\t.95\t-.1\t0\t2\t2\t2\t1\t0\n"
                      f"{scene}\t{token}\t0\t.95\t.4\t0\t2\t4\t2\t1\t1.5707963267948966\n"
                      f"{scene}\t{sweep}\t1\t.9\t12\t2\t3\t4\t2\t1\t0\n")
            run_manifest = recording / "run.tsv"
            with run_manifest.open("w", newline="") as output:
                writer = csv.writer(output, delimiter="\t")
                writer.writerow(nusc.MANIFEST_COLUMNS)
                writer.writerow((scene, token, 42, 1, frame["cloud"], *np.eye(3).flat, 1, 0, 2))
                writer.writerow((scene, sweep, 43, 0, "sweep.bin", *np.eye(3).flat, 1, 0, 2))
            labels = recording / "labels"
            summary = project(recording, recording, labels, "test-model", 50_000_000, .35, False,
                              run_manifest=run_manifest, exclude_ego_vehicles=True)
            self.assertEqual(summary["frames"], 1)
            self.assertEqual(summary["ego_vehicle_boxes_removed"], 1)
            snapshot = json.loads((labels / scene / token / "scene.json").read_text())
            self.assertEqual(len(snapshot["boxes"]), 2)
            self.assertEqual(snapshot["boxes"][0]["center"], [11, 2, 1])
            self.assertFalse((labels / scene / sweep).exists())
            stale = run_manifest.read_text().replace(f"{token}\t42", f"{token}\t41")
            run_manifest.write_text(stale)
            with self.assertRaisesRegex(ValueError, "keyframe does not match"):
                project(recording, recording, labels, "test-model", 50_000_000, .35, False,
                        run_manifest=run_manifest)

    def test_kitti_projection_uses_lidar_and_camera_measurement_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording, run, output = (root / name for name in ("recording", "run", "out"))
            for directory in (recording, run, output):
                directory.mkdir()
            stamp = 1_000_000_000
            optical = transform([[0, -1, 0], [0, 0, -1], [1, 0, 0]], (0, 0, 0))
            frame = {"scene": "drive", "frame": "aaa", "dataset": "kitti-raw", "timestamp_ns": stamp,
                     "ego_timestamp_ns": stamp, "timestamp_domain": "fixture_clock",
                     "cloud": str(root / "scan.bin"), "detector_from_lidar": transform(np.eye(3), (0, 0, 2)).tolist(),
                     "world_from_lidar": np.eye(4).tolist(), "cameras": [
                         rectified_camera("front", "fixture", root / "frame.png", stamp + 40_000_000,
                                          "fixture_clock", np.eye(3), (640, 480), optical)]}
            after = dict(frame, frame="bbb", timestamp_ns=stamp + 100_000_000, ego_timestamp_ns=stamp + 100_000_000,
                         world_from_lidar=transform(np.eye(3), (0, 2, 0)).tolist(), cameras=[])
            write_recording(recording, (frame, after))
            (run / "detections.tsv").write_text("scene\tframe\tclass_id\tscore\tx\ty\tz\tlength\twidth\theight\tyaw\n")
            (run / "timings.tsv").write_text("scene\tframe\tdetector_ms\ndrive\taaa\t1\ndrive\tbbb\t1\n")
            report = project(recording, run, output, "test-model", 50_000_000, .35, False, compensate_ego_motion=True)
            self.assertEqual(report["ego_motion_compensated_views"], 1)
            review = json.loads((output / "drive/aaa/front.json").read_text())
            self.assertAlmostEqual(review["calibration"]["T_camera_source"][0][3], .8)

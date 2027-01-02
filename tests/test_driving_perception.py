import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tools.a2d2_recording import can_signals, ego_poses
from tools.driving_benchmark import DEFAULT_MODELS, summarize, verify_suite
from tools.driving_classes import reference_class
from tools.driving_detection_failures import find_failures, group_incidents
from tools.driving_evaluation import gather, lidar_detection_scores, load_predictions, model_regressions
from tools.driving_events import Observation, find_events
from tools.driving_frustum import supplement
from tools.driving_frustum_mask import connected_returns, silhouette
from tools.driving_fusion_ab import SWEEP_MODELS, compare, frame_matches, overlap_fraction, reference_returns, strata
from tools.driving_inference_cache import InferenceCache
from tools.driving_lidar_geometry import LidarPedestrianGeometry
from tools.driving_models import PIPELINES
from tools.driving_perception import (CameraImageError, SceneTracker, calibrated_views, camera_pedestrians, decode_boxes,
                                      fuse, infer_camera_inputs, load_recording, pedestrian_label_gaps, permitted_frames,
                                      read_calibrated_camera)
from tools.perception_data import align_kitti_captures
from tools.surround_filter import break_pedestrian_ties


def box(center, score=.55):
    return dict(class_name="pedestrian", center=center, size=[2, 2, 2], orientation_xyzw=[0, 0, 0, 1], confidence=score)


class DrivingPerceptionTests(unittest.TestCase):
    def test_lidar_geometry_requires_dense_isolated_corners_from_different_scans(self):
        horizontal, height = np.meshgrid(np.linspace(-.28, .28, 10), np.linspace(-.20, .7, 10))
        s, z = horizontal.ravel(), height.ravel()
        face = np.full(len(s), -.28)
        corner = np.vstack((np.column_stack((face, s, z)), np.column_stack((s, face, z)))) + [10., 0., 0.]

        def scan(check, stamp, lateral, points=corner, *, crowded=False, scene="street"):
            transform = np.eye(4)
            transform[1, 3] = lateral
            target = dict(box([10., -lateral, 0.]), size=[.8, .8, 1.6])
            boxes = [target]
            if crowded:
                boxes.append(dict(target, center=[10.8, -lateral, 0.]))
            frame = dict(scene=scene, timestamp_ns=stamp, world_from_lidar=transform)
            return check.rejected(frame, points - transform[:3, 3], boxes)

        check = LidarPedestrianGeometry(.35)
        self.assertEqual(scan(check, 1, 0.), set())
        self.assertEqual(scan(check, 100_000_001, 0.), set())
        self.assertEqual(scan(check, 300_000_001, 2.), {0})
        self.assertEqual(scan(check, 400_000_001, 2., corner[:3]), set())
        self.assertEqual(scan(check, 500_000_001, 2., crowded=True), set())
        self.assertEqual(scan(check, 600_000_001, 2., scene="another street"), set())

    def test_lidar_only_recording_does_not_validate_camera_assets(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            scan = root / "scan.bin"
            scan.touch()
            pose = np.eye(4)
            mount = np.eye(4)
            mount[2, 3] = 1.5
            row = dict(scene="a", dataset="argoverse2", frame="123", timestamp_ns=123, ego_timestamp_ns=123,
                       timestamp_domain="sensor", world_from_lidar=pose.tolist(), world_from_ego=pose.tolist(),
                       detector_from_lidar=mount.tolist(), lidar=scan.name, cameras=[])
            manifest = root / "frames.jsonl"
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with patch("tools.driving_perception.calibrated_views", side_effect=AssertionError("Camera accessed")):
                frame, = load_recording(manifest, "a", use_cameras=False)
            self.assertEqual((frame["cameras"], frame["cloud"]), ([], scan))
            with self.assertRaisesRegex(ValueError, "synchronized"):
                load_recording(manifest, "a")

    def test_lidar_detection_scores_ignore_tracks_and_use_operating_score_for_counts(self):
        row = dict(scene="a", frame="123", timestamp_ns=123,
                   ego=[0., 0.], gt=[dict(kind="pedestrian", xy=[11., 0.])])
        model = "none"
        pose = np.eye(4)
        pose[0, 3] = 1.
        with TemporaryDirectory() as folder:
            root = Path(folder)
            frames = root / "frames"
            frames.mkdir()
            frame = frames / "0.json"
            data = dict(type="DrivingPerceptionFrame", schema_version=1, scene="a", frame="123",
                        timestamp_ns=123, frame_index=0, objects=[], processing_ms=1)
            frame.write_text(json.dumps(data))
            self.assertEqual(load_predictions(root, row, 0, pose, sha256(), include_detections=True), ([], 1, None))
            data["lidar_detections"] = [dict(class_name="pedestrian", center=[10., 0., 0.], confidence=.3),
                                       dict(class_name="car", center=[10., 0., 0.], confidence=.8)]
            frame.write_text(json.dumps(data))
            _, _, detections = load_predictions(root, row, 0, pose, sha256(), include_detections=True)
            row["lidar_detections"] = {model: detections}
            scored = lidar_detection_scores([row], model, 15)
            self.assertEqual(scored["pedestrian"], dict(center_ap=1., matched=0, missed=1, false_positives=0))
            self.assertEqual(scored["car"], dict(center_ap=None, matched=0, missed=0, false_positives=1))
            detections[1]["geometry_rejected"] = True
            self.assertEqual(lidar_detection_scores([row], model, 15)["car"]["false_positives"], 0)
            self.assertEqual(lidar_detection_scores([row], model, 15, verify_geometry=False)
                             ["car"]["false_positives"], 1)

    def test_independent_sensor_choices_keep_their_detector_and_run_identity(self):
        for lidar, camera, standard, temporal in (
            ("tiny", "yolox_s", "yolox_s", "mobius_temporal"),
            ("tiny", "nanodet", "nanodet", "mobius_nanodet"),
            ("transfusion", "yolox_s", "transfusion_yolox_s", "mobius_transfusion"),
            ("transfusion", "nanodet", "transfusion_nanodet", "mobius_transfusion_nanodet"),
        ):
            for key in (standard, temporal):
                pipeline = PIPELINES[key]
                self.assertEqual((pipeline.camera, pipeline.lidar, pipeline.temporal), (camera, lidar, key == temporal))
        self.assertEqual(PIPELINES["none"].camera, "none")
        self.assertEqual(PIPELINES["transfusion_only"].camera, "none")
        self.assertEqual(PIPELINES["transfusion_only"].lidar, "transfusion")
        self.assertTrue(all(PIPELINES[key].lidar == "tiny" for key in DEFAULT_MODELS))


    def test_pedestrian_appearance_only_adjusts_plausible_motion_ties(self):
        red, blue = np.eye(2)
        track = SimpleNamespace(kind="person", appearance=(red,))
        detections = [dict(appearance=(blue,)), dict(appearance=(red,)), dict(appearance=(red,))]
        costs = np.array([[0., .18, 2.]])
        break_pedestrian_ties(costs, [track], detections)
        self.assertLess(costs[0, 1], costs[0, 0])
        self.assertEqual(costs[0, 2], 2.)

    def test_camera_detectors_share_pixels_and_cache_their_own_outputs(self):
        with TemporaryDirectory() as folder:
            image_path = Path(folder) / "frame.jpg"
            image_path.write_bytes(b"sensor fixture")
            frame = dict(image=image_path, image_size=[4, 3])
            image = np.zeros((3, 4, 3), dtype=np.uint8)
            primary, masks = Mock(return_value=["object"]), Mock(return_value=["person mask"])
            masks.identity = {"model": "mask"}
            cache = InferenceCache(Path(folder) / "cache")
            with patch("tools.driving_perception.read_calibrated_camera", return_value=image) as read:
                result = infer_camera_inputs(frame, cache, {"model": "base"}, primary, masks)
                self.assertEqual((result.detections, result.cached, result.masks, result.masks_cached),
                                 (["object"], False, ["person mask"], False))
                self.assertIs(result.image, image)
                read.assert_called_once_with(frame)
                self.assertIs(primary.call_args.kwargs["image"], masks.call_args.kwargs["image"])
                again = infer_camera_inputs(frame, cache, {"model": "base"}, primary, masks)
                self.assertEqual((again.detections, again.cached, again.masks, again.masks_cached),
                                 (["object"], True, ["person mask"], True))
                self.assertIsNone(again.image)
                self.assertEqual(read.call_count, 1)

    def test_sparse_sweeps_preserve_measured_tracks_without_extending_coasting(self):
        tracker = SceneTracker(0)
        direct = dict(box([10., 0., 0.]), camera_recovered=False, camera_evidence=[])
        recovered = dict(direct, camera_recovered=True, lidar_returns=1, sweep_support=[dict(frame_index=4)])
        def advance(millis, boxes):
            return tracker.update(dict(timestamp_ns=millis * 1_000_000, world_from_lidar=np.eye(4),
                                       world_from_ego=np.eye(4)), boxes)

        original, = advance(0, [direct])
        advance(100, [direct])
        measured, = advance(500, [recovered])
        self.assertEqual(measured["id"], original["id"])
        self.assertIn("sweep_support", measured)
        coast, = advance(600, [])
        self.assertTrue(coast["coasting"])
        self.assertNotIn("sweep_support", coast)
        self.assertEqual(advance(700, []), [])
        returned, = advance(800, [direct])
        self.assertEqual(returned["id"], original["id"])

    def test_current_camera_or_three_returns_renew_sweep_coasting(self):
        direct = dict(box([10., 0., 0.]), camera_recovered=False, camera_evidence=[])
        cases = ((1, [dict(camera="front")]), (3, []))
        for count, evidence in cases:
            with self.subTest(returns=count):
                tracker = SceneTracker(0)
                recovered = dict(direct, camera_recovered=True, lidar_returns=count, camera_evidence=evidence,
                                 sweep_support=[dict(frame_index=3)])
                for millis, boxes in ((0, [direct]), (100, [direct]), (500, [recovered])):
                    tracker.update(dict(timestamp_ns=millis * 1_000_000, world_from_lidar=np.eye(4),
                                        world_from_ego=np.eye(4)), boxes)
                coast, = tracker.update(dict(timestamp_ns=700_000_000, world_from_lidar=np.eye(4),
                                             world_from_ego=np.eye(4)), [])
                self.assertTrue(coast["coasting"])

    def test_sweep_comparison_tracks_transitions_and_unpaired_false_positives(self):
        baseline, candidate = SWEEP_MODELS
        target = dict(id="person", kind="pedestrian", xy=[5., 0.])
        def prediction(ident, x):
            return dict(id=ident, kind="pedestrian", xy=[x, 0.])

        frames = [(i, dict(frame=str(i), timestamp_domain="sensor", cameras=[])) for i in range(2)]
        rows = [dict(index=0, timestamp_ns=0, ego=[0., 0.], gt=[target],
                     **{baseline: [prediction(11, 5.)], candidate: [dict(prediction(21, 5.), coasting=True)]}),
                dict(index=1, timestamp_ns=1, ego=[0., 0.], gt=[target],
                     **{baseline: [prediction(11, 5.), prediction(12, 25.)],
                        candidate: [prediction(22, 5.), prediction(23, 24.5),
                                    dict(prediction(24, 16.), coasting=True)]})]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for i, _ in frames:
                (root / str(i)).mkdir()
                (root / str(i) / "scene.json").write_text('{"boxes":[]}', encoding="utf-8")
            result = compare(dict(frames=rows), frames, root, root / "frames.jsonl", SWEEP_MODELS)
        extra, switch = result["changes"]
        self.assertEqual((extra["event"], extra["outcome"], extra["candidate_track"]), ("false_positive", "sweeps_only", 24))
        self.assertTrue(extra["coasting"])
        self.assertEqual((switch["event"], switch["baseline_track"], switch["candidate_previous_track"],
                          switch["candidate_track"]), ("id_switch", 11, 21, 22))
        self.assertEqual(result["metrics"][candidate]["id_switches"], 1)
        self.assertEqual(result["metrics"][candidate]["false_positives"], 2)
        self.assertEqual(result["measured_metrics"][candidate]["missed"], 1)
        self.assertEqual(result["measured_metrics"][candidate]["id_switches"], 0)
        self.assertEqual(result["measured_metrics"][candidate]["false_positives"], 1)
        missed, = result["measured_changes"]
        self.assertEqual((missed["outcome"], missed["baseline_track"], missed["candidate_track"]), ("single_only", 11, None))

    def test_sweep_comparison_marks_nearby_unscored_labels_without_reclassifying_false_positives(self):
        baseline, candidate = SWEEP_MODELS
        frame = dict(frame="stamp", timestamp_domain="sensor", dataset="nuscenes", cameras=[], world_from_lidar=np.eye(4))
        label = dict(id="scooter", class_name="human.pedestrian.personal_mobility", center=[5., 0., 0.],
                     size=[1., 1., 1.], orientation_xyzw=[0., 0., 0., 1.])
        detections = [dict(id=1, kind="pedestrian", xy=[5.1, 0.]), dict(id=2, kind="pedestrian", xy=[15., 0.])]
        row = dict(index=0, timestamp_ns=0, ego=[0., 0.], gt=[], **{baseline: [], candidate: detections})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "stamp").mkdir()
            (root / "stamp/scene.json").write_text(json.dumps(dict(boxes=[label])), encoding="utf-8")
            result = compare(dict(frames=[row]), [(0, frame)], root, root / "frames.jsonl", SWEEP_MODELS)
        first, second = result["measured_changes"]
        self.assertEqual(first["unscored_label"]["id"], "scooter")
        self.assertAlmostEqual(first["unscored_label"]["distance_m"], .1)
        self.assertNotIn("unscored_label", second)
        self.assertEqual(result["measured_metrics"][candidate]["false_positives"], 2)

    def test_reference_return_fallback_counts_current_points_in_the_oriented_box(self):
        yaw = np.sqrt(.5)
        box = dict(id="person", center=[5., 0., 0.], size=[4., 1., 2.], orientation_xyzw=[0., 0., yaw, yaw])
        sensor = dict(frame="capture", dataset="boreas-objects-v1", cloud="scan.bin")
        points = np.array([[5., 1.4, .1, 0.], [5., -1.4, .1, 0.], [5.8, .4, .2, 0.], [5., 1., 1.2, 0.]], dtype="<f4")
        known = {("capture", "car"): {"lidar_points": 0}}
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "frames.jsonl"
            points.tofile(manifest.parent / sensor["cloud"])
            counts, sources = reference_returns(sensor, manifest, [box, {"id": "car"}], [box], known)
        self.assertEqual(counts, {"person": 2, "car": 0})
        self.assertEqual(sources, {"person": "scan", "car": "dataset"})

    def test_fusion_ab_keeps_track_ids_separate_and_measures_only_nearer_overlap(self):
        gt = [dict(id="person", kind="pedestrian", xy=[3., 1.])]
        lidar_prior, lidar_last, fusion_prior, fusion_last = {}, {}, {}, {}
        lidar = [dict(id=21, kind="pedestrian", xy=[3., 1.])]
        fused = [dict(id=38, kind="pedestrian", xy=[3., 1.])]
        self.assertEqual(frame_matches(gt, lidar, lidar_prior, lidar_last), ({"person": 21}, 0))
        self.assertEqual(frame_matches(gt, fused, fusion_prior, fusion_last), ({"person": 38}, 0))
        self.assertEqual(frame_matches(gt, [], lidar_prior, lidar_last), ({}, 0))
        self.assertEqual(frame_matches(gt, fused, fusion_prior, fusion_last), ({"person": 38}, 0))

        bounds = np.array([0., 0., 10., 10.])
        nearer_half = [5., 0., 10., 10.]
        cover = overlap_fraction(bounds, 10., np.array([nearer_half, bounds]), np.array([8., 12.]))
        self.assertEqual(cover, .5)
        self.assertEqual(strata(15., 3, cover), {"total": "Within 30 m", "distance": "15–30 m",
                         "lidar_returns": "1–3 returns", "camera_box_overlap": "50%+ overlap"})
        self.assertEqual(strata(10., None, None)["camera_box_overlap"], "No eligible projection")

    def test_detection_case_context_uses_adjacent_scene_matches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "frames.jsonl"
            predictions = root / "run" / "frames"
            predictions.mkdir(parents=True)
            pose = np.eye(4).tolist()
            scene_frames = {0: 17, 2: None, 4: 21, 5: 22, 7: None}
            rows = []
            for index in range(8):
                token = f"scan-{index}"
                scene = "drive" if index in scene_frames else "other-drive"
                rows.append(dict(dataset="nuscenes", scene=scene, frame=token, timestamp_ns=index,
                                 timestamp_domain="source", world_from_lidar=pose, world_from_ego=pose))
                if index not in scene_frames:
                    continue
                labels = root / "labels" / scene / token
                labels.mkdir(parents=True)
                (labels / "scene.json").write_text(json.dumps(dict(
                    type="SceneSnapshot", source="ground_truth", provenance={"annotation_origin": "dataset"},
                    frame_id="lidar_flu", units="meters", scene_id=token, timestamp_ns=index, timestamp_domain="source",
                    boxes=[dict(id="person", class_name="human.pedestrian.adult", center=[10, 0, 0]),
                           dict(id="other-person", class_name="human.pedestrian.adult", center=[20, 0, 0])])))
                if index == 7:
                    continue
                objects = [dict(id=99, class_name="pedestrian", center=[20, 0, 0], coasting=False)]
                track_id = scene_frames[index]
                if track_id is not None:
                    objects.append(dict(id=track_id, class_name="pedestrian", center=[10, 0, 0], coasting=False))
                (predictions / f"{index}.json").write_text(json.dumps(dict(
                    type="DrivingPerceptionFrame", schema_version=1, scene=scene, frame=token, frame_index=index,
                    timestamp_ns=index, objects=objects, processing_ms=1.)))
            manifest.write_text("\n".join(map(json.dumps, rows)))
            report = find_failures(manifest, manifest, "drive", predictions.parent)

        self.assertEqual(report["checked_frames"], 4)
        missed, switched_after_gap, switched = report["cases"]
        self.assertEqual((missed["frame_index"], missed["kind"]), (2, "missed"))
        self.assertEqual((missed["previous_frame_track_id"], missed["next_frame_track_id"]), ("17", "21"))
        self.assertEqual(switched_after_gap["prior_id"], "17")
        self.assertNotIn("previous_frame_track_id", switched_after_gap)
        self.assertEqual(switched_after_gap["next_frame_track_id"], "22")
        self.assertEqual(switched["previous_frame_track_id"], "21")
        self.assertNotIn("next_frame_track_id", switched)
        self.assertEqual(report["incidents"], [{"case_indices": [0]}, {"case_indices": [1, 2]}])

    def test_detection_incidents_split_when_a_failure_or_identity_changes(self):
        def missed(frame, reference):
            return dict(frame_index=frame, kind="missed", reference_id=reference, **{"class": "pedestrian"})

        def false_positive(frame, track, label="pedestrian"):
            return dict(frame_index=frame, kind="false_positive", track_id=track, **{"class": label})

        entries = [missed(4, "a"), missed(4, "b"), false_positive(4, "a"),
                   missed(6, "a"), false_positive(6, "a"), false_positive(6, "c"),
                   missed(9, "a"), missed(9, "b"), false_positive(9, "a", "bicycle"),
                   missed(13, "a"), false_positive(13, "a")]
        # A result or label gap at scene position 3 must separate runs of failures.
        positions = {4: 0, 6: 1, 9: 2, 11: 3, 13: 4}
        incidents = group_incidents(entries, positions)
        self.assertEqual([item["case_indices"] for item in incidents],
                         [[0, 3, 6], [1], [2, 4], [5], [7], [8], [9], [10]])

    def test_camera_loads_from_a_unicode_path_without_opencv_path_decoding(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "주행 녹화"
            folder.mkdir()
            camera = dict(image=folder / "frame.jpg", image_size=[48, 64])
            pixels = np.full((64, 48, 3), 127, dtype=np.uint8)
            success, encoded = cv2.imencode(".jpg", pixels)
            self.assertTrue(success)
            camera["image"].write_bytes(encoded.tobytes())
            with patch("tools.driving_perception.cv2.imread", return_value=None) as filename_decode:
                self.assertEqual(read_calibrated_camera(camera).shape, pixels.shape)
                filename_decode.assert_not_called()
            with self.assertRaisesRegex(CameraImageError, "calibration expects 64×48"):
                read_calibrated_camera(dict(camera, image_size=[64, 48]))
            camera["image"].unlink()
            with self.assertRaisesRegex(CameraImageError, "Cannot read camera image"):
                read_calibrated_camera(camera)

    def test_playback_does_not_read_the_next_frame_until_the_cursor_advances(self):
        read = []

        def frames():
            for index in (4, 5):
                read.append(index)
                yield index

        with TemporaryDirectory() as directory:
            permits = Path(directory)
            (permits / "4").mkdir()
            (permits / "6").mkdir()
            feed = permitted_frames(frames(), permits, first=4, count=2)
            self.assertEqual(next(feed), 4)

            def advance(_):
                self.assertEqual(read, [4])
                (permits / "5").mkdir()

            with patch("tools.driving_perception.sleep", side_effect=advance) as wait:
                self.assertEqual(next(feed), 5)
                wait.assert_called_once_with(.005)

    def test_paused_playback_backs_off_without_consuming_the_frame(self):
        with TemporaryDirectory() as directory:
            permits = Path(directory)
            frames = iter([4, 5])
            waits = []

            def advance(delay):
                waits.append(delay)
                if len(waits) == 2:
                    (permits / "4").mkdir()

            with patch("tools.driving_perception.perf_counter", side_effect=[0., .01, .3]), \
                    patch("tools.driving_perception.sleep", side_effect=advance):
                self.assertEqual(list(permitted_frames(frames, permits, first=4, count=1)), [4])
            self.assertEqual(waits, [.005, .02])
            self.assertEqual(next(frames), 5)

    def test_live_views_exclude_future_captures_even_with_negative_time_correction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "image.jpg").touch()
            camera = dict(camera_id="past", image="image.jpg", calibrated=True, timestamp_ns=90, timestamp_domain="clock",
                          T_camera_source=np.eye(4).tolist(), K=np.eye(3).tolist(), image_size=[64, 64])
            mount = np.eye(4)
            mount[0, 3] = 1
            cameras = [camera, dict(camera, camera_id="later", timestamp_ns=110),
                       dict(camera, camera_id="offset_later", source_timestamp_ns=110),
                       dict(camera, camera_id="retimed", source_timestamp_ns=95, T_camera_lidar_same_time=mount.tolist())]
            frame = dict(timestamp_ns=100, cameras=cameras)
            result = calibrated_views(frame, root / "frames.jsonl", "clock", live=True)
            self.assertEqual([view["camera_id"] for view in result], ["past", "retimed"])
            np.testing.assert_array_equal(result[1]["T_camera_source"], mount)
            (root / "image.jpg").unlink()
            pending = calibrated_views(frame, root / "frames.jsonl", "clock", live=True)
            self.assertEqual(len(pending), 2)
            with self.assertRaises(CameraImageError):
                read_calibrated_camera(pending[0])

    def test_missing_pedestrian_review_uses_distinct_measured_boxes_per_camera(self):
        front = dict(camera_id="CAM_FRONT", timestamp_ns=110, K=[[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                     image_size=(100, 100), T_camera_source=np.eye(4))
        side = dict(front, camera_id="CAM_FRONT_RIGHT", timestamp_ns=120)
        detection = dict(class_name="person", bbox_xyxy=[40, 40, 60, 60], confidence=.9)
        neighbor = dict(detection, bbox_xyxy=[49, 40, 69, 60], confidence=.82)
        prediction_only = dict(detection, bbox_xyxy=[74, 40, 94, 60], confidence=.88)
        detections = [detection, neighbor, prediction_only, dict(detection, confidence=.7),
                      dict(detection, bbox_xyxy=[10, 10, 20, 20], confidence=.49),
                      dict(detection, bbox_xyxy=[10, 10, 20, 20], class_name="bicycle"),
                      dict(detection, bbox_xyxy=[110, 10, 125, 20])]
        people = [camera_pedestrians(front, detections), camera_pedestrians(side, [detection])]
        measured = [box([0, 0, 11]), dict(box([3.6, 0, 11]), coasting=True),
                    dict(box([3.6, 0, 11]), backfilled=True), dict(box([3.6, 0, 11]), class_name="car")]
        rows = pedestrian_label_gaps([front, side], people, measured)
        self.assertEqual(rows, [dict(camera="CAM_FRONT", camera_timestamp_ns=110,
                                    bounds=(74., 40., 94., 60.), score=.88),
                                dict(camera="CAM_FRONT", camera_timestamp_ns=110,
                                    bounds=(49., 40., 69., 60.), score=.82)])

    def test_recovery_requires_both_modalities_and_two_observations(self):
        camera = dict(camera_id="CAM_FRONT", K=[[100, 0, 50], [0, 100, 50], [0, 0, 1]],
                      image_size=[100, 100], T_camera_source=np.eye(4))
        observation = dict(class_name="person", bbox_xyxy=[40, 40, 60, 60], confidence=.9)
        raw = [box([0, 0, 11], .2), box([6, 0, 11]), box([-6, 0, 11], .18), box([0, 0, 11], .14)]
        expected = fuse(raw, [camera], [[observation]])
        self.assertEqual([item["camera_recovered"] for item in expected], [True, False])
        self.assertEqual(len(expected[0]["camera_evidence"]), 1)
        self.assertEqual(fuse(raw, [], [])[0]["center"], [6, 0, 11])
        tracker = SceneTracker(0)
        frame = dict(timestamp_ns=0, world_from_lidar=np.eye(4), world_from_ego=np.eye(4))
        first = tracker.update(frame, expected)
        self.assertEqual([item["id"] for item in first], ["2"])
        second = tracker.update(dict(frame, timestamp_ns=100_000_000), expected)
        self.assertEqual({item["id"] for item in second}, {"1", "2"})
        later = tracker.update(dict(frame, timestamp_ns=200_000_000), [])
        self.assertTrue(all(item["coasting"] and not item["camera_evidence"] for item in later))

    def test_vehicle_prior_uses_world_direction_and_does_not_constrain_frustum_boxes(self):
        pose = np.eye(4)
        pose[:2, :2] = [[0., -1.], [1., 0.]]
        frame = dict(timestamp_ns=0, world_from_lidar=pose, world_from_ego=np.eye(4))
        vehicle = dict(box([10., 0., 0.]), class_name="car", camera_recovered=False, camera_evidence=[])
        for frustum, variances in ((False, [2.25, 64.]), (True, [64., 64.])):
            tracker = SceneTracker(0)
            tracker.update(frame, [dict(vehicle, frustum=frustum)])
            observed = tracker.tracker.live[0].kf.errorCovPost[2:4, 2:4]
            np.testing.assert_allclose(observed, np.diag(variances))
        next_frame = dict(frame, timestamp_ns=500_000_000)
        tracker = SceneTracker(0)
        first = tracker.update(frame, [vehicle])[0]["id"]
        objects = tracker.update(next_frame, [dict(vehicle, center=[10., 3., 0.]),
                                             dict(vehicle, center=[15., 0., 0.])])
        self.assertGreater(next(obj for obj in objects if obj["id"] == first)["center"][0], 14.)

    def test_decode_recovers_lidar_center_and_excludes_ego_cuboid(self):
        transform = np.eye(4)
        transform[2, 3] = 2.
        frame = dict(detector_from_lidar=transform, ego_from_lidar=np.eye(4))
        rows = [[0., 0., 2., 5., 2., 2., 0., .8, 0.], [5., 1., 3., 1., 1., 2., 0., .7, 4.]]
        decoded = decode_boxes(frame, np.asarray(rows))
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0]["class_name"], "pedestrian")
        self.assertEqual(decoded[0]["center"], [5., 1., 1.])

    def test_kitti_projection_collocates_asynchronous_captures(self):
        rows = []
        for i in range(3):
            pose = np.eye(4)
            pose[0, 3] = i
            rows.append(dict(dataset="kitti-raw", scene="city", timestamp_domain="sensor", timestamp_ns=i * 100_000_000 + 25_000_000,
                             ego_timestamp_ns=i * 100_000_000, world_from_lidar=pose.tolist(), world_from_ego=pose.tolist(),
                             cameras=[dict(timestamp_ns=i * 100_000_000 + 50_000_000, T_camera_source=np.eye(4).tolist())]))
        frames = list(align_kitti_captures(rows))
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]["ego_timestamp_ns"], frames[0]["timestamp_ns"])
        self.assertAlmostEqual(frames[0]["world_from_lidar"][0][3], .25)
        self.assertAlmostEqual(frames[0]["cameras"][0]["T_camera_source"][0][3], -.25)

    def test_evaluation_insists_on_complete_matching_scene(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "frames.jsonl"
            row = dict(scene="a", dataset="argoverse2", frame="123", timestamp_ns=123,
                       timestamp_domain="sensor", world_from_lidar=np.eye(4).tolist(), world_from_ego=np.eye(4).tolist())
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
            run = root / "run"
            run.mkdir()
            (run / "report.json").write_text(json.dumps(dict(type="DrivingPerception", schema_version=1, scene="a",
                dataset="argoverse2", manifest_sha256="other", frames=1, camera_model="none", provider="CPU")))
            with self.assertRaisesRegex(ValueError, "same recording"):
                gather(manifest, "a", [run])
        self.assertEqual(reference_class("argoverse2", "BICYCLIST"), "bicycle")
        self.assertIsNone(reference_class("nuscenes", "movable_object.barrier"))

    def test_inference_cache_reuses_only_exact_sensor_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "image"
            source.write_bytes(b"recorded-image")
            cache = InferenceCache(root / "cache")
            self.assertEqual(cache.get("camera", source, {"model": "a"}, lambda: [1]), ([1], False))
            self.assertEqual(cache.get("camera", source, {"model": "a"}, lambda: [2]), ([1], True))
            self.assertEqual(cache.get("camera", source, {"model": "b"}, lambda: [3]), ([3], False))
            source.write_bytes(b"changed-recorded-image")
            self.assertEqual(cache.get("camera", source, {"model": "a"}, lambda: [4]), ([4], False))

    def test_camera_frustum_needs_an_above_ground_lidar_cluster(self):
        pose = np.eye(4)
        pose[2, 3] = 1.5
        optical = [[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]
        camera = dict(camera_id="front", T_camera_source=optical, K=[[120, 0, 100], [0, 120, 100], [0, 0, 1]],
                      image_size=[200, 200])
        ground = np.array([[x, y, -1.5] for x in np.linspace(11.5, 12.5, 12) for y in np.linspace(-.8, .8, 12)])
        returns = np.array([[12., y, z] for y in (-.17, -.04, .08, .17) for z in (-.4, -.6, -.9, -1.15)])
        detection = dict(class_name="person", confidence=.82, bbox_xyxy=[93, 97, 107, 118])
        self.assertEqual(supplement(ground, pose, [], [camera], [[detection]]), [])
        predicted = supplement(np.concatenate((ground, returns)), pose, [], [camera], [[detection]])
        self.assertEqual(len(predicted), 1)
        self.assertTrue(predicted[0]["frustum"] and predicted[0]["camera_recovered"])
        self.assertGreaterEqual(predicted[0]["lidar_returns"], 4)
        self.assertAlmostEqual(predicted[0]["center"][0], 12.23, delta=.15)
        self.assertEqual(supplement(np.concatenate((ground, returns)), pose, predicted, [camera], [[detection]]), predicted)

        def run(segment):
            return supplement(np.concatenate((ground, returns)), pose, [], [camera], [[detection]],
                              segmenter=lambda _: segment, inspect=True)[0]["camera_evidence"][0]["frustum_points"]

        masked = run(lambda _: lambda pixels: (pixels[:, 0] < 101.) & (pixels[:, 1] < 111.))
        fallback = run(lambda _: lambda pixels: np.zeros(len(pixels), dtype=bool))
        self.assertEqual(masked["method"], "mask")
        self.assertGreater(masked["rejected_count"], 0)
        self.assertTrue(all(u < 101. and v < 111. for u, v in masked["selected"]))
        self.assertEqual(fallback["method"], "box_fallback")
        self.assertEqual(fallback["selected_count"], predicted[0]["lidar_returns"])

    def test_silhouette_and_connected_returns_keep_local_support(self):
        image = np.full((90, 140, 3), 70, np.uint8)
        image[32:56, 50:84] = (210, 35, 170)
        mask = silhouette(image, [36., 20., 98., 69.])
        self.assertIsNotNone(mask)
        np.testing.assert_array_equal(mask(np.array([[70., 40.], [40., 24.], [150., 40.]])), [True, False, False])
        cloud = np.column_stack((np.r_[np.arange(8) * .08, 2. + np.arange(3) * .08], np.zeros((11, 2))))
        cluster = np.column_stack((np.zeros((11, 3)), np.arange(11)))
        np.testing.assert_array_equal(connected_returns(cluster, cloud, 8, vehicle=True), cluster[:8])

    def test_frustum_regressions_keep_new_misses_even_when_counts_are_equal(self):
        old = dict(missed={"recovered": "car"}, matches={"lost": 10}, switched={"same": 20},
                   extras=[dict(id=2, kind="car", xy=[0., 0.])])
        new = dict(missed={"lost": "car"}, matches={"recovered": 30}, switched={"same": 60, "changed": 41},
                   extras=[dict(id=22, kind="car", xy=[.1, 0.]), dict(id=32, kind="car", xy=[8., 0.])])
        self.assertEqual(model_regressions([dict(index=17)], {0: old}, {0: new}), [
            dict(frame_index=17, kind="false_positive", track_id=32),
            dict(frame_index=17, kind="missed", reference_id="lost", baseline_track_id=10),
            dict(frame_index=17, kind="switch", reference_id="changed", track_id=41)])

    def test_fixed_suite_rejects_a_changed_keyframe_or_reference(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "frames.jsonl"
            row = dict(scene="demo", dataset="nuscenes", timestamp_ns=12, frame="token")
            manifest.write_text(json.dumps(row) + "\n")
            labels = root / "labels" / "demo"
            (labels / "token").mkdir(parents=True)
            refs = labels / "token" / "scene.json"
            refs.write_bytes(b"{}\n")
            (labels / "tracklets.jsonl").write_bytes(b"{}\n")
            ref = sha256(b"{}\n").hexdigest()
            suite = dict(type="FrustumRegressionSuite", schema_version=1, dataset="nuscenes",
                         scenes=[dict(scene="demo", frames=1, frames_sha256=sha256(b'[["token",12]]').hexdigest(),
                                      reference_sha256=ref, tracklets_sha256=ref)])
            self.assertEqual(verify_suite(manifest, suite), ["demo"])
            refs.write_bytes(b'{"another":"label"}\n')
            with self.assertRaisesRegex(ValueError, "Reference labels differ"):
                verify_suite(manifest, suite)
            manifest.write_text(json.dumps(dict(row, timestamp_ns=13)) + "\n")
            with self.assertRaisesRegex(ValueError, "Recorded frames differ"):
                verify_suite(manifest, suite)


    def test_driving_events_need_observed_motion_across_a_fixed_heading(self):
        positions = [(9., 2.), (9., .1), (9., -2.)]
        track = [Observation(i, i, i * 300_000_000, np.array(point), np.zeros(2), np.array([1., 0.]))
                 for i, point in enumerate(positions)]
        events = find_events({(12, "pedestrian"): track})
        self.assertEqual({item["kind"] for item in events}, {"nearby", "crossing"})
        crossing = next(item for item in events if item["kind"] == "crossing")
        self.assertEqual(crossing["frame"], 1)
        self.assertEqual(crossing["observations"], 3)
        self.assertEqual(find_events({(12, "pedestrian"): [track[0], track[2]]}), [])
        stationary = [Observation(i, i, i * 300_000_000, np.array([9., 2.]), np.zeros(2), np.array(heading))
                      for i, heading in enumerate(((1., 0.), (.707, .707), (0., 1.)))]
        self.assertEqual([item["kind"] for item in find_events({(12, "pedestrian"): stationary})], ["nearby"])

    def test_a2d2_can_motion_uses_recorded_units_without_extrapolation(self):
        samples = list(range(0, 600_000, 100_000))
        bus = dict(vehicle_speed=dict(unit="Unit_KiloMeterPerHour", values=[[t, 36.] for t in samples]),
                   angular_velocity_omega_z=dict(unit="Unit_DegreOfArcPerSecon", values=[[t, 0.] for t in samples]))
        encoded = json.dumps(bus).encode()
        signals = can_signals(BytesIO(encoded), 50_000, 450_000)
        poses = ego_poses([50_000, 450_000], signals)
        self.assertAlmostEqual(poses[450_000][0, 3], 4.)
        self.assertEqual(poses[450_000][1, 3], 0.)
        with self.assertRaisesRegex(ValueError, "does not bracket"):
            can_signals(BytesIO(encoded), 50_000, 550_000)

    def test_multi_scene_idf1_combines_identity_counts(self):
        first = dict(idf1=.5, matched=4, missed=2, false_positives=2, switches=1)
        other = dict(idf1=.75, matched=14, missed=2, false_positives=0, switches=1,
                     identity_tp=11, identity_fp=3, identity_fn=5)
        with self.assertRaisesRegex(ValueError, "identity counts"):
            summarize([first, other])
        other["idf1"] = 22. / 30.
        merged = summarize([first, other])
        self.assertEqual(merged["identity_tp"], 14)
        self.assertAlmostEqual(merged["idf1"], 28. / 42.)


if __name__ == "__main__":
    unittest.main()

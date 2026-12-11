from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

AVAILABLE = find_spec("trackeval") is not None and find_spec("shapely") is not None

if AVAILABLE:
    import numpy as np

    from tools.tracking_evaluation import labels_by_frame
    from tools.tracking_metrics import Box, oriented_iou, score_tracking
    from tools.tracking_review_data import native_tracks, reviewed_tracks, score_inputs


@unittest.skipUnless(AVAILABLE, "Requires the tracking evaluation runtime")
class TrackingMetricsTests(unittest.TestCase):
    def test_oriented_overlap_uses_vertical_intersection(self):
        target = Box("reference", (0, 0, 0, 4, 2, 2, 0))
        rotated = Box("rotated", (0, 0, 0, 4, 2, 2, np.pi / 2))
        above = Box("above", (0, 0, 2, 4, 2, 2, 0))
        np.testing.assert_allclose(oriented_iou([target], [rotated, above]), [[1 / 3, 0]])

    def test_report_points_back_to_the_last_match_across_a_gap(self):
        target = Box("reference", (1, 2, 3, 4, 2, 2, 0))
        frames = [{"frame": str(i), "timestamp_ns": 1_000_000_000 + i * 100_000_000} for i in range(4)]
        predictions = [[Box("10", target.geometry)], [Box("10", target.geometry)], [], [Box("11", target.geometry)]]
        metrics, switches = score_tracking(frames, [[target]] * 4, predictions)
        self.assertEqual((metrics["matched"], metrics["missed"], metrics["switches"]), (3, 1, 1))
        self.assertEqual((switches[0]["previous_frame"], switches[0]["frame"]), ("1", "3"))
        self.assertAlmostEqual(metrics["idf1"], 4 / 7)

    def test_mismatched_labels_and_incomplete_native_replay_fail(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            frame = {"scene": "drive", "frame": "1000000", "timestamp_ns": 1_000_000_000,
                     "timestamp_domain": "boreas_unix"}
            annotation = directory / "labels/drive/1000000/scene.json"
            annotation.parent.mkdir(parents=True)
            annotation.write_text(json.dumps({
                "type": "SceneSnapshot", "schema_version": 1, "source": "ground_truth",
                "frame_id": "lidar_flu", "units": "meters", "scene_id": frame["frame"],
                "timestamp_domain": frame["timestamp_domain"], "timestamp_ns": frame["timestamp_ns"] + 1,
                "provenance": {"annotation_origin": "dataset", "dataset_id": "boreas-objects-v1"},
                "boxes": [],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not match"):
                labels_by_frame(directory, [frame])
            (directory / "tracking-timings.tsv").write_text("scene\tframe\tprofile\ttracking_ms\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "entire capture"):
                native_tracks(directory, frame["scene"], [frame], 1.9, .5)

    def test_revision_scores_edits_and_only_confirmed_interpolations(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            original = directory / "review-tracklets.jsonl"
            frames = [{"scene": "drive", "frame": str(i), "timestamp_ns": i, "timestamp_domain": "clock"}
                      for i in range(4)]
            box = {"center_m": [1., 0., 0.], "size_m": [4., 2., 2.], "orientation_xyzw": [0., 0., 0., 1.]}
            decisions = [("observed", "unreviewed"), ("observed", "rejected"),
                         ("interpolated", "unreviewed"), ("interpolated", "accepted")]
            rows = [{**frame, "class_name": "car", "box_lidar": box, "state": decision, "evidence": evidence}
                    for frame, (evidence, decision) in zip(frames, decisions)]
            path = directory / "tracks.json"
            revision = {"type": "ReviewedTracklets", "schema_version": 1, "units": "meters", "frame_id": "lidar_flu",
                        "source_tracklets": str(original), "tracks": [
                            {"track_id": "42", "scene": "drive", "profile": "studio", "observations": rows}]}
            path.write_text(json.dumps(revision), encoding="utf-8")
            parsed = reviewed_tracks(path, original, frames, [{"name": "studio"}])
            self.assertEqual(set(score_inputs(parsed, {row["frame"] for row in rows})["studio"]),
                             {("0", "car"), ("3", "car")})
            revision["source_tracklets"] = str(directory / "unrelated.jsonl")
            path.write_text(json.dumps(revision), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "saved from this evaluation"):
                reviewed_tracks(path, original, frames, [{"name": "studio"}])

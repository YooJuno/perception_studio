import tempfile
import unittest
from pathlib import Path

from tools.fusion_comparison import (LCF3D_REPOSITORY, LCF3D_REVISION, compare,
                                     read_lcf3d_run, sha256, summarize_report, write_json)


class FusionComparisonTests(unittest.TestCase):
    def test_paired_summary_tracks_labels_per_frame_and_keeps_false_positive_only_classes(self):
        car = {"id": "car-track", "class_name": "car"}
        pedestrian = {"id": "person-track", "class_name": "pedestrian"}
        rows = {
            "first": {"scene": "scene-0103", "dataset": [car, pedestrian],
                      "lidar": {"missed_ids": [pedestrian["id"]], "boxes": []},
                      "fusion": {"missed_ids": [car["id"]], "boxes": [{"class_name": "truck", "false_positive": True}]}},
            "second": {"scene": "scene-0103", "dataset": [car],
                       "lidar": {"missed_ids": [car["id"]], "boxes": []},
                       "fusion": {"missed_ids": [], "boxes": []}},
            "third": {"scene": "scene-0916", "dataset": [pedestrian],
                      "lidar": {"missed_ids": [], "boxes": []},
                      "fusion": {"missed_ids": [], "boxes": []}},
        }
        summary = summarize_report(rows, ("lidar", "fusion"))
        classes = {row["label"]: row for row in summary["by_class"]}
        self.assertEqual(summary["frames_by_scene"], {"scene-0103": 2, "scene-0916": 1})
        self.assertEqual(summary["paired_changes"], {"recovered": 2, "newly_missed": 1})
        self.assertEqual(classes["car"]["paired_changes"], {"recovered": 1, "newly_missed": 1})
        self.assertEqual(classes["truck"]["detection_counts"]["fusion"],
                         {"matched": 0, "false_positives": 1, "missed": 0})
        baseline = summarize_report(rows, ("lidar",))
        self.assertNotIn("paired_changes", baseline)
        self.assertNotIn("fusion", baseline["detection_counts"])

    def test_matching_is_same_class_confidence_ordered_and_one_to_one(self):
        pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        frame = {"world_from_lidar": pose, "world_from_ego": pose}
        annotations = [{"id": "car", "class_name": "car", "center": [0, 0, 0]},
                       {"id": "bicycle", "class_name": "bicycle", "center": [5, 0, 0]}]
        predictions = [
            {"id": "duplicate", "class_name": "car", "center": [0, 0, 0], "confidence": .5},
            {"id": "high-confidence", "class_name": "car", "center": [1, 0, 0], "confidence": .9},
            {"id": "wrong-class", "class_name": "truck", "center": [5, 0, 0], "confidence": .8},
            {"id": "outside-range", "class_name": "car", "center": [55, 0, 0], "confidence": .99},
        ]
        result = compare(frame, predictions, annotations, .1)
        self.assertEqual([(box["id"], box["false_positive"]) for box in result["boxes"]],
                         [("high-confidence", False), ("wrong-class", True), ("duplicate", True)])
        self.assertEqual(result["missed_ids"], ["bicycle"])

    def test_paired_original_results_must_match_their_recorded_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for mode in ("lidar", "fusion"):
                write_json(root / f"{mode}.json", {"meta": {"use_lidar": True, "use_camera": mode == "fusion"},
                                                   "results": {"keyframe": []}})
            for name in ("metrics.json", "lidar_metrics.json"):
                write_json(root / name, {"mean_ap": 0})
            write_json(root / "provenance.json", {"schema_version": 1, "upstream_repository": LCF3D_REPOSITORY,
                "upstream_revision": LCF3D_REVISION, "dataset": {"version": "v1.0-mini", "split": "mini_val", "samples": 1},
                "artifacts": {path.name: sha256(path) for path in root.iterdir()}})
            results, _ = read_lcf3d_run(root, "v1.0-mini")
            self.assertEqual(results["fusion"]["results"], {"keyframe": []})
            (root / "lidar.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lidar.json differs"):
                read_lcf3d_run(root, "v1.0-mini")

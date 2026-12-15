import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.vector_map_review import CLASSES, build_review, match_frame, pooled_scores


def line(offset, score=None):
    vector = {"class_id": 0, "points": [[0, offset], [6, offset]], "matches": [False, False, False]}
    if score is not None:
        vector["score"] = score
    return vector


def parallel_distances(pred, truth):
    return -np.abs(pred[:, 0, 1, None] - truth[None, :, 0, 1])


def source_vector(offset, score=None):
    vector = {"type": 0, "cls_name": CLASSES[0], "pts": [[0, offset], [6, offset]], "pts_num": 2}
    if score is not None:
        vector["confidence_level"] = score
    return vector


class VectorMapReviewTests(unittest.TestCase):
    def test_confidence_order_duplicate_and_threshold(self):
        pred = [line(.6, .7), line(0, .9), line(0, .8)]
        truth = [line(0), line(1.3)]
        match_frame(pred, truth, parallel_distances)
        # The duplicate does not fall back to a second, farther annotation.
        self.assertEqual([row["matches"] for row in pred], [[False] * 3, [True] * 3, [False] * 3])
        self.assertEqual([row["matches"] for row in truth], [[True] * 3, [False] * 3])
        score = pooled_scores([{"predictions": pred, "reference": truth}])
        self.assertEqual(score["classes"][0]["ap"], [.5] * 3)
        self.assertEqual(score["classes"][1]["ap"], [None] * 3)

    def test_reference_token_alignment_partial_split_and_missing_annotation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = "a" * 32, "b" * 32
            manifest, pred, truth = (root / name for name in ("frames.jsonl", "pred.json", "gt.json"))
            manifest.write_text("".join(
                json.dumps({"dataset": "nuscenes", "sample_token": token, "frame": lidar, "timestamp_ns": 100 + i,
                            "scene": f"scene-{i:04d}"}) + "\n"
                for i, (token, lidar) in enumerate(((first, "c" * 32), (second, "d" * 32)))))
            pred.write_text(json.dumps({"results": [{"sample_token": first, "vectors": [source_vector(1, .9)]}]}))
            truth.write_text(json.dumps({"GTs": [{"sample_token": second, "vectors": [source_vector(2)]},
                                                  {"sample_token": first, "vectors": [source_vector(0)]}]}))
            with patch("tools.vector_map_review.original_scorer", return_value=(parallel_distances, "fixture")):
                file = build_review(manifest, pred, truth, root / "cache", root / "result", "Fixture")
                report = json.loads(file.read_text())
                self.assertFalse(report["scope"]["complete_reference"])
                self.assertEqual(report["scope"]["reference_samples"], 2)
                self.assertEqual(report["frames"][0]["frame"], "c" * 32)
                self.assertEqual(report["frames"][0]["predictions"][0]["matches"], [False, True, True])
                self.assertAlmostEqual(report["scores"]["map"], 2 / 3)
                truth.write_text(json.dumps({"GTs": [{"sample_token": second, "vectors": []}]}))
                with self.assertRaisesRegex(ValueError, "both the recording and reference"):
                    build_review(manifest, pred, truth, root / "cache", root / "invalid", "Fixture")
                self.assertFalse((root / "invalid").exists())

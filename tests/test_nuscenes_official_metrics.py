from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from tools.fusion_comparison import read_nuscenes_submission, sha256, write_json
from tools.nuscenes_official_metrics import official_samples, validate_submission, verify_split


class NuScenesOfficialMetricsTests(unittest.TestCase):
    def test_official_split_requires_exact_coverage_even_for_equal_counts(self):
        dataset = SimpleNamespace(
            scene=[{"name": "scene-a", "token": "a", "nbr_samples": 2},
                   {"name": "scene-b", "token": "b", "nbr_samples": 1}],
            sample=[{"token": "first", "scene_token": "a"}, {"token": "second", "scene_token": "a"},
                    {"token": "outside", "scene_token": "b"}],
        )
        expected = official_samples(dataset, ["scene-a"])
        self.assertEqual(expected, {"first", "second"})
        verify_split({"first", "second"}, expected, "mini_val")
        with self.assertRaisesRegex(ValueError, "1 missing, 1 outside"):
            verify_split({"first", "outside"}, expected, "mini_val")
        dataset.sample.pop(0)
        with self.assertRaisesRegex(ValueError, "missing keyframes"):
            official_samples(dataset, ["scene-a"])

    def test_submission_keeps_unfiltered_raw_score_velocity_and_attribute(self):
        box = {"sample_token": "first", "detection_score": .031337, "velocity": [1.5, -2.5],
               "attribute_name": "vehicle.moving", "detection_name": "car",
               "size": [2, 4, 1.5], "rotation": [1, 0, 0, 0], "translation": [1, 2, 3]}
        meta = {"use_camera": True, "use_lidar": False, "use_radar": False, "use_map": False, "use_external": False}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results_nusc.json"
            write_json(path, {"meta": meta, "results": {"outside": [], "first": [box], "second": []}})
            submission, provenance = read_nuscenes_submission(path, {"first", "second"})
            validate_submission(submission)
            self.assertEqual(submission, {"meta": meta, "results": {"first": [box], "second": []}})
            self.assertEqual(provenance["submission"]["sha256"], sha256(path))
            submission["results"]["second"].append(box)
            with self.assertRaisesRegex(ValueError, "does not match its sample token"):
                validate_submission(submission)

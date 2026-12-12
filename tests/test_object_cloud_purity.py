import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.object_cloud_purity import count_purity, evaluate, point_indices


class ObjectCloudPurityTests(unittest.TestCase):
    def test_official_categories_main_and_ego_excluded_denominators(self):
        categories = {0: "noise", 17: "vehicle.car", 24: "flat.driveable_surface", 31: "vehicle.ego"}
        stats = count_purity(np.array([0, 17, 17, 24, 31, 32]), "car", categories).summary()
        self.assertEqual(stats, {
            "selected_points": 6, "evaluated_points": 4, "matching_points": 2,
            "other_category_points": 2, "ego_points": 1, "void_points": 1, "unknown_points": 1,
            "semantic_purity": 0.5, "evaluated_points_without_ego": 3,
            "semantic_purity_without_ego": 2 / 3,
            "other_categories": {"flat.driveable_surface": 1, "vehicle.ego": 1},
        })
        only_ego = count_purity(np.array([31, 0]), "car", categories).summary()
        self.assertEqual(only_ego["semantic_purity"], 0.0)
        self.assertIsNone(only_ego["semantic_purity_without_ego"])

    def test_source_indices_are_exact_unique_and_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp)
            path = bundle / "indices.npy"
            np.save(path, [0, 4], allow_pickle=False)
            self.assertEqual(point_indices(bundle, path.name, 2, 5).tolist(), [0, 4])
            for invalid in ([0, 0], [-1, 4], [0, 5], [0.0, 4.0], [0]):
                with self.subTest(invalid=invalid):
                    np.save(path, invalid, allow_pickle=False)
                    with self.assertRaisesRegex(ValueError, "unique integers"):
                        point_indices(bundle, path.name, 2, 5)
            with self.assertRaisesRegex(ValueError, "inside the object bundle"):
                point_indices(bundle, str(path), 2, 5)

    def test_object_bundle_rejects_a_changed_source_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp)
            manifest = bundle / "frames.jsonl"
            manifest.write_text("{}\n", encoding="utf-8")
            (bundle / "objects").mkdir()
            (bundle / "objects/index.json").write_text(json.dumps({
                "type": "ObjectClouds", "schema_version": 1, "frame_id": "object", "units": "meters",
                "source_recording": str(manifest), "source_manifest_sha256": "0" * 64,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source manifest differs"):
                evaluate(bundle, bundle / "unused.tar.gz")

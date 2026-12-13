import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.spatial_retrieval_inputs import CAMERAS, LOCATIONS, VERSION, audit_geographic_infos, audit_vector_annotations, required_assets, safe_asset


class GeographicInputTests(unittest.TestCase):
    def test_offline_model_requires_real_vector_annotations(self):
        with self.assertRaisesRegex(ValueError, "offline vector annotations"):
            audit_vector_annotations([{"cams": {}}])
        annotation = {name: [] for name in ("divider", "ped_crossing", "boundary", "centerline")}
        annotation["divider"] = [np.array([[1., 2.], [3., 4.]])]
        result = audit_vector_annotations([{"annotation": annotation}])
        self.assertEqual(result, {"divider": 1, "ped_crossing": 0, "boundary": 0, "centerline": 0})
        for line in (np.array([[1., 2.]]), np.array([[1., float("nan")], [3., 4.]])):
            annotation["divider"] = [line]
            with self.assertRaisesRegex(ValueError, "invalid XY"):
                audit_vector_annotations([{"annotation": annotation}])

    def test_release_asset_selection_uses_both_recorded_indexes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / VERSION).mkdir()
            for table, token in (("sample_data", "lidar-record"), ("ego_pose", "recorded-pose")):
                (root / VERSION / (table + ".json")).write_text(json.dumps([{"token": token}]))
            frames = {"lidar-record": {"pano_id": "pano-one"}, "recorded-pose": {"pano_id": "pano-two."},
                      "other-dataset": {"pano_id": "unused"}}
            expected = {"sat/" + location + ".png" for location in LOCATIONS}
            expected.update({"streetview/panos/pano-one.jpg", "streetview/panos/pano-two..jpg"})
            self.assertEqual(required_assets(root, frames), expected)
            frames["lidar-record"]["pano_id"] = "../escape"
            with self.assertRaisesRegex(ValueError, "valid panoramas"):
                required_assets(root, frames)

    def test_available_views_require_real_images_and_usable_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "real.jpg"
            image.write_bytes(b"fixture image")
            info = {"streetview": {name: {"available": False} for name in CAMERAS},
                    "satellite": {"available": True, "data_path": str(image), "pix2ego": np.eye(3)}}
            info["streetview"]["CAM_FRONT"] = {"available": True, "data_path": str(image),
                                                "K": np.eye(3), "extrinsic": np.eye(4)}
            before = copy.deepcopy(info)
            coverage = audit_geographic_infos([info], root)
            self.assertEqual(coverage, {"samples": 1, "streetview_cameras": 1,
                                       "missing_streetview_cameras": 5, "satellite_samples": 1})
            # Missing imagery stays unavailable; it must not be filled with a different camera or frame.
            self.assertEqual(info["streetview"]["CAM_BACK"], before["streetview"]["CAM_BACK"])
            for key, bad in (("K", np.zeros((3, 3))), ("extrinsic", np.full((4, 4), np.nan))):
                altered = copy.deepcopy(info)
                altered["streetview"]["CAM_FRONT"][key] = bad
                with self.assertRaisesRegex(ValueError, "missing or singular"):
                    audit_geographic_infos([altered], root)
            del info["streetview"]["CAM_FRONT"]["K"]
            with self.assertRaisesRegex(ValueError, "missing or singular"):
                audit_geographic_infos([info], root)

    def test_view_must_not_escape_geography_or_hide_missing_camera(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "prepared"
            root.mkdir()
            outside = Path(directory) / "outside.jpg"
            outside.write_bytes(b"outside image")
            (root / "linked.jpg").symlink_to(outside)
            info = {"streetview": {name: {"available": False} for name in CAMERAS},
                    "satellite": {"available": True, "data_path": str(root / "linked.jpg"), "pix2ego": np.eye(3)}}
            with self.assertRaisesRegex(ValueError, "outside"):
                audit_geographic_infos([info], root)
            info["satellite"] = {"available": False}
            info["streetview"]["CAM_FRONT"]["available"] = 0
            with self.assertRaisesRegex(ValueError, "explicit"):
                audit_geographic_infos([info], root)
            del info["streetview"]["CAM_FRONT"]
            with self.assertRaisesRegex(ValueError, "all six"):
                audit_geographic_infos([info], root)

    def test_asset_paths_are_relative_and_canonical(self):
        self.assertEqual(str(safe_asset("sat/boston-seaport.png")), "sat/boston-seaport.png")
        for name in ("", ".", "../outside", "/etc/passwd", "sat/../outside", "sat//image.png", "sat\\image.png"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_asset(name)


if __name__ == "__main__":
    unittest.main()

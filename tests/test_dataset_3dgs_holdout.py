"""Regression checks for the original 3DGS camera and render-file handoff."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_3dgs_holdout import prepare_3dgs_holdout, import_3dgs_renders
from study_data import View
from study_neural import digest, export_neural


def export_fixture(root):
    views = []
    for index, capture in enumerate((1, 0, 3, 2)):
        height, width = 28 + index, 35 + index
        depth = np.ones((height, width), dtype=np.float32)
        pixels = np.full((height, width, 3), (7 + index, 23, 100), dtype=np.uint8)
        mask = np.ones((height, width), dtype=bool)
        pose = np.eye(4)
        pose[0, 3] = index * .02
        pose[:3, :3] = Rotation.from_euler("y", index * 5, degrees=True).as_matrix()
        K = np.array([[60., 0., 12.7], [0., 57., 9.1], [0., 0., 1.]])
        views.append(View(f"cam/{capture}", "cam", capture, pixels, depth, mask, K, pose, {}, None))
    root.mkdir()
    export_neural(views, {}, root)
    return root / "neural-manifest.json", views


class Dataset3dgsHoldoutTests(unittest.TestCase):
    def test_training_seed_and_centered_heldout_cameras_without_reference_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export, views = export_fixture(root / "export")
            manifest = json.loads(export.read_text())
            # The original reader sorts by name, independent of manifest row order.
            manifest["frames"].reverse()
            export.write_text(json.dumps(manifest))
            for frame in manifest["frames"]:
                if frame["split"] == "test":
                    for key in ("file_path", "colmap_file_path", "depth_file_path", "mask_path"):
                        (export.parent / frame[key]).unlink()
            result = root / "plan"
            result.mkdir()
            metrics, _, _ = prepare_3dgs_holdout({"export_manifest": export}, result)
            scene = result / metrics["scene_directory"]
            plan = json.loads((result / metrics["render_plan"]).read_text())
            self.assertEqual(plan["training_capture_ids"], [1, 3])
            self.assertEqual(plan["heldout_capture_ids"], [0, 2])
            self.assertEqual(plan["export_manifest_sha256"], digest(export))
            self.assertIn("<PLAN_DIRECTORY>/heldout-scene", plan["render_command"])
            self.assertIn(str(scene), metrics["render_command"])
            self.assertEqual([row["camera_name"] for row in plan["views"]], ["000001.png", "000003.png"])
            self.assertEqual([row["original_render_file"] for row in plan["views"]], ["00000.png", "00001.png"])
            self.assertEqual(sorted(path.name for path in (scene / "images").iterdir()), ["000001.png", "000003.png"])
            for row in plan["views"]:
                placeholder = cv2.imread(str(scene / "images" / row["camera_name"]))
                self.assertEqual(placeholder.shape, (row["height"], row["width"], 3))
                self.assertFalse(np.any(placeholder))
            camera = (scene / "sparse/0/cameras.txt").read_text().splitlines()[0].split()
            self.assertEqual(camera[:4], ["1", "PINHOLE", "36", "29"])
            self.assertEqual([float(value) for value in camera[4:]], [60., 57., 18., 14.5])
            extrinsics = (scene / "sparse/0/images.txt").read_text().splitlines()[0].split()
            w, x, y, z, tx, ty, tz = [float(value) for value in extrinsics[1:8]]
            expected = np.linalg.inv(views[1].world_camera)
            np.testing.assert_allclose(Rotation.from_quat([x, y, z, w]).as_matrix(), expected[:3, :3], atol=1e-10)
            np.testing.assert_allclose([tx, ty, tz], expected[:3, 3], atol=1e-10)
            self.assertEqual(plan["seed_pointcloud_sha256"], digest(scene / "sparse/0/points3D.ply"))

    def test_import_hashes_only_mapped_pngs_and_scores_missing_view_after_relocation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export, _ = export_fixture(root / "export")
            plan_folder, supplied, result = (root / name for name in ("plan", "renders", "results"))
            for folder in (plan_folder, supplied, result):
                folder.mkdir()
            prepared, _, _ = prepare_3dgs_holdout({"export_manifest": export}, plan_folder)
            moved = export.parent.rename(root / "moved")
            source = supplied / "00000.png"
            shutil.copyfile(moved / "gs_images/000001.png", source)
            shutil.copyfile(source, supplied / "99999.png")
            np.save(supplied / "00000-depth.npy", np.ones((29, 36)))
            options = {"render_plan": plan_folder / prepared["render_plan"], "render_directory": supplied,
                       "export_manifest": moved / export.name}
            metrics, _, _ = import_3dgs_renders(options, result)
            evaluation = metrics["evaluation"]
            self.assertEqual(metrics["status"], "incomplete")
            self.assertEqual((metrics["imported_renders"], metrics["missing_renders"]), (1, 1))
            self.assertEqual(evaluation["render_grid"], "centered_colmap")
            measured, missing = evaluation["views"]
            self.assertTrue(measured["exact_rgb_match"])
            self.assertEqual(measured["original_render_sha256"], digest(source))
            self.assertEqual(measured["render_sha256"], digest(source))
            self.assertEqual(missing["status"], "missing")
            self.assertEqual(missing["original_render_file"], "00001.png")
            self.assertEqual(evaluation["depth_provided"], 0)
            self.assertEqual(sorted(path.name for path in Path(evaluation["render_directory"]).iterdir()), ["000001.png"])

            plan = json.loads(Path(options["render_plan"]).read_text())
            plan["views"][0]["canonical_file"] = "000003.png"
            Path(options["render_plan"]).write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "plan file changed"):
                import_3dgs_renders({**options, "render_plan_sha256": prepared["render_plan_sha256"]}, result)
            with self.assertRaisesRegex(ValueError, "camera sequence"):
                import_3dgs_renders(options, result)

    def test_rejects_legacy_calibration_and_tampered_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            export, _ = export_fixture(root / "export")
            output = root / "plan"
            output.mkdir()
            original = export.read_bytes()
            legacy = json.loads(original)
            del legacy["colmap_raster_pixel_convention"]
            export.write_text(json.dumps(legacy))
            with self.assertRaisesRegex(ValueError, "fresh neural export"):
                prepare_3dgs_holdout({"export_manifest": export}, output)
            export.write_bytes(original)
            (export.parent / "sparse/0/points3D.ply").write_bytes(b"edited seed")
            with self.assertRaisesRegex(ValueError, "seed PLY"):
                prepare_3dgs_holdout({"export_manifest": export}, output)
            self.assertFalse(list(output.iterdir()))


if __name__ == "__main__":
    unittest.main()

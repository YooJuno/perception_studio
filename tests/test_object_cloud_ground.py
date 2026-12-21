from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.object_cloud_ground import classify_ground, read_ground_mask, remove_ground_from_crop


class ObjectCloudGroundTests(unittest.TestCase):
    def test_linefit_launches_without_tracking_options(self):
        token = "a" * 32
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "perception_studio"
            runner.touch()
            frames = {token: dict(frame=token, scene="scene-0061", timestamp_ns=100,
                                  dataset="nuscenes", timestamp_domain="nuscenes_unix",
                                  detector_from_lidar=np.eye(4).tolist(), lidar=str(root / "scan.bin"))}
            with patch("benchmark_perception.subprocess.Popen") as launch:
                launch.return_value.__enter__.return_value.stdout = iter(())
                launch.return_value.__enter__.return_value.wait.return_value = 0
                result = classify_ground(frames, runner, root)
            command = launch.call_args.args[0]
            self.assertEqual(command[-2:], ["--ground", "linefit"])
            self.assertNotIn("--track", command)
            self.assertEqual(result, root / "object-ground" / "masks")

    def test_only_classified_ground_in_the_object_floor_band_is_removed(self):
        indices = np.array([5, 2, 7, 4, 1])
        ground_mask = np.zeros(8, dtype=np.uint8)
        ground_mask[indices] = [1, 0, 2, 1, 1]
        local = np.array([
            [.2, .1, -.86, .5],
            [.2, .2, -.99, .6],
            [.2, .3, -.98, .7],
            [.2, .4, -.84, .8],
            [.2, .5, .00, .9],
        ])

        points, source_indices, removed = remove_ground_from_crop(local, indices, ground_mask, 2.)

        self.assertEqual(removed, 1)
        np.testing.assert_array_equal(points, local[1:])
        np.testing.assert_array_equal(source_indices, indices[1:])

    def test_crop_is_preserved_if_removing_ground_would_empty_it(self):
        local = np.array([[.2, .1, -.90, .5], [.2, .2, -.95, .7]])
        indices = np.array([3, 1])
        ground_mask = np.array([0, 1, 0, 1], dtype=np.uint8)

        points, source_indices, removed = remove_ground_from_crop(local, indices, ground_mask, 2.)

        self.assertEqual(removed, 0)
        np.testing.assert_array_equal(points, local)
        np.testing.assert_array_equal(source_indices, indices)

    def test_native_mask_requires_one_supported_code_per_raw_point(self):
        token = "a" * 32
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / f"{token}.bin"
            path.write_bytes(bytes([0, 1, 2]))

            mask_path, mask = read_ground_mask(root, token, 3)

            self.assertEqual(mask_path, path)
            np.testing.assert_array_equal(mask, np.array([0, 1, 2], dtype=np.uint8))
            for data in (bytes([0, 1]), bytes([0, 1, 2, 0]), bytes([0, 1, 3])):
                with self.subTest(data=data):
                    path.write_bytes(data)
                    with self.assertRaisesRegex(ValueError, "Invalid ground mask"):
                        read_ground_mask(root, token, 3)

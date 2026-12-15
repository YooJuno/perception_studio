import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from tools import kitti_odometry as odometry


class OdometryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cache = self.root / "kitti-odometry-index"
        self.cache.mkdir()
        prefix = "dataset/sequences/06/"
        self.tail = self.cache / "velodyne.tail"
        with ZipFile(self.tail, "w") as z:
            for i in range(2):
                z.writestr(prefix + f"velodyne/{i:06d}.bin", bytes([i]) * 32)
            z.writestr("pad", bytes(600))
        with ZipFile(self.cache / "calib.zip", "w") as z:
            z.writestr(prefix + "times.txt", "0\n0.1\n")
            z.writestr(prefix + "calib.txt", "Tr: 0 -1 0 0 1 0 0 0 0 0 1 0\n")
        with ZipFile(self.cache / "poses.zip", "w") as z:
            z.writestr("dataset/poses/06.txt", "1 0 0 0 0 1 0 0 0 0 1 0\n1 0 0 0 0 1 0 5 0 0 1 0\n")
        self.data = self.tail.read_bytes()
        self.enterContext(patch.dict(odometry.SEQUENCES, {"06": 2}))
        self.enterContext(patch.object(odometry, "TAIL", len(self.data)))
        self.enterContext(patch.object(odometry, "TOTAL", len(self.data)))
        self.enterContext(patch.object(odometry, "metadata"))
        self.real_fetch = odometry.fetch
        self.fetch = self.enterContext(
            patch.object(
                odometry,
                "fetch",
                side_effect=lambda url, size, ctx, offset: self.data[offset : offset + size],
            )
        )

    def test_conversion_and_repair_only_damaged_files(self):
        path = odometry.install(self.root, "06")
        records = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual([r["timestamp_ns"] for r in records], [0, 100_000_000])
        np.testing.assert_allclose(np.array(records[1]["world_from_lidar"])[:3, 3], [5, 0, 0], atol=1e-10)
        self.fetch.reset_mock()
        odometry.install(self.root, "06")
        self.fetch.assert_not_called()
        second = Path(records[1]["lidar"])
        second.write_bytes(b"x" * 32)
        odometry.install(self.root, "06")
        self.assertEqual(second.read_bytes(), bytes([1]) * 32)
        self.assertEqual(self.fetch.call_count, 1)
        self.assertGreater(self.fetch.call_args.args[-1], 0)
        path.write_text("unrelated")
        with self.assertRaisesRegex(ValueError, "different recording"):
            odometry.install(self.root, "06")
        self.assertEqual(path.read_text(), "unrelated")

    def test_corruption_does_not_publish_recording(self):
        self.fetch.side_effect = lambda *args: self.data.replace(bytes([1]) * 32, b"x" * 32)
        with self.assertRaisesRegex(ValueError, "CRC"):
            odometry.install(self.root, "06")
        self.assertFalse((self.root / "prepared-odometry-06/frames.jsonl").exists())
        entry = odometry.members(self.tail, "06")[0]
        with self.assertRaisesRegex(ValueError, "name"):
            odometry.extract(self.data.replace(b"000000.bin", b"000010.bin"), 0, entry)
        with self.assertRaisesRegex(ValueError, "index"):
            odometry.members(self.tail, "00")

    def test_reject_reflection_and_wrong_ranges(self):
        with self.assertRaisesRegex(ValueError, "rotation"):
            odometry.matrix(np.diag([-1, 1, 1, 1])[:3])
        with patch.object(odometry, "urlopen") as open_url:
            response = open_url.return_value.__enter__.return_value
            response.status = 200
            with self.assertRaisesRegex(ValueError, "archive range"):
                self.real_fetch(odometry.VELODYNE, 30, None, 42)

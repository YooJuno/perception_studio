import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from modules.vision.tests.surround_fixture import make_fixture, save_fixture
from tools.parking_avm_alignment import analyze, overlap_crop, scan_sequence, texture_matches


class AvmAlignmentTests(unittest.TestCase):
    def test_overlap_is_geometric_even_when_both_images_are_black(self):
        a = SimpleNamespace(x=0, y=0, w=10, h=12, valid=np.ones((12, 10), np.uint8), name="a")
        b = SimpleNamespace(x=6, y=2, w=10, h=12, valid=np.ones((12, 10), np.uint8), name="b")
        views = {name: np.zeros((12, 10, 3), np.uint8) for name in ("a", "b")}
        crop, mask, left, right = overlap_crop(a, b, views)
        self.assertEqual(crop, [6, 2, 4, 10])
        self.assertEqual(np.count_nonzero(mask), 40)
        self.assertFalse(left.any() or right.any())
        b.x = 12
        self.assertIsNone(overlap_crop(a, b, views))

    def test_sift_reports_known_pixel_translation_inside_shared_mask(self):
        rng = np.random.default_rng(919)
        first = cv2.GaussianBlur(rng.integers(0, 256, (192, 256, 3), np.uint8), (5, 5), 0)
        second = cv2.warpAffine(first, np.float32([[1, 0, 5], [0, 1, -3]]), (256, 192))
        shared = np.zeros(first.shape[:2], dtype=bool)
        shared[25:-25, 25:-25] = True
        matches = texture_matches(first, second, shared)
        self.assertGreater(len(matches), 8)
        offsets = [np.subtract(row["second"], row["first"]) for row in matches]
        np.testing.assert_allclose(np.median(offsets, axis=0), [5, -3], atol=.1)
        self.assertTrue(all(shared[int(y), int(x)] for row in matches for x,y in (row["first"],row["second"])))
        self.assertEqual(texture_matches(first, second, np.zeros_like(shared)), [])

    def test_local_frame_reuses_the_supplied_capture_clock_and_handles_no_matches(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "clip"
            fixture = make_fixture(source, frames=2)
            analyze(root, root / "result", local=source / "surround.json", frame=1)
            report = json.loads((root / "result/report.json").read_bytes())
            self.assertEqual(report["frame"], 1)
            self.assertEqual(report["frame_count"], 2)
            self.assertEqual(report["recording"], "local")
            self.assertEqual(report["camera_timestamps_ns"], fixture["frames"][1]["timestamps_ns"])
            self.assertEqual(report["pairs"][0]["exposure_gap_ms"], .0002)
            self.assertGreater(report["pairs"][0]["pixels"], 0)
            self.assertTrue(all(not pair["matches"] and "median_px" not in pair for pair in report["pairs"]))
            fixture["frames"][1]["timestamps_ns"]["left"] += 2000
            save_fixture(source, fixture)
            with self.assertRaisesRegex(ValueError, "max_skew_ns"):
                analyze(root, root / "rejected", local=source / "surround.json")
            self.assertFalse((root / "rejected").exists())

    def test_frame_digest_changes_when_an_image_changes_without_manifest_edit(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "capture"
            make_fixture(source)
            manifest = source / "surround.json"
            analyze(root, root / "first", local=manifest)
            pixels = np.full((48, 64, 3), 37, np.uint8)
            ok, png = cv2.imencode(".png", pixels)
            self.assertTrue(ok)
            (source / "front-0.png").write_bytes(png.tobytes())
            analyze(root, root / "updated", local=manifest)
            first = json.loads((root / "first/report.json").read_bytes())
            updated = json.loads((root / "updated/report.json").read_bytes())
            self.assertEqual(first["input_digest"], updated["input_digest"])
            self.assertNotEqual(first["frame_source_sha256"], updated["frame_source_sha256"])

    def test_sequence_stride_preserves_gaps_and_links_to_the_detail_frame(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "clip"
            data = make_fixture(source, frames=5)
            (source / data["frames"][2]["images"]["left"]).write_bytes(b"undecodable")
            manifest = source / "surround.json"
            output = root / "scan"
            scan_sequence(manifest, output, 0, 4, 2)
            report = json.loads((output / "report.json").read_bytes())
            self.assertEqual([r["frame"] for r in report["frames"]], [0, 2, 4])
            self.assertEqual(report["frames"][1]["pairs"], [None] * 4)
            self.assertTrue(report["frames"][1]["error"])
            self.assertNotIn("median_px", report["frames"][2]["pairs"][0])
            self.assertEqual(report["frames"][2]["pairs"][0]["matches"], 0)
            self.assertEqual(list(output.iterdir()), [output / "report.json"])
            analyze(root, root / "detail", local=manifest, frame=4)
            detail = json.loads((root / "detail/report.json").read_bytes())
            self.assertEqual(detail["frame_source_sha256"], report["frames"][2]["frame_source_sha256"])
            with self.assertRaisesRegex(ValueError, "changed"):
                scan_sequence(manifest, root / "wrong", 0, 4, 2, expected="old")
            self.assertFalse((root / "wrong").exists())

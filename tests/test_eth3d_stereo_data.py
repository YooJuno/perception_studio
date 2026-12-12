"""Exercise ETH3D pinning, rectified geometry and official pixel metrics."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from eth3d_stereo_data import IMAGE_ARCHIVE, archive_members, read_calibration, read_disparity, score_disparity


class Eth3dStereoDataTests(unittest.TestCase):
    def test_unverified_archive_is_rejected_before_extracting(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / IMAGE_ARCHIVE).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "does not match the pinned ETH3D archive"):
                archive_members(folder, IMAGE_ARCHIVE, "delivery_area_1l", ("im0.png",))

    def test_rectified_intrinsics_and_baseline_are_read_on_the_original_grid(self):
        line = b"[541.764 0 553.869; 0 541.764 232.396; 0 0 1]"
        calibration = b"cam0=" + line + b"\ncam1=" + line + b"\ndoffs=0\nbaseline=59.9101\nwidth=942\nheight=489\n"
        k, baseline, shape = read_calibration(calibration)
        np.testing.assert_array_equal(k[2], [0, 0, 1])
        self.assertEqual(shape, (489, 942))
        self.assertAlmostEqual(baseline, .0599101)
        with self.assertRaisesRegex(ValueError, "zero disparity offset"):
            read_calibration(calibration.replace(b"doffs=0", b"doffs=.5"))

    def test_pfm_rows_are_restored_in_both_byte_orders(self):
        expected = np.array([[1, 2, np.inf], [5, 6, 7]], dtype=np.float32)
        for dtype, scale in (("<f4", b"-1"), (">f4", b"1")):
            raw = b"Pf\n3 2\n" + scale + b"\n" + np.flipud(expected).astype(dtype).tobytes()
            np.testing.assert_array_equal(read_disparity(raw, expected.shape), expected)
            with self.assertRaisesRegex(ValueError, "does not match the original image grid"):
                read_disparity(raw[:-1], expected.shape)

    def test_bad_one_uses_strict_threshold_and_official_populations(self):
        reference = np.array([[2., 2., 2., np.inf]])
        prediction = np.array([[3., 3.01, np.nan, 100.]])
        mask = np.array([[True, True, False, False]])
        result = score_disparity(prediction, reference, mask)
        observed, all_gt = result["nonoccluded_gt"], result["all_gt"]
        self.assertEqual((observed["pixels"], observed["coverage"]), (2, 1.))
        self.assertEqual(observed["bad_1_percent"], 50.)
        self.assertAlmostEqual(observed["mae_px"], 1.005)
        self.assertEqual((all_gt["pixels"], all_gt["valid_predictions"]), (3, 2))
        self.assertAlmostEqual(all_gt["bad_1_percent"], 200 / 3)
        with self.assertRaisesRegex(ValueError, "Boolean mask"):
            score_disparity(prediction, reference, np.array([[255, 255, 128, 0]], dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()

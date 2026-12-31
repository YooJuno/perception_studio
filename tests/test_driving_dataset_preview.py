from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import driving_dataset_preview as preview


class DatasetPreviewTest(unittest.TestCase):
    def test_short_recordings_do_not_repeat_frames_to_fill_three_seconds(self):
        self.assertEqual(preview.indices(1, 10), [0])
        self.assertEqual(preview.indices(6, 10), list(range(6)))
        selected = preview.indices(620, 10)
        self.assertEqual(len(set(selected)), 10)
        self.assertEqual((selected[0], selected[-1]), (0, 29))

    def test_size_and_digest_are_checked_before_publishing(self):
        for size, digest in [(3, None), (4, "bad")]:
            with patch.object(preview, "urlopen", return_value=BytesIO(b"test")):
                with self.assertRaises(ValueError):
                    preview.get("https://example.com/sample", size, digest)
        with patch.object(preview, "urlopen") as request:
            with self.assertRaises(ValueError):
                preview.lidar(None, {"scans": [{"size": preview.LIMIT + 1}]})
            request.assert_not_called()

    def test_six_column_scans_become_finite_xyzi(self):
        data = np.array([[1, 2, 3, 4, 5, 6], [0, 0, np.nan, 1, 2, 3]], "<f4").tobytes()
        asset = dict(url="https://boreas.s3.us-west-2.amazonaws.com/sample.bin", time=0.,
                     size=len(data), sha256=sha256(data).hexdigest(), columns=6)
        with TemporaryDirectory() as tmp, patch.object(preview, "urlopen", return_value=BytesIO(data)):
            self.assertEqual(preview.lidar(Path(tmp), {"scans": [asset]}), [0.])
            np.testing.assert_equal(np.fromfile(Path(tmp) / "0.bin", "<f4"), [1, 2, 3, 4])

    def test_pairs_respect_time_window_sync_and_total_transfer_budget(self):
        scans = {i: ("cloud", 8_000_000) for i in (0, 100000, 200000, 300000, 2900000, 3000000)}
        images = {i: ("image", 1_000_000) for i in scans if i != 100000}
        data = np.ones((1, 6), "<f4").tobytes()
        with patch.object(preview, "listing", side_effect=[scans, images]), \
                patch.object(preview, "get", return_value=data) as fetch, \
                patch.object(preview, "write_frame") as write:
            times = preview.paired_sample(None, "boreas", None)
            self.assertEqual(times, [0., .3, 2.9])
            self.assertEqual(write.call_count, 3)
            self.assertLessEqual(sum(c.args[1] for c in fetch.call_args_list), preview.LIMIT)

    def test_independent_stills_are_not_joined_into_a_video(self):
        with patch.object(preview, "get") as fetch, patch.object(preview, "write_frame") as write:
            self.assertEqual(preview.prepare(None, {"source": "camera-camvid_samples"}, None), [0.])
            fetch.assert_called_once()
            write.assert_called_once()

    def test_whole_recording_does_not_trigger_an_implicit_download(self):
        with patch.object(preview, "urlopen") as request:
            with self.assertRaisesRegex(ValueError, "after download"):
                preview.prepare(None, {"source": "nuscenes"}, None)
            request.assert_not_called()

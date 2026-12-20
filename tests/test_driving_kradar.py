import copy
import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np

from tools import kradar_recording as kradar
from tools.driving_road import crosscheck_front_pair


class KoreanStereoTest(unittest.TestCase):
    def test_time_is_one_annotation_stamp_without_float_rounding(self):
        header = "* idx(tesseract_os2-64_cam-front_os1-128_cam-lrr)=5_003_012_9_10, timestamp=1643184735.987141257"
        self.assertEqual(kradar.keyframe(header), ("003", "012", 1643184735987141257))
        with self.assertRaises(ValueError):
            kradar.keyframe(header.replace("003", "../3"))

    def test_reject_replaced_asset_or_wrong_scan_format(self):
        with patch.object(kradar, "urlopen", return_value=BytesIO(b"x"*360)):
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                kradar.download("cam_calib/common/cam_front0.yml")
        with self.assertRaisesRegex(ValueError, "Ouster"):
            kradar.scan(b"FIELDS x y z intensity\nPOINTS 131072\nDATA binary\n")

    def test_rectification_preserves_the_source_mount_convention(self):
        params = dict(fx=580, fy=582, px=640, py=360, img_size_w=1280, img_size_h=720,
                      roll_ldr2cam=90, pitch_ldr2cam=0, yaw_ldr2cam=90,
                      x_ldr2cam=.1, y_ldr2cam=-.3, z_ldr2cam=.2, k1=0, k2=0, k3=0, k4=0, k5=0)
        config = "\n".join(f"{k}: {v}" for k, v in params.items()).encode()
        pixels = np.zeros((720, 1280, 3), np.uint8)
        image, k, mount = kradar.rectify(pixels, config)
        self.assertEqual(image.shape, pixels.shape)
        self.assertTrue(np.isfinite(k).all())
        np.testing.assert_allclose(mount @ [10., 2., 1., 1.], [-1.9, -1.3, 10.2, 1.], atol=1.e-7)
        with self.assertRaises(ValueError):
            kradar.rectify(pixels[:100], config)

    def test_stereo_requires_geometry_and_exact_text_in_both_eyes(self):
        cameras = [dict(camera_id=side, K=np.eye(3), T_camera_source=np.eye(4)) for side in ("left", "right")]
        hit = dict(kind="sign", bounds=[30, 40, 90, 80], words=["대전", "회덕분기점", "대구"])
        left = dict(available=True, camera="left", objects=[hit])
        right = dict(available=True, camera="right",
                     objects=[dict(kind="sign", bounds=[28, 39, 88, 82], words=["대전", "회덕분기정"])])
        for bad in (dict(right, camera="left"), dict(right, available=False), dict(right, objects=right["objects"]*2),
                    dict(right, objects=[dict(hit, bounds=[130, 40, 190, 80])])):
            crosscheck_front_pair(left, bad, cameras)
            self.assertNotIn("paired_text", hit)
        ambiguous = copy.deepcopy(left)
        ambiguous["objects"].append(copy.deepcopy(hit))
        crosscheck_front_pair(ambiguous, right, cameras)
        self.assertTrue(all("paired_text" not in o for o in ambiguous["objects"]))
        crosscheck_front_pair(left, right, cameras)
        self.assertEqual(hit["paired_text"], ["대전"])
        self.assertEqual(hit["paired_camera"], "right")
        self.assertNotIn("range_m", hit)
        self.assertNotIn("link", hit)

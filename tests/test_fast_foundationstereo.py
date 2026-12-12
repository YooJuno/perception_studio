"""Metric conversion on the exact left disparity grid."""

from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_fast_foundationstereo import metric_depth


class FastFoundationStereoDepthTests(unittest.TestCase):
    def test_optical_z_units_and_invalid_disparity(self):
        intrinsics = np.array([[400., 0., 12.], [0., 400., 10.], [0., 0., 1.]])
        disparity = np.array([[50., 20., 0., -.2, np.inf, np.nan, .4, 2200.]], dtype=np.float32)
        predicted = metric_depth(disparity, intrinsics, .5)
        np.testing.assert_allclose(predicted[0, :2], [4., 10.])
        self.assertTrue(np.isnan(predicted[0, 2:]).all())

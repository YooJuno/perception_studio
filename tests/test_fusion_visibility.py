import json
import unittest
from dataclasses import asdict

import numpy as np

from tools.fusion_tracker import transform_box
from tools.fusion_visibility import RaySupport, SweepVisibility


def cuboid(x):
    return dict(center=[x, 0., 0.], orientation_xyzw=[0., 0., 0., 1.],
                size=[4., 2., 2.], class_name="car")


class VisibilityTests(unittest.TestCase):
    def test_intersecting_beams_are_classified_from_the_first_return(self):
        cloud = [[3., 0., 0.], [8., .2, 0.], [12.1, -.2, 0.], [17., 0., .2],
                 [13., 0., 1.4], [14., 1.25, 0.], [0., 0., 0.], [-14., 0., 0.]]
        result = SweepVisibility(cloud, np.eye(4)).check(cuboid(10.))
        self.assertEqual(result, RaySupport(surface=2, blocked=1, through=1))
        json.dumps(asdict(result))

    def test_rotated_moving_sensor_and_rear_seam(self):
        pose = np.array([[0., -1., 0., 41.], [1., 0., 0., 7.], [0., 0., 1., -1.5], [0., 0., 0., 1.]])
        cloud = [[-3., 0., 0.], [-8., -.2, 0.], [-14., .2, 0.], [-19., 0., 0.], [0., 35., 0.]]
        observed = SweepVisibility(cloud, pose).check(transform_box(cuboid(-10.), pose))
        self.assertEqual(observed, RaySupport(surface=1, blocked=1, through=2))

    def test_no_evidence_inside_the_sensor_or_outside_the_sweep(self):
        scan = SweepVisibility([[7., 0., 0.], [9., 0., 0.]], np.eye(4))
        self.assertEqual(scan.check(cuboid(0.)), RaySupport())
        self.assertEqual(scan.check(cuboid(-15.)), RaySupport())
        self.assertEqual(SweepVisibility(np.empty((0, 3)), np.eye(4)).check(cuboid(10.)), RaySupport())
        with self.assertRaisesRegex(ValueError, "finite"):
            SweepVisibility([[np.nan, 0., 0.]], np.eye(4))

    def test_shared_surfaces_require_the_same_return(self):
        first = cuboid(10.)
        shifted = dict(first, center=[10., 1., 0.])
        scan = SweepVisibility([[9., -.1, 0.], [9., .9, 0.]], np.eye(4))
        self.assertEqual(scan.check(first).surface, 1)
        self.assertEqual(scan.check(shifted).surface, 1)
        self.assertEqual(scan.shared_surface_returns(first, shifted), 0)
        self.assertEqual(scan.shared_surface_returns(first, first), 1)

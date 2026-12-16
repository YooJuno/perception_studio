import unittest

import numpy as np

from tools.occtrack360_sensors import project_fisheye


class OccTrack360SensorTest(unittest.TestCase):
    def test_mei_front_branch_and_horizon_projection(self):
        calibration = dict(mirror_parameters={"xi":2.},distortion_parameters={"k1":0.,"k2":0.,"p1":0.,"p2":0.},
                           projection_parameters={"gamma1":100.,"gamma2":100.,"u0":50.,"v0":40.})
        points = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,-1.],[0.,0.,0.]])
        projected, depth, valid = project_fisheye(points,calibration)
        np.testing.assert_array_equal(valid,[True,True,True,False,False])
        np.testing.assert_allclose(projected[valid],[[50.,40.],[100.,40.],[50.,90.]])
        np.testing.assert_array_equal(depth,[1.,1.,1.,1.,0.])

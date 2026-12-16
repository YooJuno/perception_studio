from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import occtrack360_sensors as sensors


class OccTrack360SensorTest(unittest.TestCase):
    def test_focus_bounds_include_a_single_projected_pixel(self):
        np.testing.assert_allclose(sensors.normalized_bounds(np.array([[9,19]]),10,20),[.9,.95,1.,1.])
        self.assertIsNone(sensors.normalized_bounds(np.empty((0,2)),10,20))

    def test_mei_front_branch_and_horizon_projection(self):
        calibration = dict(mirror_parameters={"xi":2.},distortion_parameters={"k1":0.,"k2":0.,"p1":0.,"p2":0.},
                           projection_parameters={"gamma1":100.,"gamma2":100.,"u0":50.,"v0":40.})
        points = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,-1.],[0.,0.,0.]])
        projected, depth, valid = sensors.project_fisheye(points,calibration)
        np.testing.assert_array_equal(valid,[True,True,True,False,False])
        np.testing.assert_allclose(projected[valid],[[50.,40.],[100.,40.],[50.,90.]])
        np.testing.assert_array_equal(depth,[1.,1.,1.,1.,0.])

    def test_camera_visibility_does_not_discard_returns_in_labelled_voxels(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            label = root / "label.npz"
            np.savez(label, instances=np.array([[[7]], [[7]]]), semantics=np.array([[[10]], [[10]]]),
                     mask_camera=np.array([[[True]], [[False]]]))
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({"frames":[{"frame":1,"file":label.name,
                                                      "sha256":sha256(label.read_bytes()).hexdigest()}]}))
            points = np.array([[.1,0.,0.],[.3,0.,0.],[.4,0.,0.],[-.1,0.,0.]]) + sensors.ORIGIN
            with patch.object(sensors,"GRID",(2,1,1)):
                cells, observed = sensors.labelled_instance(root / "sensors",1,7,points,catalog)
            np.testing.assert_allclose(cells, np.array([[.1,.1,.1]]) + sensors.ORIGIN)
            np.testing.assert_array_equal(observed,points[:2])

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import parking_avm_alignment
from tools.parking_parkocc import floor_from_lidar, project, read_camera


class ParkOccGroundTests(unittest.TestCase):
    def test_ocam_axes_keep_optical_axis_and_image_order(self):
        camera = dict(size=[300,200], row_col=[100,150], affine=[1,0,0],
                      inverse_polynomial=[25,0], camera_from_lidar=np.eye(4).tolist())
        points = np.array([[4,0,0], [4,-1,0], [4,0,-1], [-4,0,0]], dtype=float)
        col,row,valid = project(points, camera)
        np.testing.assert_allclose(col[:3], [150,175,150])
        np.testing.assert_allclose(row[:3], [100,100,125])
        np.testing.assert_array_equal(valid,[True,True,True,False])

    def test_lidar_floor_rejects_high_obstacles_and_returns_slope(self):
        grid = np.linspace(-7,7,61)
        x,y = np.meshgrid(grid,grid)
        z = -.018 * x + .010 * y - 1.92
        rng = np.random.default_rng(29)
        floor = np.c_[x.ravel(), y.ravel(), z.ravel()+rng.normal(0,.014,x.size), np.zeros(x.size)]
        obstacles = floor[::3].copy()
        obstacles[:,2] += .72
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"pc.bin"
            np.vstack((floor,obstacles)).astype("<f4").tofile(path)
            plane, source = floor_from_lidar(path)
        self.assertEqual(source,"LiDAR plane")
        np.testing.assert_allclose(plane,[-.018,.010,-1.92],atol=.015)

    def test_calibration_rejects_singular_matrix(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            model = base / "model.txt"
            matrix = base / "pose.csv"
            model.write_text("# OCam\n2 -10 1\n2 25 0\n100 150\n1 0 0\n200 300\n")
            np.savetxt(matrix, np.eye(4), delimiter=",")
            camera = read_camera(model,matrix)
            self.assertEqual(camera["size"],[300,200])
            np.savetxt(matrix, np.zeros((4,4)), delimiter=",")
            with self.assertRaisesRegex(ValueError,"camera geometry"):
                read_camera(model,matrix)

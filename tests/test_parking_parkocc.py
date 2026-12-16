from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools import parking_avm_alignment
from tools.parking_parkocc import floor_from_lidar, lidar_points, project, read_camera
from tools.parking_parkocc_grid import elevation_columns
from tools.parking_parkocc_support import GroundSupport, image_foreground_ranges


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
            plane, source = floor_from_lidar(lidar_points(path))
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

    def test_ground_support_requires_floor_returns_and_rejects_foreground(self):
        lidar = np.array([[2.45,-2.95,-1.9], [1.5,-2.0,-1.0], [1.7,-2.2,-.9]])
        support = GroundSupport(lidar, np.array([0.,0.,-1.9]), (100,100), .1)
        camera = SimpleNamespace(map_x=np.full((100,100),22), map_y=np.full((100,100),18),
                                 valid=np.ones((100,100),dtype=bool))
        center = np.array([0.,0.,0.])
        point = (25,20)
        no_foreground = np.full((10,10),np.inf)
        self.assertEqual(support.status(point,camera,center,no_foreground),"supported")
        self.assertEqual(support.status((10,70),camera,center,no_foreground),"no_floor_return")
        foreground = image_foreground_ranges(support.foreground, np.array([22.,23.]), np.array([18.,19.]),
                                              np.array([True,True]), center, (60,60))
        self.assertAlmostEqual(foreground[3,3],np.linalg.norm(support.foreground[0]),places=6)
        self.assertEqual(support.status(point,camera,center,foreground),"foreground_return")

    def test_grid_keeps_a_height_gap_and_excludes_the_vehicle(self):
        xyz = np.array([[2.41,-3.09,-1.98], [2.41,-3.09,-1.38], [0.,0.,-1.8], [11.,0.,-1.3]])
        report = elevation_columns(xyz,np.array([0.,0.,-2.]))
        self.assertEqual(report["resolution_m"],.2)
        self.assertEqual(report["columns"],[[3437,True,[20,620]]])

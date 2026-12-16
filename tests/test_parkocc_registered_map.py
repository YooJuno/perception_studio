import unittest

import numpy as np

from tools.parkocc_registered_map import accumulate, layer_samples, pose_records


class RegisteredMapTests(unittest.TestCase):
    def test_layer_selection_uses_ground_level_instead_of_obstacle_top(self):
        xyz = np.array([[2.0,-3.,-1.9],[2.1,-3.,-.6],[2.2,-3.,.7],[.1,.1,-1.9]])
        ground = np.array([0.,0.,-1.9])
        pose = np.eye(4)
        pose[:3,3] = [4.,-5.,-3.]
        xy, obstacles = layer_samples(xyz,ground,pose,-5.0,-4.8,.2,1.65)
        np.testing.assert_array_equal(obstacles,[False,True])
        np.testing.assert_allclose(xy,[[8.,6.],[8.,6.1]])
        xy, _ = layer_samples(xyz,ground,pose,-3.7,-3.3,.2,1.65)
        self.assertEqual(len(xy),0)

    def test_accumulation_counts_distinct_sweeps_and_keeps_conflicts_unknown(self):
        first = (np.array([[.1,.1],[.1,.1],[.3,.1],[.5,.1]]),np.array([True,True,False,True]))
        second = (np.array([[.3,.1],[.5,.1]]),np.array([True,True]))
        image, origin, evidence = accumulate([first,second],2)
        np.testing.assert_array_equal(np.unique(image),[0,205])
        self.assertEqual(np.count_nonzero(image==0),1)
        self.assertEqual(np.count_nonzero((evidence[0]>0)&(evidence[1]>0)),1)
        self.assertEqual(evidence[1].max(),2)
        np.testing.assert_allclose(origin,[-.2,-.2])

    def test_pose_and_group_capture_time_must_agree(self):
        matrix = np.eye(4).reshape(-1).tolist()
        text = f"25:\n  headstamp: 1716885572.2146108\n  matrix: {matrix}\n".encode()
        poses = pose_records(text,[25],[1716885572214610800])
        np.testing.assert_array_equal(poses[0],np.eye(4))
        with self.assertRaisesRegex(ValueError,"Pose time does not match"):
            pose_records(text,[25],[1716885572214610890])

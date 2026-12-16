import unittest

import numpy as np

from tools.occtrack360_ego_path import sample_path


class OccTrack360EgoPathTest(unittest.TestCase):
    def test_samples_in_anchor_coordinates_and_masks_missing_poses(self):
        captures = np.array([20,21,22,25,26])
        timestamps = np.array([0,100,200,500,600],dtype=np.int64)*1_000_000
        poses = np.tile(np.eye(4),(len(captures),1,1))
        poses[:,:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        poses[:,1,3] = [3,4,5,8,9]
        offsets = np.array([-200,-50,0,75,250,400,600])*1_000_000
        sample = sample_path(timestamps,captures,poses,21,offsets)

        np.testing.assert_array_equal(sample["valid"],[False,True,True,True,False,True,False])
        np.testing.assert_array_equal(sample["source_capture_brackets"],
                                      [[-1,-1],[20,21],[21,21],[21,22],[-1,-1],[25,25],[-1,-1]])
        np.testing.assert_allclose(sample["anchor_from_velodyne"][2],np.eye(4))
        translations = sample["anchor_from_velodyne"][sample["valid"],:3,3]
        np.testing.assert_allclose(translations,[[-.5,0,0],[0,0,0],[.75,0,0],[4,0,0]])
        self.assertTrue(np.isnan(sample["anchor_from_velodyne"][~sample["valid"]]).all())

    def test_interpolates_rotations_on_the_short_arc(self):
        captures = np.array([8,9])
        timestamps = np.array([0,100_000_000],dtype=np.int64)
        poses = np.tile(np.eye(4),(len(captures),1,1))
        poses[1,:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        sample = sample_path(timestamps,captures,poses,8,np.array([50_000_000]))
        vector = sample["anchor_from_velodyne"][0,:3,0]
        np.testing.assert_allclose(vector,[2**-.5,2**-.5,0],atol=1e-12)

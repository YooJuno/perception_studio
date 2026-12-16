import unittest

import numpy as np

from tools.occtrack360_camera_projection import raster_labels
from tools.occtrack360_image_labels import bounds_for_instances


class OccTrack360ImageLabelsTest(unittest.TestCase):
    def test_sparse_labels_respect_depth_and_keep_instance_pixel_bounds(self):
        uv = np.array([[4,4],[5,5],[12,4],[13,5]],dtype=np.int32)
        depth = np.array([5.,6.,2.,3.])
        semantics = np.array([10,50,10,50])
        instances = np.array([7,0,7,0])
        lidar_uv = np.array([[6,5]],dtype=np.int32)
        masks, occluded = raster_labels(uv,depth,semantics,instances,(16,8),lidar_uv,np.array([3.]))
        self.assertEqual(occluded,1)
        self.assertEqual(int(masks["valid"].sum()),1)
        self.assertEqual(int(masks["instance_id"][4,12]),7)
        self.assertFalse(masks["valid"][4,4])
        self.assertEqual(bounds_for_instances(masks),
                         [{"instance_id":7,"semantic_id":10,"xyxy_pixels":[12,4,13,5],"labelled_pixels":1}])

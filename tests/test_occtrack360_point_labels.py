import unittest

import numpy as np

from tools.occtrack360_point_labels import point_labels
from tools.occtrack360_sequence import ORIGIN, RECORD


class OccTrack360PointLabelsTest(unittest.TestCase):
    def test_preserves_the_raw_order_and_assigns_only_matching_voxels(self):
        voxels = np.array([(0,0,0,50,0,1),(1,0,0,10,26,6)],dtype=RECORD)
        points = np.array([[.3,.1,.1],[.1,.1,.1],[.5,.1,.1],[-.1,.1,.1],[np.nan,0.,0.]])+ORIGIN
        semantic,instance,flags,mapped = point_labels(points,voxels)
        np.testing.assert_array_equal(semantic,[10,50,0,0,0])
        np.testing.assert_array_equal(instance,[26,0,0,0,0])
        np.testing.assert_array_equal(flags,[6,1,0,0,0])
        np.testing.assert_array_equal(mapped,[True,True,False,False,False])

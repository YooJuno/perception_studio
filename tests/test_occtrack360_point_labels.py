import unittest

import numpy as np

from tools.occtrack360_label_fusion import confirmed_static_labels, point_labels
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

    def test_adjacent_labels_agree_in_the_world_frame_and_leave_actors_untouched(self):
        points = np.array([[.3,.1,.1],[.3,.7,.1],[.3,1.3,.1],[.3,1.9,.1],[.3,2.5,.1]])+ORIGIN
        current = np.array([(1,4,0,10,26,1),(1,12,0,44,0,1)],dtype=RECORD)
        past = np.array([(2,0,0,50,0,0),(2,3,0,50,0,0),(2,6,0,40,0,0),
                         (2,9,0,10,26,0),(2,12,0,50,0,0)],dtype=RECORD)
        future = np.array([(0,0,0,50,0,0),(0,3,0,50,0,0),(0,6,0,50,0,0),
                           (0,9,0,10,26,0),(0,12,0,50,0,0)],dtype=RECORD)
        poses = [np.eye(4) for _ in range(3)]
        poses[1][0,3], poses[2][0,3] = .2,.4
        direct = point_labels(points,current)[3]
        indices, labels = confirmed_static_labels(points,current,direct,poses[1],[(poses[0],past),(poses[2],future)])
        np.testing.assert_array_equal(indices,[0])
        np.testing.assert_array_equal(labels,[50])

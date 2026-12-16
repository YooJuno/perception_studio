import unittest

import numpy as np

from tools.occtrack360_sequence import RECORD
from tools.occtrack360_static_map import combine_votes, frame_votes


class OccTrack360StaticMapTest(unittest.TestCase):
    def test_votes_register_distinct_frames_and_exclude_actors(self):
        first = np.array([(10,130,12,50,0,0), (10,130,12,50,0,0), (20,130,12,10,7,0)],dtype=RECORD)
        second = np.array([(8,130,12,50,0,0), (18,130,12,10,7,0)],dtype=RECORD)
        world = np.eye(4)
        world[:3,3] = [500.,1000.,20.]
        moved = world.copy()
        moved[0,3] += .4
        start = frame_votes(first,world,world[:3,3])
        next_frame = frame_votes(second,moved,world[:3,3])
        self.assertEqual(len(combine_votes([start])[0]),0)
        points, support = combine_votes([start,next_frame])
        np.testing.assert_allclose(points,[[2.2,.6,.6,50.]])
        np.testing.assert_array_equal(support,[2])

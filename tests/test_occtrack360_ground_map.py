import unittest

import numpy as np

from tools.occtrack360_ground_map import FREE, OCCUPIED, UNKNOWN, build_grid


class OccTrack360GroundMapTest(unittest.TestCase):
    def test_uses_local_road_height_and_preserves_unknown_columns(self):
        cloud = np.array([
            [0.2,.2,0.2,40],
            [0.2,1.4,1.0,50],
            [0.6,.2,5.0,40],
            [0.6,.6,5.4,51],
            [0.6,1.0,7.4,80],
            [1.0,.2,0.2,40],
            [1.0,.2,4.2,40],
            [4.2,.2,5.4,50],
        ], dtype=np.float32)
        image, origin, stats = build_grid(cloud,.4,.2,1.65)
        np.testing.assert_allclose(origin,[0.,0.])
        self.assertEqual(image[-1,0],FREE)
        self.assertEqual(image[-1,1],FREE)
        self.assertEqual(image[-1,2],UNKNOWN)
        self.assertEqual(image[-2,1],OCCUPIED)
        self.assertEqual(image[-3,1],UNKNOWN)
        self.assertEqual(image[-1,-1],UNKNOWN)
        self.assertEqual(stats["ambiguous_ground_columns"],1)

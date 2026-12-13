import unittest

import numpy as np

from tools.occupancy_review import BACKGROUND, COLORS, observed_errors, top_labels
from tools.research_results import OCC_SHAPE


class OccupancyReviewTests(unittest.TestCase):
    def test_errors_count_observed_voxels_without_turning_unknown_space_into_free_space(self):
        gt = np.full(OCC_SHAPE, 17, dtype=np.uint8)
        prediction = gt.copy()
        mask = np.zeros(OCC_SHAPE, dtype=bool)
        gt[0, 0, :5] = [4, 17, 4, 4, 4]
        prediction[0, 0, :5] = [4, 4, 17, 7, 7]
        mask[0, 0, :4] = True
        errors = observed_errors(prediction, gt, mask)
        self.assertEqual({key: int(value.sum()) for key, value in errors.items()},
                         {"correct": 1, "extra": 1, "missed": 1, "wrong_class": 1})
        self.assertFalse(any(value[0, 0, 4] for value in errors.values()))

    def test_top_view_uses_highest_observed_occupied_voxel_and_ego_axes(self):
        cells = np.full(OCC_SHAPE, 17, dtype=np.uint8)
        mask = np.zeros(OCC_SHAPE, dtype=bool)
        cells[0, 1, :3] = [4, 7, 3]
        mask[0, 1, :2] = True
        image = top_labels(cells, mask)
        np.testing.assert_array_equal(image[199, 198], COLORS[7])
        np.testing.assert_array_equal(image[0, 0], BACKGROUND)
        self.assertEqual(np.count_nonzero(np.any(image != BACKGROUND, axis=2)), 1)


if __name__ == "__main__":
    unittest.main()

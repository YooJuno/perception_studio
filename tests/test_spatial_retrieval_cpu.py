import importlib.util
import unittest

import numpy as np

from tools.spatial_retrieval_cpu import bev_pool_cpu, satellite_projection_views


class SatelliteProjectionTests(unittest.TestCase):
    def test_original_producer_matrix_keeps_every_row_at_encoder_boundary(self):
        matrix = np.arange(12, dtype=np.float32).reshape(3, 4)
        views = satellite_projection_views(matrix)
        self.assertEqual(views.shape, (1, 3, 4))
        np.testing.assert_array_equal(views[0], matrix)
        np.testing.assert_array_equal(satellite_projection_views(views), views)
        for invalid in (matrix[0], np.full((3, 4), np.nan), np.zeros((2, 3, 4))):
            with self.assertRaisesRegex(ValueError, "one complete finite"):
                satellite_projection_views(invalid)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("mmdet3d"),
                     "Run in the original MapTR PyTorch and MMDetection3D environment")
class ReferencePoolingTests(unittest.TestCase):
    def test_original_published_bevpool_values_and_gradients(self):
        import torch
        # Literal value/gradient example from the author's mmdet3d/ops/bev_pool_v2/bev_pool.py.
        depth = torch.tensor([.3, .4, .2, .1, .7, .6, .8, .9]).view(1, 1, 2, 2, 2).requires_grad_()
        feat = torch.ones((1, 1, 2, 2, 2)).requires_grad_()
        values = depth.flatten()[[0, 4, 1, 6], None] * feat.reshape(-1, 2)[[0, 0, 1, 2]]
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0], [0, 1, 0, 0]])
        output = bev_pool_cpu(values, coords, 1, 1, 2, 2)
        self.assertEqual(tuple(output.shape), (1, 2, 1, 2, 2))
        torch.testing.assert_allclose(output.flatten(), torch.tensor([1., 1.2, 0., 0., 1., 1.2, 0., 0.]))
        output.sum().backward()
        torch.testing.assert_allclose(depth.grad.flatten(), torch.tensor([2., 2., 0., 0., 2., 0., 2., 0.]))
        torch.testing.assert_allclose(feat.grad.flatten(), torch.tensor([1., 1., .4, .4, .8, .8, 0., 0.]))
        with self.assertRaisesRegex(ValueError, "out of range"):
            bev_pool_cpu(values, coords + 3, 1, 1, 2, 2)


if __name__ == "__main__":
    unittest.main()

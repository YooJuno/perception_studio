import unittest

import numpy as np

from tools.nuscenes_road_labels import CELL_CENTERS, clip_ego_edges, depth_grid, fill_ring, grid_area, project_edges


def rectangle(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


class MapMaskTests(unittest.TestCase):
    def test_cells_at_polygon_centers_and_holes(self):
        mask = np.zeros((320, 320), dtype=np.uint8)
        fill_ring(mask, rectangle(-100, -5, 1.05, 5))
        fill_ring(mask, rectangle(-4, -1, -2, 1))
        x, y = np.meshgrid(CELL_CENTERS, CELL_CENTERS)
        expected = (x < 1.05) & (np.abs(y) < 5) & ~((x > -4) & (x < -2) & (np.abs(y) < 1))
        np.testing.assert_array_equal(mask == 255, expected)

    def test_overlap_fills_holes_and_patch_edges_are_not_boundaries(self):
        class Map:
            areas = [[rectangle(-90, -5, 5, 5), rectangle(-3, -2, -1, 2)], [rectangle(-2, -3, 90, 3)]]
            area_bounds = np.array([[[-90, -5], [5, 5]], [[-2, -3], [90, 3]]])

        mask, boundaries = grid_area(Map(), np.eye(2), np.zeros(2))
        origin_y = np.searchsorted(CELL_CENTERS, 0)
        self.assertEqual(mask[origin_y, np.searchsorted(CELL_CENTERS, -2.5)], 0)
        self.assertEqual(mask[origin_y, np.searchsorted(CELL_CENTERS, -1.5)], 255)
        self.assertFalse(np.any(np.all(np.isclose(np.abs(boundaries[:, :, 0]), 39.875), axis=1)))


class ProjectionTests(unittest.TestCase):
    def test_bev_edges_clip_and_drop_outside_parallel_lines(self):
        lines = np.array([[[-60, 0], [100, 0]], [[41, -8], [41, 8]], [[1, 1], [1, 1]],
                          [[-42, -43], [-41, -42]], [[0, 0], [1, 2]]])
        np.testing.assert_allclose(clip_ego_edges(lines), [[[-40, 0], [40, 0]], [[0, 0], [1, 2]]])

    def test_near_plane_clipping_and_nearer_lidar_hint(self):
        intrinsic = np.array([[64, 0, 32], [0, 64, 32], [0, 0, 1]])
        optical = np.array([[.10, 0, 2], [.12, 0, 2]])
        depth, count = depth_grid(optical, intrinsic, 64, 64)
        edges = np.array([[[-2, 0, -1], [1, 0, 5]], [[0, 0, 5], [.5, 0, 5]],
                          [[0, 0, -1], [1, 0, -2]]])
        projected = project_edges(edges, intrinsic, (64, 64), depth, count)
        self.assertEqual(projected["projected"], [[0, 32, 45, 32]])
        self.assertEqual(projected["depth_occluded"], [[32, 32, 38, 32]])

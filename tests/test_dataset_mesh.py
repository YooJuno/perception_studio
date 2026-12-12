"""Check TSDF topology, metric coordinates and unobserved-space boundaries."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from study_mesh import observed_mesh, write_mesh
from study_pose_metrics import ply_vertices


class DatasetMeshTests(unittest.TestCase):
    def test_sphere_is_closed_oriented_and_uses_metric_scale(self):
        size, origin = .04, np.array([-.64] * 3)
        coordinates = origin + np.indices((33, 33, 33)).transpose(1, 2, 3, 0) * size
        field = np.linalg.norm(coordinates, axis=-1) - .45
        vertices, faces, status = observed_mesh(field, np.ones(field.shape, bool), origin, size)
        self.assertEqual(status, "ready")
        self.assertLess(float(np.max(np.abs(np.linalg.norm(vertices, axis=1) - .45))), .002)
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.assertTrue(np.all(np.sum(normals * triangles.mean(axis=1), axis=1) > 0))
        edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
        _, count = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(count == 2), "A fully observed sphere must be watertight")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mesh.ply"; write_mesh(path, vertices, faces)
            np.testing.assert_allclose(ply_vertices(path), vertices, atol=1e-8)
            self.assertIn(f"element face {len(faces)}", path.read_text())

    def test_unknown_cubes_stay_open_and_do_not_create_a_boundary_wall(self):
        x, y, z = np.indices((7, 7, 7))
        field = z.astype(float) - 3.2
        known = x < 4
        field[~known] = np.nan
        vertices, faces, status = observed_mesh(field, known, np.array([1., 2., 3.]), .01)
        self.assertEqual(status, "ready")
        self.assertGreater(len(faces), 0)
        self.assertLessEqual(vertices[:, 0].max(), 1.03)
        np.testing.assert_allclose(vertices[:, 2], 3.032, atol=1e-12)
        _, _, status = observed_mesh(field, np.zeros(field.shape, bool), [0, 0, 0], .01)
        self.assertEqual(status, "no_fully_observed_surface_cells")

    def test_face_budget_never_returns_a_truncated_mesh_as_complete(self):
        field = np.indices((7, 7, 7))[2].astype(float) - 3.2
        vertices, faces, status = observed_mesh(field, np.ones(field.shape, bool), [0, 0, 0], .01, maximum_faces=8)
        self.assertEqual(status, "face_budget_reached")
        self.assertIsNone(vertices)
        self.assertIsNone(faces)


if __name__ == "__main__":
    unittest.main()

"""Triangulate only fully observed TSDF cells without completing unknown space."""

import numpy as np

from study_progress import checkpoint

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
TETRAHEDRA = ((0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6),
              (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6))


def observed_mesh(field, known, origin, size, maximum_faces=400_000, message="Meshing observed TSDF cells"):
    field, known = np.asarray(field), np.asarray(known, bool)
    origin = np.asarray(origin, float)
    if field.ndim != 3 or known.shape != field.shape or min(field.shape) < 2 or field.size > 3_000_000 or not np.isfinite(field[known]).all():
        raise ValueError("Expected a finite observed TSDF grid")
    if origin.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(size) or size <= 0:
        raise ValueError("Expected a finite metric TSDF origin and voxel size")
    cube_shape = tuple(dimension - 1 for dimension in field.shape)
    observed = np.ones(cube_shape, bool)
    lower, upper = np.full(cube_shape, np.inf), np.full(cube_shape, -np.inf)
    for corner in CORNERS:
        slices = tuple(slice(offset, offset + count) for offset, count in zip(corner, cube_shape))
        observed &= known[slices]
        lower = np.minimum(lower, field[slices]); upper = np.maximum(upper, field[slices])
    bases = np.column_stack(np.nonzero(observed & (lower < 0) & (upper >= 0)))
    triangles, count = [], 0
    for start in range(0, len(bases), 4096):
        checkpoint(message)
        base = bases[start:start + 4096]
        locations = base[:, None, :] + CORNERS
        values = field[tuple(locations.transpose(2, 0, 1))]
        for tetrahedron in TETRAHEDRA:
            corners = CORNERS[list(tetrahedron)]
            scalar = values[:, tetrahedron]
            codes = np.sum((scalar < 0) * [1, 2, 4, 8], axis=1)
            inverse = np.linalg.inv(corners[1:] - corners[0])
            for code in range(1, 15):
                selected = np.flatnonzero(codes == code)
                if not len(selected): continue
                negative = [index for index in range(4) if code & (1 << index)]
                positive = [index for index in range(4) if not code & (1 << index)]
                if len(negative) == 1:
                    edges = [(negative[0], index) for index in positive]
                    indices = ((0, 1, 2),)
                elif len(positive) == 1:
                    edges = [(positive[0], index) for index in negative]
                    indices = ((0, 1, 2),)
                else:
                    a, b = negative; c, d = positive
                    edges, indices = ((a, c), (a, d), (b, c), (b, d)), ((0, 1, 2), (1, 3, 2))
                intersections = []
                for a, b in edges:
                    fraction = scalar[selected, a] / (scalar[selected, a] - scalar[selected, b])
                    intersections.append(base[selected] + corners[a] + fraction[:, None] * (corners[b] - corners[a]))
                intersections = np.stack(intersections, axis=1)
                gradient = (scalar[selected, 1:] - scalar[selected, :1]) @ inverse.T
                for indices_row in indices:
                    triangle = intersections[:, indices_row, :].copy()
                    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
                    flip = np.sum(normal * gradient, axis=1) < 0
                    triangle[flip] = triangle[flip][:, [0, 2, 1]]
                    triangle = triangle[np.linalg.norm(normal, axis=1) > 1e-10]
                    count += len(triangle)
                    if count > maximum_faces:
                        return None, None, "face_budget_reached"
                    triangles.append(triangle)
    if not triangles or not count:
        return np.empty((0, 3)), np.empty((0, 3), int), "no_fully_observed_surface_cells"
    points = np.concatenate(triangles).reshape(-1, 3)
    # Weld shared tetrahedron edges in voxel coordinates at nanometre scale.
    _, selected, inverse = np.unique(np.rint(points * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    vertices, faces = origin + points[selected] * size, inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])]
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return vertices, faces[np.sort(unique)], "ready"


def write_mesh(path, vertices, faces):
    with path.open("w", encoding="ascii") as stream:
        stream.write(f"ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n")
        stream.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        np.savetxt(stream, vertices, fmt="%.9g")
        np.savetxt(stream, np.column_stack((np.full(len(faces), 3), faces)), fmt="%d")

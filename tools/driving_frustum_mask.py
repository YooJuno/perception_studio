"""Extract an object silhouette inside a detection and separate its LiDAR returns."""

from math import ceil, floor

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def silhouette(image, bounds):
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    padding = max(5, ceil(.14 * max(width, height)))
    x0, y0 = max(0, floor(left) - padding), max(0, floor(top) - padding)
    x1, y1 = min(image.shape[1], ceil(right) + padding), min(image.shape[0], ceil(bottom) + padding)
    crop = image[y0:y1, x0:x1]
    scale = min(1., 192. / max(crop.shape[:2]))
    if scale < 1.:
        crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
    scale_x, scale_y = crop.shape[1] / (x1 - x0), crop.shape[0] / (y1 - y0)
    x, y = max(1, floor((left - x0) * scale_x)), max(1, floor((top - y0) * scale_y))
    r = min(crop.shape[1] - 1, ceil((right - x0) * scale_x))
    b = min(crop.shape[0] - 1, ceil((bottom - y0) * scale_y))
    if r - x < 7 or b - y < 7:
        return None
    mask = np.zeros(crop.shape[:2], np.uint8)
    models = [np.zeros((1, 65), float) for _ in range(2)]
    cv2.setRNGSeed(0)
    cv2.grabCut(crop, mask, (x, y, r - x, b - y), *models, 2, cv2.GC_INIT_WITH_RECT)
    foreground = (mask & 1).astype(bool)
    coverage = foreground[y:b, x:r].mean()
    if not .12 <= coverage <= .95:
        return None

    def contains(pixels):
        uv = np.floor((pixels - (x0, y0)) * (scale_x, scale_y)).astype(int)
        inside = ((uv >= 0) & (uv < foreground.shape[::-1])).all(axis=1)
        inside[inside] = foreground[uv[inside, 1], uv[inside, 0]]
        return inside

    return contains


def connected_returns(cluster, aligned, minimum, *, vehicle):
    # Cluster representative voxels, keeping the counts of all underlying returns.
    points = aligned[cluster[:, 3].astype(int)]
    radius = .45 if vehicle else .26
    _, first, voxel = np.unique(np.floor(points / (radius / 3.)), axis=0,
                                return_index=True, return_inverse=True)
    neighbors = cKDTree(points[first]).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(neighbors), np.uint8), (neighbors[:, 0], neighbors[:, 1])),
                       shape=(len(first), len(first)))
    _, component = connected_components(graph, directed=False)
    groups = component[voxel]
    sizes = np.bincount(groups)
    best = int(sizes.argmax())
    if sizes[best] < max(minimum, .60 * len(cluster)):
        return None
    return cluster[groups == best]

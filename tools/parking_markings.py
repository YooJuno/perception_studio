"""Classical alternative to VPS-Net for T and L junctions on metric AVM images."""

from functools import lru_cache
import cv2
import numpy as np


@lru_cache
def directions():
    result = []
    for angle in np.arange(0, 360, 15):
        a = np.deg2rad(angle)
        normal = np.array([np.cos(a), np.sin(a)])
        right = np.array([-normal[1], normal[0]])

        def ray(axis, length):
            return np.unique(np.round(axis * np.arange(length + 1)[:, None]).astype(int), axis=0)

        result.append((normal, right, ray(normal, 13), ray(right, 7), ray(-right, 7)))
    return result


def detect(gray, ppm, *, threshold=0.79):
    step = 2
    small = cv2.resize(gray, (300, 300), interpolation=cv2.INTER_AREA).astype(np.float32)
    diff = small - cv2.GaussianBlur(small, (0, 0), 3.0)
    response = np.clip(diff / (np.sqrt(cv2.GaussianBlur(diff * diff, (0, 0), 5.0)) + 4.0), 0, 2)
    smooth = cv2.blur(response, (3, 3))
    padded = cv2.copyMakeBorder(smooth, 20, 20, 20, 20, cv2.BORDER_CONSTANT)

    def trace(kernel):
        return sum(padded[20 + y : 320 + y, 20 + x : 320 + x] for x, y in kernel) / len(kernel)

    candidates = []
    for normal, right, k1, k2, k3 in directions():
        stem = trace(k1)
        cap = np.maximum(trace(k2), trace(k3))
        score = np.minimum(stem, cap) * 0.65 + stem * 0.35 - 0.35 * trace(-k1)
        score[:8] = score[-8:] = 0
        score[:, :8] = score[:, -8:] = 0
        peak = (score > 0.56) & (score == cv2.dilate(score, np.ones((11, 11), np.uint8)))
        y, x = np.where(peak)
        if len(x) < 2:
            continue
        pts = np.column_stack((x, y))
        strengths = score[y, x]
        tangent = pts @ right
        depth = pts @ normal
        along = (tangent[None, :] - tangent[:, None]) * step / ppm
        cross = np.abs(depth[None, :] - depth[:, None]) * step / ppm
        for i, j in zip(*np.where((along > 2.05) & (along < 2.9) & (cross < 0.28))):
            rating = (strengths[i] + strengths[j]) * 0.5 - 0.25 * abs(along[i, j] - 2.4) - 0.35 * cross[i, j]
            center = (pts[i] + pts[j]) * 0.5 - 150
            if rating > threshold and (center @ normal > 30) and np.linalg.norm(center) < 166:
                candidates.append((rating, pts[i] * step, pts[j] * step, normal))
    result = []
    centers = []
    for rating, a, b, normal in sorted(candidates, key=lambda c: -c[0]):
        if any(np.sum(((a + b) / 2 - prev) ** 2) < (0.9 * ppm) ** 2 for prev in centers):
            continue
        centers.append((a + b) / 2)
        shift = normal * ppm * 5
        polygon = np.rint([a, b, b + shift, a + shift]).astype(int).tolist()
        result.append(dict(polygon=polygon, angle=90, state=None, score=float(rating)))
    return result

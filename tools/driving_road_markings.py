"""Resolve lane markings and zebra stripes from a single camera and LiDAR scan."""
from itertools import groupby

import cv2
import numpy as np


def _fit_lane(chain):
    """Fit inside the observed interval, rejecting sharp turns and ambiguous branches."""
    if len(chain) < 16 or chain[-1][0] - chain[0][0] < 4.:
        return []
    x, y = np.array(chain).T
    if len(chain) < .8 * (1 + (x[-1] - x[0]) * 4):
        return []
    t = x - x.mean()
    a, b, c = np.polyfit(t, y, 2)
    fitted = (a*t + b)*t + c
    if (abs(a) > .035 or np.max(abs(2*a*t + b)) > .65 or
            np.max(abs(y - fitted)) > .20 or np.max(abs(fitted)) > 9.):
        return []
    return np.column_stack((x, fitted)).round(3).tolist()


def lane_curves(paint, bars):
    """Link narrow longitudinal spans one-to-one, never bridging an occlusion or a crossing."""
    # A zebra stripe can itself be longitudinal. Exclude its area before association.
    excluded = np.zeros((168, 180), np.uint8)
    for bar in bars:
        xy = np.rint((np.asarray(bar) - [2.125, -8.95]) * [4, 10]).astype(np.int32)
        cv2.fillConvexPoly(excluded, xy[:, ::-1].copy(), 1)
    if bars:
        excluded = cv2.dilate(excluded, np.ones((3, 7), np.uint8))

    chains = []
    active = []
    for start, spans in groupby(paint, key=lambda row: row[0]):
        x = start + .125
        centers = []
        for _, right, left in spans:
            y = .5 * (right + left)
            if left - right <= min(.7, .30 + .024*x) and not excluded[int((x - 2.)*4), int((y + 9.)*10)]:
                centers.append(y)
        active = [chain for chain in active if x - chain[-1][0] <= .50]
        matches = []
        for i, chain in enumerate(active):
            last_x, last_y = chain[-1]
            x0, y0 = chain[-5] if len(chain) >= 5 else chain[0]
            slope = (last_y - y0) / max(.25, last_x - x0)
            dx = x - last_x
            for j, y in enumerate(centers):
                error = abs(y - last_y - slope*dx)
                if error <= .22 and abs(y - last_y) <= .7*dx + .08:
                    matches.append((error, i, j))
        used = set()
        for _, i, j in sorted(matches):
            if active[i][-1][0] != x and j not in used:
                active[i].append((x, centers[j]))
                used.add(j)
        for j, y in enumerate(centers):
            if j not in used:
                chain = [(x, y)]
                active.append(chain)
                chains.append(chain)
    return [curve for chain in chains if (curve := _fit_lane(chain))][:32]


def painted_segments(curves, scan, levels, bgr):
    """Check both sides of a lane in the source image. Preserve gaps between painted dashes."""
    segments = []
    offsets = np.arange(-30, 31) * .02
    projection = np.linalg.inv(scan.pixel_to_ego).T
    for curve in curves:
        x, y = np.asarray(curve).T
        z = levels[((x-2.)*4).astype(int), ((y+9.)*10).astype(int).clip(0, 179)]
        # Sample a 1.2 m cross section at the local road height. A curb may
        # have one strong edge but lacks a stripe brighter than both flanks.
        xyz = np.empty((len(x), len(offsets), 3))
        xyz[:, :, 0] = x[:, None]
        xyz[:, :, 1] = y[:, None] + offsets
        xyz[:, :, 2] = z[:, None]
        q = (xyz - scan.camera_origin) @ projection
        uv = (q[:, :, :2] / np.maximum(.5, q[:, :, 2:])).astype(np.float32)
        inside = ((uv >= 0.) & (uv < np.asarray(scan.size)-1)).all(axis=(1, 2)) & (q[:, :, 2] > .5).all(axis=1)
        colors = cv2.remap(bgr, uv, None, cv2.INTER_LINEAR).astype(np.float32)
        b, g, r = colors.transpose(2, 0, 1)
        gray = .11*b + .59*g + .30*r
        flank = np.maximum(np.median(gray[:, :14], axis=1), np.median(gray[:, -14:], axis=1))
        center = gray[:, 20:41]
        contrast = center - flank[:, None]
        yellow = (np.minimum(g, r) - b)[:, 20:41]
        # Shadowed white paint may be below mid-gray. Retain a contrast floor
        # against the brighter flank and a minimum brightness above sensor noise.
        white_level = np.clip(1.35 * flank[:, None], 60., 100.)
        paint = ((contrast > 22) & (center > white_level)) | ((yellow > 30) & (contrast > 6))
        hits = np.flatnonzero(inside & paint.any(axis=1))
        if len(hits) < .30 * len(x):
            continue
        for part in np.split(hits, np.flatnonzero(np.diff(x[hits]) > .50) + 1):
            if len(part) >= 3:
                segments.append(curve[part[0]:part[-1]+1])
    return segments[:64]


def _parallel_bars(boxes):
    """Require a row of at least three distinct, similarly sized, regularly spaced bars."""
    if len(boxes) < 3:
        return []
    centers = boxes.mean(axis=1)
    sides = np.roll(boxes, -1, axis=1) - boxes
    widths = np.linalg.norm(sides, axis=2)
    length = widths.max(axis=1)
    width = widths.min(axis=1)
    axes = sides[np.arange(len(boxes)), widths.argmax(axis=1)] / length[:, None]
    accepted = set()
    for i, axis in enumerate(axes):
        delta = centers - centers[i]
        across = delta @ [-axis[1], axis[0]]
        aligned = ((abs(axes @ axis) >= .985) & (abs(delta @ axis) < .45) &
                   (abs(length - length[i]) < .25 * length[i]) &
                   (abs(width - width[i]) < .35 * width[i]))
        left = np.flatnonzero(aligned & (across >= .65) & (across <= 2.))
        right = np.flatnonzero(aligned & (across <= -.65) & (across >= -2.))
        for j in left:
            for k in right:
                if abs(across[j] + across[k]) < .22 * across[j] and min(across[j], -across[k]) > 1.25*width[i]:
                    accepted.update((i, j, k))
    return boxes[sorted(accepted)].round(3).tolist()


def crossing_bars(bgr, scan, ground, surface):
    """Measure individual bright stripes in a near-field ground projection, independent of lane paint."""
    ground = ground[ground[:, 0] < 24.]
    # Fit a local plane and reject poorly constrained projections.
    for _ in range(3):
        if len(ground) < 30 or np.ptp(ground[:, 0]) < 4. or np.ptp(ground[:, 1]) < 2.:
            return []
        xy1 = np.column_stack((ground[:, :2], np.ones(len(ground))))
        plane, _, rank, _ = np.linalg.lstsq(xy1, ground[:, 2], rcond=None)
        if rank < 3 or np.linalg.norm(plane[:2]) > .25:
            return []
        ground = ground[abs(xy1 @ plane - ground[:, 2]) < .10]

    # Each output pixel covers 4 cm. X is forward [2,24), Y left [-9,9).
    a, b, c = plane
    grid = np.array([[.04, 0., 2.], [0., .04, -9.], [.04*a, .04*b, c + 2*a - 9*b]])
    grid[:, 2] -= scan.camera_origin
    transform = np.linalg.solve(scan.pixel_to_ego, grid)
    gray = cv2.warpPerspective(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), transform, (550, 450),
                               flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((35, 35), np.uint8))
    bright = ((contrast > 40) & (gray > 110)).astype(np.uint8)
    binary = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    shapes, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = {}
    for x, right, left in surface:
        rows.setdefault(int(x*4), []).append((right, left))
    boxes = []
    for shape in shapes:
        rect = cv2.minAreaRect(shape)
        short, long = sorted(rect[1])
        if not (.25 <= short*.04 <= .95 and 1.5 <= long*.04 <= 5.5 and long >= short*2.5):
            continue
        if cv2.contourArea(shape) < .75 * short * long:
            continue
        box = cv2.boxPoints(rect) * .04 + [2., -9.]
        if np.any(box < [2., -9.]) or np.any(box > [24., 9.]):
            continue
        # The image alone cannot put a stripe on the road. Require local scan
        # and segmentation support along its length, including both ends.
        center = box.mean(axis=0)
        sides = np.diff(box, axis=0)
        direction = sides[np.linalg.norm(sides, axis=1).argmax()]
        samples = center + np.linspace(-.4, .4, 5)[:, None] * direction
        if all(any(r <= y <= l for r, l in rows.get(int(x*4), ())) for x, y in samples):
            boxes.append(box)
    if len(boxes) > 64:
        return []
    return _parallel_bars(np.asarray(boxes))

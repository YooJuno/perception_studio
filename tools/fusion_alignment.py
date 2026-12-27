"""Monitor cross-sensor detection alignment without labels, tracks or a nominal transform."""
from collections import defaultdict, deque
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .camera_confirmation import overlap
    from .fusion_scores import category
    from .perception_data import box_corners
else:
    from camera_confirmation import overlap
    from fusion_scores import category
    from perception_data import box_corners


CATEGORIES = ("car", "truck", "bus", "pedestrian")
WINDOW = 5
VEHICLE_ANCHORS = ("car", "truck", "bus")
VEHICLE_ANCHOR_SCORE = .50
LOCAL_PAIR_IOU = .45
LOCAL_SHIFT_DEG = 1.4


def camera_matches(camera, boxes, corners):
    """MiCaDe §4.1–2. Keep one-to-one matches, even at reduced IoU under drift."""
    images = [d for d in camera["detections"] if category(d) in CATEGORIES and d["confidence"] >= .35]
    if not boxes or not images:
        return {}
    transform = np.asarray(camera["T_camera_source"])
    xyz = corners @ transform[:3, :3].T + transform[:3, 3]
    valid = np.flatnonzero(xyz[:, :, 2].min(axis=1) > 1.)
    if not len(valid):
        return {}
    k = np.asarray(camera["K"])
    pixels = xyz[valid] @ k.T
    pixels = pixels[:, :, :2] / pixels[:, :, 2:]
    # Clipping a projected extent can shift its apparent center by many pixels.
    inside = np.all((pixels >= 2.) & (pixels < np.asarray(camera["image_size"]) - 2.), axis=(1, 2))
    valid, pixels = valid[inside], pixels[inside]
    if not len(valid):
        return {}
    bounds = np.column_stack((pixels.min(axis=1), pixels.max(axis=1)))
    image_bounds = [np.asarray(obj["bbox_xyxy"]) for obj in images]
    scores = np.zeros((len(valid), len(images)))
    for i, index in enumerate(valid):
        for j, obj in enumerate(images):
            if category(boxes[index]) == category(obj):
                scores[i, j] = overlap(bounds[i], image_bounds[j])
    samples = {}
    for i, j in zip(*linear_sum_assignment(scores, maximize=True)):
        index = valid[i]
        if scores[i, j] < .15 or xyz[index, :, 2].mean() <= 5.:
            continue
        projected = bounds[i]
        image = image_bounds[j]
        size = image[2:] - image[:2]
        if (size < 4.).any() or (image[:2] < 2.).any() or (image[2:] >= np.asarray(camera["image_size"]) - 2.).any():
            continue
        ratio = size / np.maximum(.001, projected[2:] - projected[:2])
        if not (.45 < ratio[0] < 1.8 and .45 < ratio[1] < 1.8):
            continue
        def bearing(rect):
            return np.arctan(((rect[:2] + rect[2:]) * .5 - k[:2, 2]) / np.diag(k)[:2])
        dx, dy = np.rad2deg(bearing(projected) - bearing(image))
        samples[int(index), int(j)] = (float(dx), float(dy), float(scores[i, j]))
    return samples


def matched_observations(boxes, cameras):
    selected = [b for b in boxes if category(b) in CATEGORIES and b["confidence"] >= .35]
    corners = np.asarray([box_corners(b) for b in selected])
    return {c["camera_id"]: camera_matches(c, selected, corners) for c in cameras}


def correspondences(boxes, cameras):
    return {channel: list(matches.values()) for channel, matches in matched_observations(boxes, cameras).items()}


def vehicle_correspondences(boxes, cameras, detections):
    """Measure alignment using independent, high-confidence vehicle detections."""
    anchors = [box for box in boxes if category(box) in VEHICLE_ANCHORS and box["confidence"] >= VEHICLE_ANCHOR_SCORE]
    views = [dict(camera, detections=[obj for obj in rows if category(obj) in VEHICLE_ANCHORS
                                     and obj["confidence"] >= VEHICLE_ANCHOR_SCORE])
             for camera, rows in zip(cameras, detections, strict=True)]
    return correspondences(anchors, views)


def compare_matches(nominal, altered, camera_log):
    """Compare the same camera detection and LiDAR proposal in both passes."""
    views = {}
    for camera in camera_log:
        channel = camera["channel"]
        before, after = nominal.get(channel, {}), altered.get(channel, {})
        common = before.keys() & after.keys()
        view = dict(status=camera["status"], normal=len(before), yaw=len(after), common=len(common))
        if common:
            view.update(horizontal_deg=median(after[key][0] - before[key][0] for key in common),
                        vertical_deg=median(after[key][1] - before[key][1] for key in common),
                        normal_iou=median(before[key][2] for key in common),
                        yaw_iou=median(after[key][2] for key in common))
        views[channel] = view
    return views


def persistent_view_shift(groups, current):
    """Flag a dominant horizontal offset in one camera with fresh corroboration."""
    strong = [[row for row in group if row[2] >= LOCAL_PAIR_IOU] for group in groups]
    strong = [group for group in strong if group]
    latest = [row[0] for row in current if row[2] >= LOCAL_PAIR_IOU]
    if len(strong) < 3 or sum(map(len, strong)) < 4 or not latest:
        return None
    centers = [median(row[0] for row in group) for group in strong]
    vertical = median(median(abs(row[1]) for row in group) for group in strong)
    shift = median(centers)
    direction = 1 if shift > 0 else -1
    margin = .8 * LOCAL_SHIFT_DEG
    agreeing = sum(center * direction >= margin for center in centers)
    if (abs(shift) >= LOCAL_SHIFT_DEG and vertical <= 1. and
            agreeing >= max(3, len(centers) - 1) and median(latest) * direction >= margin):
        return shift
    return None


class AlignmentMonitor:
    """Robust multi-view consensus over recent scans. Each camera has one vote."""
    def __init__(self, *, single_camera=False):
        self.window = deque(maxlen=WINDOW)
        self.last = None
        self.streak = 0
        self.single_camera = single_camera

    def update(self, stamp, pairs):
        if self.last is not None and not 0 < stamp - self.last <= 800_000_000:
            self.window.clear()
            self.streak = 0
        self.last = stamp
        self.window.append(pairs)
        observations = defaultdict(list)
        for frame in self.window:
            for channel, rows in frame.items():
                if rows:
                    observations[channel].append(rows)
        views, votes = {}, []
        for channel in pairs:
            groups = observations[channel]
            summary = dict(pairs=sum(map(len, groups)), scans=len(groups))
            if groups:
                dx, dy, iou = [median(median(row[i] for row in group) for group in groups) for i in range(3)]
                summary.update(horizontal_deg=dx, vertical_deg=dy, iou=iou)
                if len(groups) >= 2:
                    votes.append(dx)
                if self.single_camera and (shift := persistent_view_shift(groups, pairs[channel])) is not None:
                    summary["camera_shift_deg"] = shift
            views[channel] = summary
        enough = len(votes) >= 3 and len(self.window) == WINDOW
        shift = median(votes) if enough else None
        direction = 1 if shift and shift > 0 else -1
        agreeing = sum(value * direction > .35 for value in votes) if enough else 0
        if enough and abs(shift) >= .60 and agreeing >= max(3, .75 * len(votes)):
            self.streak = direction * (max(0, direction * self.streak) + 1)
        else:
            self.streak = 0
        return dict(views=views, horizontal_deg=shift, channels=len(votes), agreeing=agreeing,
                    review=abs(self.streak) >= 3)

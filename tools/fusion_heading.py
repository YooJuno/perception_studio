"""Disambiguate recorded vehicle headings without changing track identities or positions."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import atan2, cos, degrees, hypot, pi, sin

import numpy as np
from scipy.linalg import solveh_banded

if __package__:
    from . import fusion_vehicle_face as face
    from .fusion_visibility import SweepVisibility
    from .perception_data import _rotation_quaternion, rotation_xyzw
else:
    import fusion_vehicle_face as face
    from fusion_visibility import SweepVisibility
    from perception_data import _rotation_quaternion, rotation_xyzw


def heading(box):
    forward = rotation_xyzw(box["orientation_xyzw"])[:2, 0]
    return atan2(forward[1], forward[0])


def wrap(value):
    return (value + pi) % (2 * pi) - pi


def smooth_axis(stamps, angles):
    """Regularize angular acceleration on irregularly spaced scans in linear time."""
    n = len(stamps)
    dt = np.maximum(.1, np.diff(stamps))
    # The second divided difference has three nonzero entries per row. Store
    # the lower triangle of I + lambda D.T D directly in LAPACK band format.
    a, c = .5 / dt[:-1], .5 / dt[1:]
    b = -a - c
    band = np.zeros((3, n))
    for k, v in enumerate((a, b, c)):
        band[0, k:k+n-2] += v*v
    band[1, :n-2] = a*b
    band[1, 1:n-1] += b*c
    band[2, :n-2] = a*c
    band *= 1.5
    band[0] += 1.
    return solveh_banded(band, angles, lower=True)


def shared_axis(samples, stamps):
    """Allow a common axis across an occlusion only for a compact, slow trajectory."""
    measured = [(i, b) for i, b in samples if not b["coasting"]]
    if len(measured) < 4 or max(np.diff([stamps[i] for i, _ in measured])) > 8.:
        return None
    points = np.asarray([b["center"][:2] for _, b in measured])
    if np.max(np.linalg.norm(points - np.median(points, axis=0), axis=1)) > 1.25:
        return None
    if np.quantile([hypot(*b["velocity"]) for _, b in measured], .8) > .75:
        return None
    # A doubled angle treats front/back reversals as the same long axis.
    angles = np.array([heading(b) for _, b in measured])
    axis = .5 * atan2(np.sin(2 * angles).sum(), np.cos(2 * angles).sum())
    offsets = .5 * wrap(2 * (angles - axis))
    if np.quantile(np.abs(offsets), .8) > .35:
        return None
    return axis + np.median(offsets)


def sections(groups, stamps):
    """Unwrap the long axis modulo pi. Split on long gaps or abrupt axis changes."""
    tracks = defaultdict(list)
    for i, group in enumerate(groups):
        for box in group:
            if box["class_name"] in ("car", "truck", "bus"):
                tracks[box["id"]].append((i, box))
    for samples in tracks.values():
        if (shared := shared_axis(samples, stamps)) is not None:
            yield [(i, b, shared) for i, b in samples]
            continue
        block, previous = [], None
        for i, box in samples:
            angle = heading(box)
            if previous is not None:
                j, axis = previous
                delta = .5 * wrap(2. * (angle - axis))
                if stamps[i] - stamps[j] > 2.1 or abs(delta) > .70:
                    yield block
                    block, previous = [], None
                else:
                    angle = axis + delta
            block.append((i, box, angle))
            if not box["coasting"]:
                previous = i, angle
        if block:
            yield block


def end_heights(sensor, box, side):
    """Upper LiDAR returns along the outer third at both ends, away from the road."""
    offset = np.subtract(box["center"], sensor.origin)
    ranges, rays = sensor.rays(offset @ sensor.rotation, np.linalg.norm(box["size"]) * .58)
    points = (rays * ranges[:, None]) @ sensor.rotation.T
    xyz = ((points - offset) @ rotation_xyzw(box["orientation_xyzw"])) / box["size"]
    x, y, z = xyz.T
    keep = (np.abs(y) <= .55) & (z >= -.36) & (z <= .60)
    for sign in (1, -1):
        along = x * sign * side
        for j, (lo, hi) in enumerate(((.33, .55), (.20, .33))):
            heights = z[keep & (along >= lo) & (along < hi)]
            if len(heights) >= 6:
                yield (sign, j), np.percentile(heights, (85, 95))


def height_difference(heights):
    gaps = []
    for j in range(2):
        a, b = heights.get((1, j), []), heights.get((-1, j), [])
        if min(len(a), len(b)) >= 2:
            gaps.append(np.median(b, axis=0).mean() - np.median(a, axis=0).mean())
    return float(np.mean(gaps)) if gaps else None


class HeadingSection:
    def __init__(self, samples):
        self.samples = samples
        self.observed = [(i, box, angle) for i, box, angle in samples if not box["coasting"]]
        self.motion, self.views = [], []
        self.heights = defaultdict(list)
        votes = []
        for _, box, angle in self.observed:
            votes.append(1 if cos(heading(box) - angle) > 0 else -1)
            vx, vy = box["velocity"]
            along = cos(angle)*vx + sin(angle)*vy
            if abs(along) >= max(2.5, .8 * hypot(vx, vy)):
                self.motion.append(1 if along > 0 else -1)
        self.vote = sum(votes) / len(votes) if votes else 0.
        self.travel = (len(self.motion) >= 2 and abs(sum(self.motion)) >= .8 * len(self.motion)
                       and abs(self.vote) < .85)
        self.inspect = (len(votes) >= 3 and self.observed[0][1]["class_name"] == "car" and
                        not self.travel and abs(self.vote) < .75)

    def decide(self):
        if len(self.observed) < 3:
            return 0, None
        if self.travel:
            return (1 if sum(self.motion) > 0 else -1), "motion"
        if self.inspect:
            delta = height_difference(self.heights)
            if (abs(self.vote) < .6 and len(self.views) >= 2 and
                    abs(np.sign(self.views).mean()) >= .6):
                camera = float(np.mean(np.clip(self.views, -2., 2.)))
                if abs(camera) > 1.:
                    if delta is not None and delta * camera < 0:
                        return 0, None
                    return (1 if camera > 0 else -1), "image"
            if delta is not None:
                if abs(delta) >= .14:
                    return (1 if delta > 0 else -1), "shape"
                if abs(delta) > .05 and delta * self.vote < 0:
                    return 0, None
        if abs(self.vote) < .25:
            return 0, None
        return (1 if self.vote > 0 else -1), "consensus"


def collect_evidence(frames, scans, pending, read_points):
    """Read at most two frames at a time. Combine observations in timestamp order."""
    if not pending:
        return
    needs_image = any(abs(plan.vote) < .6 and scans[i][2] for i in pending for plan, _, _ in pending[i])
    model = face.load_model() if needs_image else None

    def inspect(i):
        frame = frames[i]
        cameras = scans[i][2]
        world = frame["world_from_lidar"]
        sensor = SweepVisibility(read_points(frame), world)
        cache, result = {}, []
        for plan, box, angle in pending[i]:
            alignment = 1 if cos(heading(box) - angle) > 0 else -1
            heights = list(end_heights(sensor, box, alignment))
            evidence = 0.
            if cameras and abs(plan.vote) < .6:
                end = face.visible_end(box, world, cameras, frame["timestamp_ns"])
                if end is not None:
                    index, pixels, sign = end
                    features = face.features(face.crop(cameras[index], pixels, cache))
                    evidence = face.logit(model, features) * sign * alignment
            result.append((plan, heights, evidence))
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(inspect, sorted(pending)):
            for plan, heights, evidence in result:
                for key, value in heights:
                    plan.heights[key].append(value)
                if abs(evidence) >= .8:
                    plan.views.append(evidence)


def set_heading(box, target, reason, count):
    """Rotate about the world vertical. Preserve roll, pitch and the measured box center."""
    delta = wrap(target - heading(box))
    if abs(delta) < 1.e-5:
        return False
    c, s = cos(delta), sin(delta)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    box["orientation_xyzw"] = _rotation_quaternion(rotation @ rotation_xyzw(box["orientation_xyzw"]))
    flipped = abs(delta) > pi/2
    if flipped:
        box["heading_review"] = dict(source=reason, observed=count, correction_deg=degrees(delta))
    return flipped


def refine(frames, groups, scans, read_points, detections=None):
    """Review ambiguous car headings using only the views admitted to this replay variant."""
    stamps = np.asarray([(frame["timestamp_ns"] - frames[0]["timestamp_ns"]) * 1.e-9 for frame in frames])
    plans, pending = [], defaultdict(list)
    for samples in sections(groups, stamps):
        plan = HeadingSection(samples)
        if len(plan.observed) < 3:
            continue
        plans.append(plan)
        if plan.inspect:
            for i, box, angle in plan.observed:
                pending[i].append((plan, box, angle))

    collect_evidence(frames, scans, pending, read_points)
    detected = [{b["id"]: b for b in row} for row in detections] if detections is not None else None
    stats = Counter(sections=len(plans), undecided=0, flipped=0)
    for plan in plans:
        sign, reason = plan.decide()
        if not sign:
            stats["undecided"] += 1
            for _, box, _ in plan.samples:
                box["heading_uncertain"] = True
            continue
        stats[reason] += 1
        indices = [i for i, _, _ in plan.observed]
        smoothed = smooth_axis(stamps[indices], [angle for _, _, angle in plan.observed])
        for i, box, _ in plan.samples:
            angle = np.interp(stamps[i], stamps[indices], smoothed) + (pi if sign < 0 else 0.)
            stats["flipped"] += int(set_heading(box, angle, reason, len(indices)))
            if detected is None or box["coasting"]:
                continue
            raw = scans[i][0].get(box.get("input_id", box["id"]))
            if raw is not None and raw["id"] in detected[i]:
                set_heading(detected[i][raw["id"]], angle, reason, len(indices))
    return dict(stats)

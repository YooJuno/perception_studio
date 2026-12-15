"""Track directed slot entrances in moving BEV images. Labels are used only in score()."""

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from . import parking_motion
    from .parking_markings import detect
    from .parking_temporal import CausalEntrances, consensus
else:
    import parking_motion
    from parking_markings import detect
    from parking_temporal import CausalEntrances, consensus


def motion_prior(previous, current, ppm):
    """Predict stationary floor motion on a 600 px BEV, assuming wheel readings in km/h."""
    dt = (current["timestamp_ns"] - previous["timestamp_ns"]) * 1e-9
    if not 0 < dt <= 0.2 or any(r["wheel"] is None or r["gyro_z"] is None for r in (previous, current)):
        return None
    wheels = np.asarray([previous["wheel"], current["wheel"]])
    # Reject conflicting wheel direction and implausible motion within one image interval.
    angle = 0.5 * (previous["gyro_z"] + current["gyro_z"]) * dt
    distance = wheels.mean() * dt * ppm / 3.6
    if (wheels.min() < -0.1 and wheels.max() > 0.1) or abs(angle) > 0.25 or abs(distance) > 60:
        return None
    matrix = cv2.getRotationMatrix2D((299.5, 299.5), -np.degrees(angle), 1.0)
    matrix[:, 2] += distance * np.array([-np.sin(angle / 2), np.cos(angle / 2)])
    return matrix


def registration(before, after, prior=None):
    """Fit a rigid image motion to tracked texture around the vehicle."""
    mask = np.full_like(before, 255)
    # The car silhouette stays fixed in the composite. Ignore it and its seam.
    mask[170:430, 238:362] = 0
    prev = cv2.goodFeaturesToTrack(before, 320, 0.01, 9, mask=mask)
    if prev is None or len(prev) < 12:
        return None
    if prior is None:
        curr, status, _ = cv2.calcOpticalFlowPyrLK(before, after, prev, None)
    else:
        initial = cv2.transform(prev, prior)
        curr, status, _ = cv2.calcOpticalFlowPyrLK(
            before, after, prev, initial, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
        )
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(after, before, curr, None)
    valid = (status & reverse).ravel().astype(bool) & (np.linalg.norm((prev - back)[:, 0], axis=1) < 1.5)
    a, b = prev[valid, 0], curr[valid, 0]
    if len(a) < 12:
        return None
    matrix, ok = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None or ok.sum() < max(10, 0.4 * len(a)):
        return None
    scale = np.linalg.norm(matrix[0, :2])
    if not 0.98 <= scale <= 1.02 or abs(np.arctan2(matrix[1, 0], matrix[0, 0])) > 0.25:
        return None
    matrix[:, :2] /= scale
    support = ok.ravel().astype(bool)
    matrix[:, 2] = np.median(b[support] - a[support] @ matrix[:, :2].T, axis=0)
    if np.linalg.norm(warp(np.array([300.0, 300.0]), matrix) - 300) > 60:
        return None
    return matrix


def warp(pair, matrix):
    return np.asarray(pair) @ matrix[:, :2].T + matrix[:, 2]


def associate(a, b, gate):
    """Both directed endpoints must be in range. Each entrance may match once."""
    if not len(a) or not len(b):
        return []
    distances = np.linalg.norm(np.asarray(a)[:, None] - np.asarray(b)[None, :], axis=-1).max(axis=-1)
    costs = np.where(distances <= gate, distances, (len(a) + len(b) + 1) * gate)
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(costs)) if distances[i, j] <= gate]


def update(live, detections, now, matrix, next_id, gate):
    # Never join across missing registration. Tracks can coast through short detection gaps.
    predicted = (
        {}
        if matrix is None
        else {
            ident: (warp(pair, matrix), stamp)
            for ident, (pair, stamp) in live.items()
            if 0 < now - stamp <= 500_000_000
        }
    )
    candidates = list(predicted)
    boxes = [np.asarray(d["polygon"][:2]) for d in detections]
    links = associate([predicted[i][0] for i in candidates], boxes, gate)
    assigned = {j: candidates[i] for i, j in links}
    for j, (obj, pair) in enumerate(zip(detections, boxes)):
        if j not in assigned:
            assigned[j] = next_id
            next_id += 1
        ident = assigned[j]
        obj["id"] = ident
        obj["recovered"] = ident in predicted and now - predicted[ident][1] > 160_000_000
        predicted[ident] = (pair, now)
    return predicted, next_id


def score(rows, ppm):
    total = matched = predicted = excluded = 0
    for row in rows:
        if row["truth"] is None:
            excluded += 1
            row["pairs"] = None
            continue
        gt = row["truth"]
        estimates = [d["polygon"][:2] for d in row["detected"]]
        row["pairs"] = associate(estimates, gt, 0.4 * ppm)
        total += len(gt)
        predicted += len(estimates)
        matched += len(row["pairs"])
    return dict(
        labels=total,
        matched=matched,
        predictions=predicted,
        excluded=excluded,
        precision=matched / predicted if predicted else None,
        recall=matched / total if total else None,
    )


def link(rows, transforms, ppm):
    live, next_id = {}, 1
    recovered = flips = links = 0
    history = {}
    for row, matrix in zip(rows, transforms):
        stamp = row["timestamp_ns"]
        live, next_id = update(live, row["detected"], stamp, matrix, next_id, ppm * 0.55)
        for obj in row["detected"]:
            ident, state = obj["id"], obj["state"]
            obj["changed"] = False
            links += int(ident in history)
            if ident in history and state is not None and history[ident] is not None:
                obj["changed"] = state != history[ident]
                flips += int(obj["changed"])
            recovered += int(obj["recovered"])
            history[ident] = state
    result = dict(score(rows, ppm), tracks=next_id - 1, linked=links, flips=flips, recovered=recovered)
    if len(rows) > 120:
        result["after_preview"] = score(rows[120:], ppm)
    return result


def compare_entrances(rows, single):
    gained = lost = shared = 0
    for row, base in zip(rows, single, strict=True):
        if row["pairs"] is None:
            continue
        found = {j for _, j in row["pairs"]}
        before = {j for _, j in base["pairs"]}
        gained += len(found - before)
        lost += len(before - found)
        shared += len(before & found)
    return dict(gained=gained, lost=lost, shared=shared)


def aligned_motion(prev, image, visual, prior, ppm):
    if prior is None:
        return visual
    matrix = registration(prev, image, prior)
    if matrix is not None:
        probes = [[100.0, 100.0], [500.0, 100.0], [100.0, 500.0], [500.0, 500.0]]
        if np.max(np.linalg.norm(warp(probes, prior) - warp(probes, matrix), axis=1)) > 0.28 * ppm:
            return None
    return matrix


def track(rows, images, ppm):
    prev = last = None
    transforms, painted, proposals = [], [], []
    causal, past_motion = [], []
    stream = CausalEntrances(ppm)
    previous_sensors = None
    for i, row in enumerate(rows):
        stamp = row["timestamp_ns"]
        image = cv2.imdecode(
            np.frombuffer((images / f"{stamp}.jpg").read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE
        )
        if image is None or image.shape != (600, 600):
            raise ValueError("Missing BEV preview")
        if last is not None and stamp <= last:
            raise ValueError("Non-increasing BEV timestamps")
        prior = motion_prior(rows[i - 1], row, ppm) if i else None
        continuous = last is not None and stamp - last <= 200_000_000
        visual = registration(prev, image) if continuous else None
        row["motion_check"] = parking_motion.compare(rows[i - 1], row, visual, ppm) if i else None
        matrix = aligned_motion(prev, image, visual, prior, ppm)
        row["wheel_fallback"] = prior is not None and matrix is None
        if matrix is None:
            matrix = prior
        row["reset"] = last is not None and matrix is None
        transforms.append(matrix)
        boxes = detect(image, ppm, threshold=0.64)
        # Nearest samples used for the offline baseline may arrive after this image.
        sensors = row.pop("causal_sensors")
        past_prior = motion_prior(previous_sensors, sensors, ppm) if continuous else None
        past_fit = aligned_motion(prev, image, visual, past_prior, ppm)
        row["causal_fallback"] = past_prior is not None and past_fit is None
        if past_fit is None:
            past_fit = past_prior
        row["causal_reset"] = last is not None and past_fit is None
        past_motion.append(past_fit)
        causal.append(dict(detected=stream.step(stamp, past_fit, boxes), timestamp_ns=stamp, truth=row["truth"]))
        previous_sensors = sensors
        proposals.append(boxes)
        painted.append(
            dict(detected=[b for b in boxes if b["score"] > 0.79], timestamp_ns=stamp, truth=row["truth"])
        )
        prev, last = image, stamp
        if i % 20 == 0:
            print(f"Linking {i+1}/{len(rows)}", flush=True)
    # Keep the development preview independent of later evaluation frames.
    temporal = []
    for lo, hi in ((0, 120), (120, len(rows))):
        batch = rows[lo:hi]
        if not batch:
            continue
        filtered = consensus([r["timestamp_ns"] for r in batch], transforms[lo:hi], proposals[lo:hi], ppm)
        temporal.extend(
            dict(detected=boxes, timestamp_ns=r["timestamp_ns"], truth=r["truth"])
            for boxes, r in zip(filtered, batch)
        )
    results = dict(
        motion_check=parking_motion.summarize(rows),
        temporal=link(temporal, transforms, ppm),
        vps=link(rows, transforms, ppm),
        markings=link(painted, transforms, ppm),
        wheel_fallbacks=sum(r["wheel_fallback"] for r in rows),
        resets=sum(r["reset"] for r in rows),
        missing_wheel=sum(r["wheel"] is None for r in rows),
        missing_gyro=sum(r["gyro_z"] is None for r in rows),
    )
    results["causal"] = dict(
        link(causal, past_motion, ppm),
        single_frame=compare_entrances(causal, painted),
        resets=sum(r["causal_reset"] for r in rows),
        wheel_fallbacks=sum(r["causal_fallback"] for r in rows),
    )
    for row, other, fused, current in zip(rows, painted, temporal, causal, strict=True):
        row["causal"] = current["detected"]
        row["causal_pairs"] = current["pairs"]
        row["temporal"] = fused["detected"]
        row["temporal_pairs"] = fused["pairs"]
        row["markings"] = other["detected"]
        row["marking_pairs"] = other["pairs"]
    return results

"""Short-window world velocity from independent vehicle observations in a recording."""
from collections import Counter, defaultdict

import numpy as np

if __package__:
    from .fusion_tracker import vehicle_axis
    from .fusion_vehicle_shape import adjusted_xy
else:
    from fusion_tracker import vehicle_axis
    from fusion_vehicle_shape import adjusted_xy


def estimate(dt, xy, confidence, box):
    """Fit signed XY velocity at time zero. Never extrapolate through a missing section."""
    if len(dt) < 2 or dt[0] > 0 or dt[-1] < 0 or dt[-1] - dt[0] < .32:
        return None
    gaps = np.diff(dt)
    if gaps.min() <= 0 or gaps.max() > 1.2:
        return None
    if len(dt) == 2:
        # Two points cannot diagnose an outlier. Require a strong, clear
        # longitudinal displacement (including reverse travel) at both ends.
        velocity = (xy[1] - xy[0]) / gaps[0]
        speed = np.linalg.norm(velocity)
        axis = vehicle_axis(box)
        if (confidence.min() < .35 or not 2. <= speed <= 25. or axis is None
                or abs(axis @ velocity) < .9 * speed):
            return None
        return velocity, None

    # p(t) = p(0) + v(0) t + a t²/2. The weak acceleration penalty limits
    # unstable endpoint estimates. Center world coordinates before solving.
    basis = np.column_stack((np.ones_like(dt), dt, .5 * dt**2))
    points = xy - xy.mean(axis=0)
    weights = confidence * np.exp(-.5 * (dt / 1.15)**2)

    def fit(w):
        weighted = basis.T * w
        normal = weighted @ basis
        normal[2, 2] += .25
        return np.linalg.solve(normal, weighted @ points), normal

    first, _ = fit(weights)
    error = np.linalg.norm(basis @ first - points, axis=1)
    if error.mean() > .55:
        return None
    # One Huber reweighting pass reduces the influence of displaced measurements.
    state, normal = fit(weights * (.32 / np.maximum(.32, error)))
    if np.linalg.norm(state[2]) > 5. or np.linalg.norm(state[1]) > 30.:
        return None
    residual = np.linalg.norm(basis @ state - points, axis=1)
    velocity = state[1]
    speed = np.linalg.norm(velocity)
    if 0. < speed < 1.5:
        # A short one-sided window can amplify box jitter into apparent motion.
        # Scale the damping by velocity sensitivity to noisy positions. Preserve
        # precise slow motion and phase out damping by 1.5 m/s.
        variance = float(residual @ residual) / len(dt)
        noise = 3. * (variance + min(.01, 4. * variance)) * np.linalg.inv(normal)[1, 1]
        gain = max(speed**2 / (speed**2 + noise), (speed - .8) / .7)
        velocity = velocity * gain
    return velocity, float(residual.mean())


def refine(frames, groups, scans, detections=None):
    """Keep track and detection motion consistent without introducing new observations."""
    times = np.asarray([f["timestamp_ns"] for f in frames], dtype=np.int64)
    history = defaultdict(list)
    for i, group in enumerate(groups):
        measured, world, _ = scans[i]
        for box in group:
            if box["coasting"] or box["class_name"] not in ("car", "truck", "bus"):
                continue
            raw = measured.get(box.get("input_id", box["id"]))
            if raw is None or raw.get("frustum") or raw["confidence"] <= 0.:
                continue
            xy = adjusted_xy(raw, np.asarray(box["size"]), np.asarray(world)[:3, 3])
            history[box["id"], box["class_name"]].append((i, box, raw, xy))

    detected = [{b["id"]: b for b in row} for row in detections] if detections is not None else None
    stats = Counter(corrected=0, pairs=0)
    for items in history.values():
        if len(items) < 2:
            continue
        stamps = times[[i for i, *_ in items]]
        xy = np.asarray([p for *_, p in items])
        confidence = np.asarray([r["confidence"] for _, _, r, _ in items])
        left = np.searchsorted(stamps, stamps - 1_600_000_000)
        right = np.searchsorted(stamps, stamps + 1_600_000_000, side="right")
        for j, (i, box, raw, _) in enumerate(items):
            if box.get("vehicle_shape", {}).get("stationary"):
                continue
            window = slice(left[j], right[j])
            dt = (stamps[window] - stamps[j]) * 1.e-9
            fit = estimate(dt, xy[window], confidence[window], box)
            if fit is None:
                continue
            velocity, residual = fit
            evidence = dict(observed=len(dt), span_s=float(dt[-1] - dt[0]), residual_m=residual)
            box.update(velocity=velocity.tolist(), vehicle_motion=evidence)
            if detected is not None and raw["id"] in detected[i]:
                detected[i][raw["id"]].update(velocity=velocity.tolist(), vehicle_motion=evidence)
            stats["corrected"] += 1
            stats["pairs"] += int(len(dt) == 2)
    return dict(stats)

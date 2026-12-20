"""Offline track refinement and pedestrian velocity estimation in world coordinates."""
from collections import defaultdict, deque
from math import dist

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .fusion_association import bev_iou
else:
    from fusion_association import bev_iou


def fit(stamps, items, at):
    """Local weighted constant-velocity fit, using only observed positions."""
    samples = [(stamps[i] - at, box) for i, box in items if abs(stamps[i] - at) <= 1.6]
    if not samples:
        return None
    dt = np.array([t for t, _ in samples])
    points = np.array([box["center"] for _, box in samples])
    weights = np.array([box["confidence"] for _, box in samples])
    mean = np.average(points, axis=0, weights=weights)
    center = np.average(dt, weights=weights)
    dx = dt - center
    velocity = ((weights * dx) @ (points - mean)) / max(.01, weights @ (dx * dx))
    velocity[2] = 0.
    return mean - center * velocity, velocity


def parked(items, stamps):
    if (len(items) < 3 or stamps[items[-1][0]] - stamps[items[0][0]] < .8
            or items[0][1]["class_name"] not in ("car", "bus", "truck")):
        return None
    points = np.asarray([b["center"] for _, b in items])
    center = np.median(points, axis=0)
    if np.quantile(np.linalg.norm(points - center, axis=1), .90) > .75:
        return None
    size = np.median([b["size"] for _, b in items], axis=0)
    return dict(max(items, key=lambda item: item[1]["confidence"])[1],
                center=center.tolist(), size=size.tolist())


def connect(observations, stamps):
    """Join fragments only if their measured lifetimes are disjoint."""
    nodes = []
    for identity, items in observations.items():
        if len(items) < 2:
            continue
        start, end = items[0][0], items[-1][0]
        nodes.append((identity, start, end, items[0][1], items[-1][1],
                      fit(stamps, items, stamps[start]), fit(stamps, items, stamps[end])))
    static = [parked(observations[key], stamps) for key, *_ in nodes]
    costs = np.full((len(nodes), len(nodes)), 1.e6)
    for i, (_, _, end, _, a, _, (p, v)) in enumerate(nodes):
        for j, (_, start, _, b, _, (q, w), _) in enumerate(nodes):
            gap = stamps[start] - stamps[end]
            if not 0. < gap <= 8. or a["class_name"] != b["class_name"]:
                continue
            # A stable parked footprint can be compared at longer intervals
            # without integrating velocity noise through the entire occlusion.
            if static[i] is not None and static[j] is not None:
                distance = np.linalg.norm(np.subtract(static[i]["center"], static[j]["center"]))
                if distance <= 1.25:
                    overlap = bev_iou(static[i], static[j])
                    if overlap >= .4:
                        costs[i, j] = 1. - overlap
                continue
            if gap > 2.:
                continue
            # Project moving fragments at most one second to their shared midpoint.
            forward = p + v * (.5 * gap)
            backward = q - w * (.5 * gap)
            pedestrian = a["class_name"] == "pedestrian"
            if np.linalg.norm(forward - backward) > (.85 if pedestrian else 2.):
                continue
            if np.linalg.norm(v - w) > (2. if pedestrian else 4.):
                continue
            if np.max(np.abs(np.log(np.divide(a["size"], b["size"])))) > .42:
                continue
            overlap = bev_iou(dict(a, center=forward.tolist()), dict(b, center=backward.tolist()))
            if overlap >= (.12 if pedestrian else .25):
                costs[i, j] = 1. - overlap
    links = {}
    for i, j in zip(*linear_sum_assignment(costs)):
        if costs[i, j] >= 1.e6:
            continue
        if (np.count_nonzero(costs[i] <= costs[i, j] + .12) > 1 or
                np.count_nonzero(costs[:, j] <= costs[i, j] + .12) > 1):
            continue
        links[nodes[j][0]] = nodes[i][0]
    return links


def haar_velocity(times, xy):
    """Fit a velocity to five actual observations around the frame being reviewed."""
    # Avoid averaging a stop or a turn into a fictitious straight-line motion.
    before = (xy[2] - xy[0]) / (times[2] - times[0])
    after = (xy[4] - xy[2]) / (times[4] - times[2])
    if np.linalg.norm(after - before) > 1.5:
        return None
    dt = times - times[2]
    trend = np.median(np.diff(xy, axis=0) / np.diff(times)[:, None], axis=0)
    residual = xy - xy[2] - dt[:, None] * trend
    # CDKF-Track §III-B, Eq. 6. A two-level undecimated Haar transform
    # removes short oscillations without depending on the sampling phase.
    # Reflect the edges so the fit cannot wrap the last point onto the first.
    signal = np.pad(residual, ((3, 3), (0, 0)), mode="symmetric")
    details = []
    for step in (1, 2):
        shifted = np.roll(signal, -step, axis=0)
        detail = .5 * (signal - shifted)
        valid = detail[:len(detail) - 2 * step + 1]
        mad = np.median(np.abs(valid - np.median(valid, axis=0)), axis=0)
        threshold = (mad / .67448975) * np.sqrt(2. * np.log(len(valid)))
        details.append((step, np.sign(detail) * np.maximum(0., np.abs(detail) - threshold)))
        signal = .5 * (signal + shifted)
    for step, detail in reversed(details):
        signal = .5 * (signal + detail + np.roll(signal - detail, step, axis=0))
    dt -= dt.mean()
    return trend + (dt @ signal[3:-3]) / (dt @ dt)


def refine_pedestrian_velocities(stamps, groups):
    """Only replace the center sample's speed. Never move boxes or relink IDs."""
    runs = {}
    count = 0
    for i, group in enumerate(groups):
        people = [b for b in group if b["class_name"] == "pedestrian"]
        current = {}
        for box in people:
            if box["coasting"] or any(other is not box and dist(box["center"][:2], other["center"][:2]) < 1.
                                      for other in people):
                continue
            key = box["id"]
            run = runs.get(key)
            if run is None or stamps[i] - stamps[i - 1] > .85:
                run = deque(maxlen=5)
            run.append(box)
            current[key] = run
            if len(run) == 5:
                velocity = haar_velocity(stamps[i - 4:i + 1], np.array([b["center"][:2] for b in run]))
                if velocity is not None:
                    run[2].update(velocity=velocity.tolist(), velocity_refined=True)
                    count += 1
        runs = current
    return count


def refine(timestamps_ns, published, tentative, *, vehicle_scans=None):
    """Use future frames only for the explicitly selected recording pass."""
    if not timestamps_ns:
        raise ValueError("Offline tracking requires a nonempty recording")
    stamps = (np.asarray(timestamps_ns, dtype=np.int64) - timestamps_ns[0]) * 1.e-9
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Offline tracking requires increasing timestamps")
    if vehicle_scans is not None:
        if __package__:
            from .fusion_vehicle_overlap import repair
        else:
            from fusion_vehicle_overlap import repair
        published, tentative, repaired = repair(stamps, published, tentative, vehicle_scans)
    out = [[] for _ in stamps]
    records = defaultdict(dict)
    first = {}
    for i, (_, group, early) in enumerate(zip(stamps, published, tentative, strict=True)):
        seen = set()
        for box in group:
            if box["id"] in seen:
                raise ValueError("Duplicate input track ID")
            seen.add(box["id"])
            # The rigid-body motion prior does not generalize to crossing
            # pedestrians. Retain their measured and predicted track states.
            if box["class_name"] == "pedestrian":
                out[i].append(box.copy())
                continue
            records[box["id"]][i] = box
        for box in early:
            first[box["id"]] = i, box
    stats = dict(backfilled=0, discarded=0, joined=0, interpolated=0)
    if vehicle_scans is not None:
        stats["vehicle_reassignments"] = repaired
    observed = {}
    for key, sequence in records.items():
        samples = [(i, b) for i, b in sequence.items() if not b["coasting"]]
        if not samples:
            continue
        if key in first and first[key][0] < samples[0][0]:
            at, item = first[key]
            samples.insert(0, (at, item))
        observed[key] = samples
    parents = connect(observed, stamps)
    stats["joined"] = len(parents)
    # Chains are acyclic because all links cross forward in observed time.
    for key in parents:
        parent = parents[key]
        while parent in parents:
            parent = parents[parent]
        observed[parent].extend(observed.pop(key))
        for i, box in records.pop(key).items():
            if i not in records[parent] or records[parent][i]["coasting"]:
                records[parent][i] = box
    for key, sequence in records.items():
        if key not in observed:
            continue
        items = sorted(observed[key], key=lambda pair: pair[0])
        if len(items) <= 2 and np.mean([b["confidence"] for _, b in items]) < .85:
            stats["discarded"] += 1
            continue
        for i, box in items:
            if i not in sequence or sequence[i]["coasting"]:
                sequence[i] = dict(box, backfilled=True)
                stats["backfilled"] += 1
        for i, box in sequence.items():
            if i > items[-1][0] and box["confidence"] < .35:
                continue
            new = dict(box, id=key, input_id=box.get("input_id", box["id"]))
            if (items[0][0] <= i <= items[-1][0]
                    and (estimate := fit(stamps, items, stamps[i])) is not None):
                pos, vel = estimate
                if np.linalg.norm(pos - box["center"]) < (.7 if box["class_name"] == "pedestrian" else 1.25):
                    new.update(center=pos.tolist(), velocity=vel[:2].tolist())
            out[i].append(new)
        for (before, a), (after, b) in zip(items, items[1:]):
            duration = stamps[after] - stamps[before]
            if after == before + 1 or duration > 2.:
                continue
            delta = np.subtract(b["center"], a["center"])
            speed = delta[:2] / duration
            pedestrian = a["class_name"] == "pedestrian"
            if np.linalg.norm(speed) > (3. if pedestrian else 22.):
                continue
            for i in range(before + 1, after):
                if i in sequence:
                    continue
                alpha = (stamps[i] - stamps[before]) / duration
                center = np.asarray(a["center"]) + alpha * delta
                source = a if alpha <= .5 else b
                out[i].append(dict(id=key, center=center.tolist(), velocity=speed.tolist(),
                                   orientation_xyzw=source["orientation_xyzw"], size=source["size"],
                                   class_name=source["class_name"], coasting=True, interpolated=True,
                                   confidence=.75 * min(a["confidence"], b["confidence"]),
                                   camera_evidence=[], camera_recovered=False))
                stats["interpolated"] += 1
    stats["pedestrian_velocities"] = refine_pedestrian_velocities(stamps, out)
    return out, stats

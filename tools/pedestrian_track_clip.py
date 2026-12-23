"""Associate a reviewed pedestrian proposal across nearby recorded captures."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .fusion_identity import installed_model, prepare_appearance
    from .pedestrian_label_recovery import measured_pedestrians, prepare_sweeps, proposal_inputs, proposals
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from fusion_identity import installed_model, prepare_appearance
    from pedestrian_label_recovery import measured_pedestrians, prepare_sweeps, proposal_inputs, proposals


CLIP_NS = 1_050_000_000
SKIP_COST = .96
AMBIGUITY_MARGIN = .13


@dataclass(eq=False)
class Observation:
    time: float
    position: np.ndarray
    box: dict
    views: dict
    source_id: str = ""
    candidate: int | None = None
    features: list = field(default_factory=list)


def appearance_similarity(first, second):
    if not first.features or not second.features:
        return None
    similarities = np.asarray(first.features) @ np.asarray(second.features).T
    return float(.5 * (np.median(similarities) + similarities.max()))


def link_cost(history, candidate, *, use_appearance=True):
    last = history[-1]
    dt = candidate.time - last.time
    delta = candidate.position - last.position
    travel = np.linalg.norm(delta[:2])
    height_diff = abs(candidate.box["size"][2] - last.box["size"][2])
    same_id = bool(last.source_id and candidate.source_id == last.source_id)
    if (abs(dt) > 1.08 or travel > .42 + 2.8 * abs(dt) or abs(delta[2]) > .63 or height_diff > .67):
        return None
    similarity = appearance_similarity(history[0], candidate) if use_appearance else None
    if similarity is not None and similarity < .53:
        return None
    if abs(dt) > .76 and not same_id and (similarity is None or similarity < .74):
        return None
    prediction = last.position[:2]
    gate = .55 + 1.6 * abs(dt)
    if len(history) >= 2:
        previous = history[-2]
        velocity = (last.position[:2] - previous.position[:2]) / (last.time - previous.time)
        prediction = prediction + velocity * dt
        gate = .58 + .95 * abs(dt)
    residual = np.linalg.norm(candidate.position[:2] - prediction)
    if residual > gate:
        return None
    handoff = bool(last.views and candidate.views and not (last.views.keys() & candidate.views.keys()))
    if handoff and not same_id:
        if similarity is None and (len(history) < 2 or residual > .30):
            return None
        if similarity is not None and similarity < .72:
            return None
    cost = .66 * (residual / gate) + .16 * height_diff + .10
    if similarity is not None:
        cost += .48 * (.76 - similarity)
    if same_id:
        cost -= .13
    return float(cost)


def associate(anchor, rows, *, use_appearance=True):
    """Compare short paths in one time direction, including paths with missing observations."""
    paths = [(0., [], [anchor])]
    for candidates in rows:
        expanded = []
        for score, choices, history in paths:
            expanded.append((score + SKIP_COST, choices + [None], history))
            for candidate in candidates:
                weight = link_cost(history, candidate, use_appearance=use_appearance)
                if weight is not None:
                    expanded.append((score + weight, choices + [candidate], history + [candidate]))
        paths = sorted(expanded, key=lambda path: path[0])[:64]
    score, choices, _ = paths[0]
    states = []
    uncertain = False
    for index, chosen in enumerate(choices):
        competing = any(path_score - score < AMBIGUITY_MARGIN and other[index] is not None and other[index] is not chosen
                        for path_score, other, _ in paths)
        if competing:
            uncertain = True
        if uncertain:
            states.append((None, "ambiguous_identity"))
        elif chosen is None:
            states.append((None, "no_observation"))
        else:
            states.append((chosen, ""))
    return states


def observation(frame, anchor_time, box, views, **identity):
    pose = frame["world_from_lidar"]
    center = pose[:3, :3] @ box["center"] + pose[:3, 3]
    return Observation((frame["timestamp_ns"] - anchor_time) * 1.e-9, center, box, views, **identity)


def camera_views(frame, box):
    channels = {camera["camera_id"] for camera in frame["cameras"]}
    return {hit["camera"]: tuple(hit["bounds"]) for hit in box.get("camera_evidence", [])
            if hit["camera"] in channels and hit["score"] >= .50 and hit["iou"] >= .35}


def add_recovered(frame, observations, candidate):
    """Merge views only when both cuboids explain the detections in both cameras."""
    camera = next(iter(candidate.views))
    cameras = {row["camera_id"]: row for row in frame["cameras"]}
    for existing in observations:
        if (existing.candidate is None or camera in existing.views or
                np.linalg.norm(existing.position[:2] - candidate.position[:2]) > .40 or
                abs(existing.position[2] - candidate.position[2]) > .38):
            continue
        new_projection = image_box(existing.box, cameras[camera])
        if new_projection is None or overlap(new_projection, candidate.views[camera]) < .60:
            continue
        if all((rectangle := image_box(candidate.box, cameras[channel])) is not None
               and overlap(rectangle, bounds) >= .60 for channel, bounds in existing.views.items()):
            existing.views.update(candidate.views)
            return
    observations.append(candidate)


def extract_features(net, frames, by_position):
    feature_frames = []
    for position, observations in by_position.items():
        rectangles = defaultdict(set)
        for item in observations:
            for channel, bounds in item.views.items():
                rectangles[channel].add(bounds)
        cameras = [dict(camera, detections=[dict(class_name="pedestrian", bbox_xyxy=rect)
                                            for rect in sorted(rectangles[camera["camera_id"]])])
                   for camera in frames[position]["cameras"] if camera["camera_id"] in rectangles]
        feature_frames.append(dict(cameras=cameras))
    count = prepare_appearance(feature_frames, net)
    for observations, frame in zip(by_position.values(), feature_frames, strict=True):
        indexed = {camera["camera_id"]: camera["person_features"] for camera in frame["cameras"]}
        for item in observations:
            item.features = [indexed[channel][rect] for channel, rect in item.views.items()
                             if rect in indexed.get(channel, {})]
    return count


def label_observation(box):
    direct = not any(box.get(key) for key in (
        "frustum", "camera_recovered", "previous_sweep", "vehicle_surface", "temporal_support",
    )) and "sparse_probability" not in box and not (box.get("stationary_relink") or {}).get("weak_support")
    return direct or (box.get("camera_evidence") and max(box.get("lidar_returns", 0), box.get("detail_returns", 0),
                                              (box.get("ray_support") or {}).get("surface", 0)) >= 3)


def collect_observations(run, frame, history, cases, anchor_time, seed=None):
    measured = measured_pedestrians(run, frame)
    observations = [observation(frame, anchor_time, box, camera_views(frame, box),
                                source_id=str(box["id"]) if label_observation(box) else "")
                    for box in measured]
    if seed is not None:
        observations.insert(0, seed)
    if cases:
        sweeps = prepare_sweeps(frame, history)
        for index, (capture, gap) in cases:
            if seed is not None and (index == seed.candidate or gap["camera"] in seed.views):
                continue
            camera, detection, _ = proposal_inputs(run, frame, capture, gap, measured)
            _, _, box = proposals(frame, sweeps, camera, detection, measured)
            if box is not None:
                add_recovered(frame, observations, observation(frame, anchor_time, box,
                              {gap["camera"]: tuple(gap["bounds"])}, candidate=index))
    return observations


def clip_observations(run, frames, histories, cases, position, selected, box):
    anchor_time = frames[position]["timestamp_ns"]
    capture, gap = cases[selected]
    anchor = observation(frames[position], anchor_time, box, {gap["camera"]: tuple(gap["bounds"])}, candidate=selected)
    by_frame = defaultdict(list)
    for index, (capture, gap) in enumerate(cases):
        by_frame[capture["frame_index"]].append((index, (capture, gap)))
    neighbors = {}
    for index, frame in enumerate(frames):
        if abs(frame["timestamp_ns"] - anchor_time) <= CLIP_NS:
            neighbors[index] = collect_observations(run, frame, histories[index], by_frame[frame["index"]],
                                                     anchor_time, anchor if index == position else None)
    return anchor, neighbors


def infer_track(anchor, neighbors, position, *, use_appearance=True):
    states = {position: (anchor, "")}
    for direction in (-1, 1):
        positions = sorted((i for i in neighbors if (i - position) * direction > 0), reverse=direction < 0)
        states.update(zip(positions, associate(anchor, [neighbors[i] for i in positions],
                                               use_appearance=use_appearance), strict=True))
    # A single proposal can extend one existing ID. Leave conflicting observed IDs to the reviewer.
    ids = {picked.source_id for picked, _ in states.values() if picked is not None and picked.source_id}
    linked_id = next(iter(ids)) if len(ids) == 1 else ""
    if len(ids) > 1:
        for index in states:
            if index != position:
                states[index] = (None, "conflicting_track_ids")
    return states, linked_id


def build_clip(run, frames, histories, cases, position, selected, box, appearance_model):
    anchor, neighbors = clip_observations(run, frames, histories, cases, position, selected, box)
    net = installed_model(appearance_model)
    appearance = (net is not None and extract_features(net, frames, neighbors) > 0 and bool(anchor.features)
                  and any(item.features for i, items in neighbors.items() if i != position for item in items))
    states, linked_id = infer_track(anchor, neighbors, position, use_appearance=appearance)
    rows = []
    for index, (picked, reason) in sorted(states.items()):
        frame = frames[index]
        entry = dict(frame=frame["frame"], timestamp_ns=frame["timestamp_ns"])
        if picked is not None and picked.candidate is not None:
            entry.update(candidate_index=picked.candidate, proposal=picked.box, cameras=sorted(picked.views))
        elif picked is not None and picked.source_id:
            entry.update(track_id=picked.source_id)
        else:
            entry.update(reason=reason or "existing_weak_box")
        rows.append(entry)
    return dict(frames=rows, linked_track_id=linked_id, appearance=appearance)

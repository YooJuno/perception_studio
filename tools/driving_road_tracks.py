"""Associate static roadside targets across a calibrated recording, without assuming a map."""
from dataclasses import dataclass
from itertools import groupby
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .driving_road_text import consensus
else:
    from driving_road_text import consensus


@dataclass
class Sight:
    index: int
    time: int
    ordinal: int
    kind: str
    center: np.ndarray
    ray: np.ndarray
    scale: np.ndarray
    cluster: np.ndarray | None
    ego: np.ndarray
    state: str
    reading: str


def observations(frame, camera, objects):
    """Calibrated camera at exposure time in a common world frame."""
    if not objects:
        return []
    pose = frame["world_from_ego"]
    world = frame["world_from_lidar"] @ np.linalg.inv(camera["T_camera_source"])
    origin = world[:3, 3]
    k = camera["K"]
    back = world[:3, :3] @ np.linalg.inv(k)
    result = []
    for ordinal, hit in enumerate(objects):
        x, y, r, b = hit["bounds"]
        ray = back @ [(x+r)*.5, (y+b)*.5, 1.]
        norm = np.linalg.norm(ray)
        scale = np.array([(r-x)/k[0, 0], (b-y)/k[1, 1]]) / norm
        cluster = pose[:3, :3] @ hit["ego_xyz"] + pose[:3, 3] if "ego_xyz" in hit else None
        result.append(Sight(frame["index"], int(camera["timestamp_ns"]), ordinal, hit["kind"],
                            origin, ray/norm, scale, cluster, pose, hit.get("state", ""), hit.get("reading", "")))
    return result


def intersect(views, *, minimum_spread=.00045):
    """Least-squares intersection of world rays. Minimize squared distances perpendicular to each ray."""
    rays = np.array([v.ray for v in views])
    axes = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    normal = axes.sum(axis=0)
    if np.linalg.eigvalsh(normal)[0] < minimum_spread * len(views):
        return None
    centers = np.array([v.center for v in views])
    return np.linalg.solve(normal, np.einsum("nij,nj->i", axes, centers))


def residual(sight, world):
    delta = world - sight.center
    distance = sight.ray @ delta
    if not 2. < distance < 130.:
        return np.inf
    xyz = (world - sight.ego[:3, 3]) @ sight.ego[:3, :3]
    if not (.85 if sight.kind == "signal" else .25) <= xyz[2] <= 12.:
        return np.inf
    error = np.linalg.norm(delta - sight.ray * distance)
    tolerance = .06 + distance*(.0015 + .22 * np.sqrt(sight.scale.prod()))
    if sight.cluster is not None:
        if np.linalg.norm(world - sight.cluster) > .5 + .02 * distance:
            return np.inf
    return float(error/tolerance)


def pair_cost(history, new):
    old = history[-1]
    elapsed = (new.time - old.time) * 1e-9
    if new.kind != old.kind or not 0. < elapsed <= 1.15:
        return np.inf
    delta = new.center - old.center
    shift = np.linalg.norm(delta)
    if shift > 30.:
        return np.inf
    # At a stop the bearing is observable but a depth estimate from the camera is ill-conditioned.
    angle = np.linalg.norm(old.ray - new.ray)
    if shift < .08 and old.cluster is None and new.cluster is None:
        error = angle / (.002 + .24*min(np.sqrt(new.scale.prod()), np.sqrt(old.scale.prod())))
        ratio = 1.
    else:
        views = history[-4:] + [new]
        clusters = [v.cluster for v in views if v.cluster is not None]
        if clusters:
            world = np.median(clusters, axis=0)
        else:
            world = intersect(views, minimum_spread=.000004)
        if world is None:
            if shift > .65:
                return np.inf
            ratio = 1.
            error = angle / (.003 + .25 * np.sqrt(old.scale.prod()))
        else:
            error = max(residual(v, world) for v in views)
            if error > 1.:
                return np.inf
            ratio = np.linalg.norm(world - new.center) / np.linalg.norm(world - old.center)
    size = np.max(np.abs(np.log(new.scale * ratio / old.scale)))
    if size > .56 or error > 1.:
        return np.inf
    return .57*error + .35*size/.56 + .08*elapsed


def associate(sights):
    """Stable IDs are computed in capture order, independent of the user's review start frame."""
    tracks = []
    active = []
    for _, group in groupby(sorted(sights, key=lambda v: (v.index, v.ordinal)), key=lambda v: v.index):
        hits = list(group)
        active = [seq for seq in active if 0 < hits[0].time - seq[-1].time <= 1_150_000_000]
        # Bound work on high-rate recordings with many isolated proposals.
        active = active[-192:]
        used = set()
        if active:
            cost = np.array([[pair_cost(seq, h) for h in hits] for seq in active])
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 2.))
            for i, j in zip(rows, cols):
                if not np.isfinite(cost[i, j]):
                    continue
                # Decline an ambiguous crossing even if only one assignment is left.
                if min(np.min(np.delete(cost[i], j), initial=np.inf),
                       np.min(np.delete(cost[:, j], i), initial=np.inf)) <= cost[i, j] + .075:
                    continue
                active[i].append(hits[j])
                used.add(j)
        for j, hit in enumerate(hits):
            if j not in used:
                tracks.append([hit])
                active.append(tracks[-1])
    return tracks


def describe(sights):
    """Do not infer missing classes, colors, range from stationary rays, or unseen boxes."""
    result = []
    for seq in associate(sights):
        if len(seq) < 3:
            continue
        world = intersect(seq)
        measured = [v.cluster for v in seq if v.cluster is not None]
        if len(measured) >= 2:
            world = np.median(measured, axis=0)
        if world is not None and max(residual(v, world) for v in seq) > 1.:
            world = None
        rows = []
        for v in seq:
            row = dict(index=v.index, ordinal=v.ordinal, state=v.state, reading=v.reading)
            if world is not None:
                xyz = (world - v.ego[:3, 3]) @ v.ego[:3, :3]
                row.update(ego_xyz=xyz.tolist(), range_m=float(np.linalg.norm(xyz[:2])))
            rows.append(row)
        source = "bearing" if world is None else "lidar" if len(measured) >= 2 else "triangulated"
        result.append(dict(id=len(result)+1, kind=seq[0].kind, source=source, measured=len(measured),
                           label=consensus(v.reading for v in seq) if seq[0].kind == "sign" else None, views=rows))
    return result


def track_history(track):
    """Summarize sightings in order without propagating a lamp color or OCR across frames."""
    label = (track["label"] or {}).get("text", "")
    entries = []
    for view in track["views"]:
        if track["kind"] == "signal":
            state = view["state"]
        elif label and view["reading"]:
            state = "matched" if view["reading"] == label else "conflict"
        else:
            state = "unknown"
        entries.append(dict(index=view["index"], state=state))
    return dict(id=track["id"], kind=track["kind"], text=label, views=entries)


def write_links(output, sights, atomic_json, events=(), *, histories=None):
    """Publish neighbors after the final frame. Frame files stay consumable during the initial pass."""
    links = {}
    tracks = describe(sights)
    for track in tracks:
        if histories is not None:
            histories.append(track_history(track))
        views = track["views"]
        for i, view in enumerate(views):
            link = dict(id=track["id"], source=track["source"], measured=track["measured"],
                        position=i+1, count=len(views))
            if track["label"]:
                link["label"] = track["label"]
            if i:
                link["previous"] = views[i-1]["index"]
            if i+1 < len(views):
                link["next"] = views[i+1]["index"]
            if "range_m" in view:
                link.update(ego_xyz=view["ego_xyz"], range_m=view["range_m"])
            links.setdefault(view["index"], {})[view["ordinal"]] = link
    seen_labels = set()
    first_read = set()
    for index, by_object in sorted(links.items()):
        path = output / "frames" / f"{index}.json"
        frame = json.loads(path.read_text(encoding="utf-8"))
        for ordinal, link in by_object.items():
            hit = frame["objects"][ordinal]
            hit["link"] = link
            if ("label" in link and link["id"] not in seen_labels
                    and link["label"]["text"] == hit.get("reading")):
                seen_labels.add(link["id"])
                first_read.add(index)
        atomic_json(path, frame)
    for event in events:
        if event["index"] in first_read:
            event["kinds"].append("text")
    return dict(road_tracks=len(tracks), linked_boxes=sum(map(len, links.values())),
                triangulated_tracks=sum(t["source"] == "triangulated" for t in tracks),
                text_tracks=sum(bool(t["label"]) for t in tracks),
                lidar_tracks=sum(t["source"] == "lidar" for t in tracks))

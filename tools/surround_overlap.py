"""Review simultaneous overlap between calibrated surround cameras on nuScenes Mini."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .fusion_comparison import CATEGORY
    from .nuscenes_download import install_lock
    from .perception_data import nusc
    from .surround_depth import load_scan
    from .surround_filter import Tracker
    from .surround_observations import detect_all, merge_observations, observations
else:
    from fusion_comparison import CATEGORY
    from nuscenes_download import install_lock
    from perception_data import nusc
    from surround_depth import load_scan
    from surround_filter import Tracker
    from surround_observations import detect_all, merge_observations, observations

PAIR_NAMES = [
    ("CAM_FRONT", "CAM_FRONT_LEFT"),
    ("CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_FRONT_LEFT", "CAM_BACK_LEFT"),
    ("CAM_FRONT_RIGHT", "CAM_BACK_RIGHT"),
    ("CAM_BACK_LEFT", "CAM_BACK"),
    ("CAM_BACK_RIGHT", "CAM_BACK"),
]
OUTCOMES = ("joined", "split", "one_view", "missing")
CORNERS = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])


def match_cost(cost, gate):
    if cost.size == 0:
        return []
    a, b = linear_sum_assignment(np.where(gate, cost, 1e6))
    return [(int(i), int(j)) for i, j in zip(a, b) if gate[i, j]]


def projects_into(point, target, projection, ground):
    height = .85 if target["kind"] == "person" else .75
    uvz = projection @ [*point["xy"], ground + height, 1.]
    if uvz[2] < .5:
        return False
    box = np.asarray(target["views"][0]["box"])
    margin = .25*(box[2:]-box[:2])
    uv = uvz[:2]/uvz[2]
    return bool(np.all(uv >= box[:2]-margin) and np.all(uv <= box[2:]+margin))


def pair_merge(raw, pairs, projections=None, ground=0.):
    """One-to-one observations per pair, then join only mutually compatible groups."""
    if len(raw) < 2:
        return raw
    xy = np.asarray([r["xy"] for r in raw])
    distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    support = [r["views"][0].get("support", frozenset()) for r in raw]
    by_camera = defaultdict(list)
    for i, row in enumerate(raw):
        by_camera[row["views"][0]["camera"]].append(i)
    compatible = set()
    edges = []
    for a, b in pairs:
        left, right = by_camera[a], by_camera[b]
        cost = distances[np.ix_(left, right)]
        valid = np.zeros_like(cost, bool)
        for i, l in enumerate(left):
            for j, r in enumerate(right):
                if raw[l]["kind"] != raw[r]["kind"]:
                    continue
                limit = .8 if raw[l]["kind"] == "person" else 2.2
                common = len(support[l] & support[r])
                coverage = common / max(1, min(len(support[l]),len(support[r])))
                strong = common >= 3 and coverage >= .5
                if cost[i,j] >= limit * (1.6 if strong else 1.):
                    continue
                if projections is not None and not strong:
                    if not (projects_into(raw[l],raw[r],projections[b],ground) and
                            projects_into(raw[r],raw[l],projections[a],ground)):
                        continue
                valid[i,j] = True
                compatible.add((min(l,r),max(l,r)))
                cost[i,j] = cost[i,j]/limit - (coverage if strong else 0.)
        for i, j in match_cost(cost, valid):
            edges.append((cost[i,j],left[i],right[j]))
    owners = list(range(len(raw)))
    groups = {i:[i] for i in owners}
    for _, i, j in sorted(edges):
        a, b = owners[i], owners[j]
        if a == b:
            continue
        # Require every observation across the groups to be compatible. This
        # also prevents linking two observations from the same camera.
        if not all((min(k,l),max(k,l)) in compatible for k in groups[a] for l in groups[b]):
            continue
        for member in groups[b]:
            owners[member] = a
        groups[a].extend(groups.pop(b))
    merged = []
    for indices in groups.values():
        members = sorted((raw[i] for i in indices), key=lambda obj: -obj["views"][0]["score"])
        rep = next((o for o in members if "returns" in o["views"][0]),members[0])
        merged.append(dict(rep, views=[obj["views"][0] for obj in members]))
    return sorted(merged, key=lambda o: -o["views"][0]["score"])


def project_reference(annotation, camera, camera_from_world):
    w,l,h = annotation["size"]
    matrix = np.asarray(nusc._rotation_matrix(annotation["rotation"])).reshape(3,3)
    corners = CORNERS * [l,w,h] @ matrix.T + annotation["translation"]
    xyz = corners @ camera_from_world[:3,:3].T + camera_from_world[:3,3]
    if np.any(xyz[:,2] < .5):
        return None
    uv = xyz @ np.asarray(camera["K"]).T
    pixels = uv[:,:2] / uv[:,2:]
    a,b = pixels.min(axis=0),pixels.max(axis=0)
    width,height = camera["image_size"]
    extent = b-a
    if np.any(extent < 8):
        return None
    mid = (a+b)*.5
    margin = np.minimum(mid/np.array([width,height]),1-mid/np.array([width,height]))
    clip_a,clip_b = np.maximum(a,0),np.minimum(b,[width,height])
    if margin.min() < .02 or np.prod(np.maximum(0,clip_b-clip_a)) < .6*np.prod(extent):
        return None
    return np.r_[clip_a,clip_b]


def ious(a, b):
    intersection = np.maximum(np.minimum(a[:,None,2:],b[None,:,2:]) -
                              np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(axis=2)
    areas = (a[:,2:]-a[:,:2]).prod(axis=1)
    other = (b[:,2:]-b[:,:2]).prod(axis=1)
    return intersection / np.maximum(areas[:,None]+other[None,:]-intersection, 1e-9)


def associate_view(reference, observations):
    if not len(reference) or not len(observations):
        return {}
    scores = ious(np.array([a["box"] for a in reference]), np.array([b["box"] for b in observations]))
    same_kind = np.array([a["kind"] for a in reference])[:,None] == np.array([b["kind"] for b in observations])[None,:]
    return {reference[i]["ref"]: dict(observations[j], iou=float(scores[i,j]))
            for i,j in match_cost(1 - scores, (scores >= .25) & same_kind)}


def frame_views(tracks):
    groups = [dict() for _ in range(6)]
    for t in tracks:
        for view in t["views"]:
            camera = view["camera"]
            groups[camera][t["id"]] = dict(id=t["id"], kind=t["kind"], box=view["box"], camera=camera)
    return groups


def outcome(left, right):
    if left is None or right is None:
        return "missing" if left is None and right is None else "one_view"
    return "joined" if left["id"] == right["id"] else "split"


def conflict_cases(assigned, left, right):
    """Show each pair of different label identities once across both methods."""
    conflicts = set()
    for views in assigned.values():
        left_ids = {hit["id"]: ref for ref, hit in views[left].items()}
        right_ids = {hit["id"]: ref for ref, hit in views[right].items()}
        conflicts.update((left_ids[i], right_ids[i]) for i in left_ids.keys() & right_ids.keys()
                         if left_ids[i] != right_ids[i])
    for a, b in sorted(conflicts):
        modes = {}
        for method, views in assigned.items():
            guesses = [views[left].get(a), views[right].get(b)]
            status = outcome(*guesses)
            status = {"joined": "merged_different", "split": "separate"}.get(status, status)
            modes[method] = dict(outcome=status, observations=guesses)
        yield (a, b), modes


def audit(home, source, output):
    data = source.read_bytes()
    doc = json.loads(data)
    rows = doc["frames"]
    if doc["type"] != "SurroundTracking" or doc["schema_version"] != 2 or len(rows) != 404:
        raise ValueError("Run sensor tracking on all 404 nuScenes Mini keyframes")
    root = home / "datasets/nuscenes-mini/raw"
    meta = root / "v1.0-mini"
    raw = home / "surround-tracking"
    categories = {r["token"]:CATEGORY.get(r["name"]) for r in nusc._records(meta/"category.json")}
    kinds = {r["token"]:categories[r["category_token"]] for r in nusc._records(meta/"instance.json")}
    samples = defaultdict(list)
    for a in nusc._records(meta/"sample_annotation.json"):
        label = kinds[a["instance_token"]]
        if label in ("car","pedestrian") and a["visibility_token"] in ("3","4"):
            samples[a["sample_token"]].append((a, "person" if label == "pedestrian" else "car"))
    models = ("fusion","paired")
    totals = {str(r):{m:Counter() for m in models} for r in (15,30)}
    pair_counts = {str(r):{m:[Counter() for _ in PAIR_NAMES] for m in models} for r in (15,30)}
    cases = {"15":[], "30":[]}
    current = ""
    cv2.setNumThreads(3)
    with install_lock(raw / ".lock"):
        frames, _ = detect_all(raw,root)
        for index,(frame,row) in enumerate(zip(frames,rows,strict=True)):
            if frame["scene"] != row["scene"] or frame["sample_token"] != row["sample"]:
                raise ValueError("Tracking and the camera sequence differ")
            cameras = frame["cameras"]
            channels = [c["camera_id"] for c in cameras]
            if channels != [c["name"] for c in row["cameras"]]:
                raise ValueError("Unexpected camera ordering")
            pairs = [(channels.index(a), channels.index(b)) for a,b in PAIR_NAMES]
            if current != row["scene"]:
                tracker = {k:Tracker(False) for k in models}
                current = row["scene"]
                first = row["timestamp_ns"]
            now = (row["timestamp_ns"] - first)*1e-9
            obs = observations(frame, load_scan(frame), raw_only=True)
            lidar_from_world = np.linalg.inv(frame["world_from_lidar"])
            poses = [np.asarray(c["T_camera_source"])@lidar_from_world for c in cameras]
            projections = [np.asarray(cam["K"])@pose[:3] for cam,pose in zip(cameras,poses,strict=True)]
            ground = frame["world_from_ego"][2][3]
            matches = {
                "fusion":frame_views(tracker["fusion"].step(now, merge_observations(obs))),
                "paired":frame_views(tracker["paired"].step(now, pair_merge(obs,pairs,projections,ground))),
            }
            if frame_views(row["depth_kf"]) != matches["fusion"]:
                raise ValueError("The cached detector observations differ from the saved Fusion KF report. Run sensor tracking again.")
            projected = [{} for _ in cameras]
            distance = {}
            for annotation,kind in samples[row["sample"]]:
                ref = annotation["instance_token"]
                distance[ref] = np.linalg.norm(np.asarray(annotation["translation"][:2])-row["ego"][:2])
                if distance[ref] > 30:
                    continue
                for v,(cam,pose) in enumerate(zip(cameras,poses,strict=True)):
                    box = project_reference(annotation,cam,pose)
                    if box is not None:
                        projected[v][ref] = dict(ref=ref,kind=kind,box=box.tolist())
            assigned = {m:[associate_view(list(p.values()), list(v.values()))
                           for p,v in zip(projected, views, strict=True)]
                        for m,views in matches.items()}
            for pair_id,(left,right) in enumerate(pairs):
                a,b = projected[left],projected[right]
                for ref in sorted(a.keys() & b.keys()):
                    pair = [a[ref]["box"],b[ref]["box"]]
                    guesses = {m:[assigned[m][left].get(ref),assigned[m][right].get(ref)] for m in models}
                    item = dict(index=index, scene=row["scene"], sample=row["sample"], ref=ref,
                                kind=a[ref]["kind"], pair=pair_id, views=[left,right], reference=pair,
                                mode={m:dict(outcome=outcome(*guesses[m]),observations=guesses[m]) for m in models})
                    for radius in (15,30):
                        if distance[ref] > radius:
                            continue
                        for m in models:
                            status = item["mode"][m]["outcome"]
                            totals[str(radius)][m][status] += 1
                            pair_counts[str(radius)][m][pair_id][status] += 1
                        cases[str(radius)].append(item)
                for (u, v), modes in conflict_cases(assigned, left, right):
                    item = dict(index=index, scene=row["scene"], sample=row["sample"], pair=pair_id,
                                views=[left,right], references=[u,v], reference=[a[u]["box"],b[v]["box"]], mode=modes)
                    for radius in (15,30):
                        if max(distance[u],distance[v]) > radius:
                            continue
                        for m, mode in modes.items():
                            if mode["outcome"] == "merged_different":
                                totals[str(radius)][m]["merged_different"] += 1
                                pair_counts[str(radius)][m][pair_id]["merged_different"] += 1
                        cases[str(radius)].append(item)
            if (index+1) % 20 == 0:
                print(f"Comparing overlap {index+1}/{len(rows)}", flush=True)
    result = dict(type="SurroundOverlap",schema_version=2,source_sha256=sha256(data).hexdigest(),
                  pairs=PAIR_NAMES,metrics=totals,pair_metrics=pair_counts,cases=cases)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work)/"result"
        stage.mkdir()
        (stage/"report.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":")))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    audit(args.home,args.source,args.output)

"""TrackEval adapter for class-aware horizontal center matching on nuScenes."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


CHI_SQUARE_95_POSITION = 5.991464547107979
MAX_UNCERTAINTY_CASES = 100
DETECTION_TRACKING_METHODS = ("lidar_box_kf", "fused_box_kf", "confirmed_box_kf", "confirmed_box_ekf")


def position_uncertainty(track, reference_xy):
    """Score XY error against the posterior or prediction covariance in world coordinates."""
    xx, xy, yy = track["position_covariance"]
    variances, axes = np.linalg.eigh([[xx, xy], [xy, yy]])
    if not np.all(np.isfinite(variances)) or variances[0] <= 0:
        raise ValueError("Expected a positive-definite tracking position covariance")
    delta = np.subtract(reference_xy, track["xy"])
    nees = float(np.sum((axes.T @ delta)**2 / variances))
    axes_m = np.sqrt(CHI_SQUARE_95_POSITION * variances[::-1]).tolist()
    angle = float(np.arctan2(axes[1, 1], axes[0, 1]))
    return nees, axes_m, angle


def match_centers(targets, predictions, previous=None):
    """Match same-class XY centers within 2 m, preferring surviving track IDs."""
    distances = np.zeros((len(targets), len(predictions)))
    if not targets or not predictions:
        return distances, distances.copy(), []
    distances = cdist([row["xy"] for row in targets], [row["xy"] for row in predictions])
    same = np.equal.outer([row["kind"] for row in targets], [row["kind"] for row in predictions])
    similarity = np.where(same, np.maximum(0., 1. - distances / 4.), 0.)
    priority = 0 if previous is None else np.equal.outer(
        np.asarray([previous.get(row["id"]) for row in targets], dtype=object),
        np.asarray([row["id"] for row in predictions], dtype=object))
    cost = np.where(similarity >= .5 - np.finfo(float).eps, similarity + priority * 1000, 0.)
    matches = [(i, j) for i, j in zip(*linear_sum_assignment(-cost)) if cost[i, j] > 0]
    return distances, similarity, matches



def occlusion_segments(entries):
    """Consecutive in-range labels, >=60% visible at both ends, <=40% at least once."""
    before = previous = None
    low = 0
    for index, level, match in entries:
        if previous is None or index != previous + 1 or level not in ("1", "2", "3", "4"):
            before, low = None, 0
        previous = index
        if level in ("3", "4"):
            if before is not None and low:
                yield before, (index, match), low
            before, low = (index, match), 0
        elif level == "1":
            low += 1


def occlusion_review(sequences):
    events = []
    total = observed = 0
    for entries in sequences.values():
        for (start, prior), (index, match), low in occlusion_segments(entries):
            total += 1
            if prior is None:
                continue
            observed += 1
            if match is not None:
                old_id, old_cam = prior
                ident, cam = match
                events.append(dict(before=start, index=index, low=low, old_id=old_id, id=ident,
                                   old_camera=old_cam, camera=cam, switched=old_id != ident))
    events.sort(key=lambda e: (not e["switched"], e["index"]))
    return dict(total=total, observed_before=observed, observed_both=len(events),
                retained=sum(not e["switched"] for e in events), events=events)


def crossings(sequences):
    """Score the same annotated view changes for every model, including unobserved ends."""
    events = []
    for entries in sequences.values():
        for (i, t, a, first), (j, u, b, last) in zip(entries, entries[1:]):
            if j != i+1 or not 0 < u-t <= 750_000_000 or a is None or b is None or a["camera"] == b["camera"]:
                continue
            missing = first is None or last is None
            events.append(dict(before=i, index=j, old_camera=a["camera"], camera=b["camera"],
                               old_uv=a["uv"], uv=b["uv"], old_id=first, id=last,
                               switched=not missing and first != last))
    events.sort(key=lambda e: (not e["switched"], e["id"] is not None, e["old_id"] is None, e["index"]))
    missing = sum(e["old_id"] is None or e["id"] is None for e in events)
    switched = sum(e["switched"] for e in events)
    return dict(total=len(events), retained=len(events)-missing-switched, switched=switched,
                missing=missing, events=events)


def evaluate(frames, method, radius, endpoint_labels=None, *, frame_counts=None, frame_objects=None, include_hota=False):
    from trackeval.metrics import CLEAR, Identity
    sequences = defaultdict(list)
    transitions = defaultdict(list)
    config = {"THRESHOLD": .5, "PRINT_CONFIG": False}
    clear, identity = CLEAR(config), Identity(config)
    results, identities = {}, {}
    if include_hota:
        from trackeval.metrics import HOTA
        hota, associations = HOTA(), {}
    errors = []
    speeds = []
    moving_pairs = false_stops = 0
    events = []
    handoffs = retained = 0
    parked_count = parked_pairs = 0
    drift = []
    uncertainty = {name: dict(count=0, inside=0) for name in ("observed", "coasting")}
    outside = []
    scenes = defaultdict(list)
    for i, frame in enumerate(frames):
        scenes[frame["scene"]].append(i)
    for name, indices in scenes.items():
        ids = {"gt": {}, "tracker": {}}
        data = dict(num_timesteps=len(indices), gt_ids=[], tracker_ids=[], similarity_scores=[])
        previous, last = {}, {}
        switches = 0
        for index in indices:
            f = frames[index]
            def subset(label, rows):
                group = [row for row in rows if np.linalg.norm(np.subtract(row["xy"], f["ego"][:2])) <= radius]
                lookup = ids[label]
                data[label + "_ids"].append(np.array([lookup.setdefault(o["id"], len(lookup)) for o in group], dtype=int))
                return group
            gt, tracks = subset("gt", f["gt"]), subset("tracker", f[method])
            observed = {}
            matched_views = {}
            matched = 0
            changed_ids = {}
            parked_count += sum(o["kind"] == "car" and o["parked"] for o in gt)
            d, sim, pairs = match_centers(gt, tracks, previous)
            if gt and tracks:
                previous = {}
                for i, j in pairs:
                    matched += 1
                    token, track = gt[i]["id"], tracks[j]
                    ident = track["id"]
                    cam = track["views"][0]["camera"] if track["views"] else None
                    measured = not track.get("coasting", cam is None)
                    previous[token] = ident
                    for view in track["views"]:
                        matched_views[token, view["camera"]] = ident
                    if cam is not None:
                        observed[token] = (ident, cam)
                        if endpoint_labels is not None:
                            endpoint_labels[index, ident] = token
                    errors.append(float(d[i, j]))
                    if "position_covariance" in track:
                        reference_xy = gt[i]["xy"]
                        nees, axes, angle = position_uncertainty(track, reference_xy)
                        state = "observed" if measured else "coasting"
                        counts = uncertainty[state]
                        counts["count"] += 1
                        if nees <= CHI_SQUARE_95_POSITION:
                            counts["inside"] += 1
                        else:
                            outside.append(dict(index=index, id=ident, camera=cam, nees=nees, coasting=not measured,
                                                error_m=float(d[i, j]), center=track["xy"],
                                                reference=reference_xy, axes_m=axes, angle_rad=angle))
                    if token in last:
                        before, old_id, old_cam, was_parked, old_center, was_measured = last[token]
                        switched = old_id != ident
                        switches += int(switched)
                        if switched and frame_objects is not None:
                            changed_ids[token] = ident
                        transfer = index == before + 1 and None not in (old_cam, cam) and old_cam != cam
                        velocity = track.get("velocity")
                        if (velocity is not None and gt[i]["kind"] == "car" and not gt[i]["parked"] and not was_parked and
                                not switched and index == before + 1 and was_measured and measured):
                            dt = (f["timestamp_ns"]-frames[before]["timestamp_ns"])*1e-9
                            speed_gt = np.linalg.norm(np.subtract(gt[i]["xy"],old_center))/dt
                            if speed_gt > 1.:
                                moving_pairs += 1
                                false_stops += int(np.linalg.norm(velocity) <= .5)
                        if (velocity is not None and gt[i]["kind"] == "car" and gt[i]["parked"] and was_parked and
                                not switched and index == before + 1 and was_measured and measured):
                            parked_pairs += 1
                            speed = float(np.linalg.norm(velocity))
                            speeds.append(speed)
                            if speed > .5:
                                drift.append(dict(index=index, before=before, old_id=old_id, id=ident,
                                                  camera=cam, old_camera=old_cam, speed=speed))
                        if transfer:
                            handoffs += 1
                            retained += int(not switched)
                        if switched or transfer:
                            events.append(dict(index=index, before=before, old_id=old_id, id=ident,
                                               camera=cam, old_camera=old_cam, switched=switched, transfer=transfer))
                    last[token] = (index, ident, cam, gt[i]["parked"], gt[i]["xy"], measured)
            for obj in gt:
                token = obj["id"]
                if "reference" in obj and obj["visibility"] in ("3", "4"):
                    ref = obj["reference"]
                    matched_id = matched_views.get((token, ref["camera"])) if ref else None
                    transitions[name, token].append((index, f["timestamp_ns"], ref, matched_id))
                sequences[name, token].append((index, obj.get("visibility"), observed.get(token)))
            data["similarity_scores"].append(sim)
            if frame_counts is not None:
                frame_counts[index] = dict(matched=matched, missed=len(gt)-matched, false_positives=len(tracks)-matched)
            if frame_objects is not None:
                matched_targets = {i for i, _ in pairs}
                matched_tracks = {j for _, j in pairs}
                frame_objects[index] = dict(missed={row["id"]: row["kind"] for i, row in enumerate(gt) if i not in matched_targets},
                                            extras=[row for j, row in enumerate(tracks) if j not in matched_tracks],
                                            switched=changed_ids,
                                            matches={gt[i]["id"]: tracks[j]["id"] for i, j in pairs})
        for label, lookup in ids.items():
            data["num_" + label + "_ids"] = len(lookup)
            data["num_" + label + "_dets"] = sum(map(len, data[label + "_ids"]))
        results[name] = clear.eval_sequence(data)
        identities[name] = identity.eval_sequence(data)
        if include_hota:
            associations[name] = hota.eval_sequence(data)
        if switches != results[name]["IDSW"]:
            raise ValueError("Track event review differs from TrackEval")
    clr = clear.combine_sequences(results)
    ids = identity.combine_sequences(identities)
    scores = dict(crossings=crossings(transitions), occlusion=occlusion_review(sequences), moving_pairs=moving_pairs, false_stops=false_stops, median_position_m=float(np.median(errors)) if errors else None,
                median_parked_mps=float(np.median(speeds)) if speeds else None,
                idf1=float(ids["IDF1"]), switches=int(clr["IDSW"]), matched=int(clr["CLR_TP"]),
                identity_tp=int(ids["IDTP"]), identity_fp=int(ids["IDFP"]), identity_fn=int(ids["IDFN"]),
                missed=int(clr["CLR_FN"]), false_positives=int(clr["CLR_FP"]),
                handoffs=handoffs, retained=retained, events=events, parked_boxes=parked_count,
                parked_pairs=parked_pairs, parked_drift=len(drift),
                drift=sorted(drift, key=lambda event: -event["speed"]))
    if include_hota:
        scores["hota"] = float(hota.combine_sequences(associations)["HOTA"].mean())
    if any("position_covariance" in track for frame in frames for track in frame[method]):
        outside.sort(key=lambda case: -case["nees"])
        scores["uncertainty"] = dict(**uncertainty, events=outside[:MAX_UNCERTAINTY_CASES])
    return scores


def review_links(frames, radius, endpoint_labels):
    # Assess links against KF matches prior to relabeling, so ID continuity cannot
    # influence which reference object is chosen at a contested endpoint.
    last, events = {}, []
    for index, row in enumerate(frames):
        for track in row["depth_link"]:
            if not track["views"]:
                continue
            key = row["scene"], track["id"]
            source = track["source_id"]
            camera = track["views"][0]["camera"]
            near = np.linalg.norm(np.subtract(track["xy"], row["ego"][:2])) <= radius
            if key in last:
                before, old, prev_cam, prev_near = last[key]
                if old != source and near and prev_near:
                    a, b = endpoint_labels.get((before,old)), endpoint_labels.get((index,source))
                    same = None if a is None or b is None else a == b
                    events.append(dict(index=index,before=before,id=track["id"],old_id=track["id"],
                                       old_camera=prev_cam,camera=camera,source=source,prior=old,
                                       same=same,switched=False))
            last[key] = index,source,camera,near
    events.sort(key=lambda e: (e["same"] is not False, e["same"] is None, e["index"]))
    return dict(events=events, consistent=sum(e["same"] is True for e in events),
                conflict=sum(e["same"] is False for e in events), unscored=sum(e["same"] is None for e in events))


def compare_crossings(scores):
    def key(event):
        return (event["index"], event["camera"], tuple(event["old_uv"]), tuple(event["uv"]))

    def outcome(event):
        if event["old_id"] is None or event["id"] is None:
            return "missing"
        return "switched" if event["switched"] else "kept"

    baseline = scores["depth_kf"]["crossings"]["events"]
    lookup = {key(e): outcome(e) for e in baseline}
    if len(lookup) != len(baseline):
        raise ValueError("Ambiguous crossing reference")
    for method, result in scores.items():
        if method == "depth_kf":
            continue
        stats = result["crossings"]
        if {key(e) for e in stats["events"]} != lookup.keys():
            raise ValueError("Tracking methods have different crossing references")
        count = 0
        for event in stats["events"]:
            prior = lookup[key(event)]
            if prior != outcome(event):
                event["kf_outcome"] = prior
                count += 1
        stats["different"] = count


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    if data["type"] == "SurroundDetectionTracking":
        methods = DETECTION_TRACKING_METHODS
    elif data["type"] == "PoseTracking":
        methods = ("depth_kf", "bicycle", "four")
    else:
        methods = ("kf", "ekf", "depth_kf", "depth_ekf", "depth_stop")
    if "depth_visual" in data["frames"][0]:
        methods += ("depth_visual",)
    data["metrics"] = {}
    for radius in (15,30):
        labels = {}
        scores = {m: evaluate(data["frames"],m,radius,labels if m=="depth_kf" else None) for m in methods}
        if "depth_link" in data["frames"][0]:
            scores["depth_link"] = evaluate(data["frames"],"depth_link",radius)
            scores["depth_link"]["links"] = review_links(data["frames"],radius,labels)
        if data["type"] == "SurroundDetectionTracking":
            for score in scores.values():
                score.pop("crossings")
        else:
            compare_crossings(scores)
        data["metrics"][str(radius)] = scores
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))

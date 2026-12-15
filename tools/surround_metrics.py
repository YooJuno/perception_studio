"""TrackEval adapter for class-aware horizontal center matching on nuScenes."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist



def occlusion_review(sequences):
    """Consecutive in-range labels, >=60% visible at both ends, <=40% at least once."""
    events = []
    total = observed = 0
    for entries in sequences.values():
        before = previous = None
        low = 0
        for index, level, match in entries:
            if previous is None or index != previous + 1 or level not in ("1", "2", "3", "4"):
                before, low = None, 0
            previous = index
            if level in ("3", "4"):
                if before is not None and low:
                    total += 1
                    start, prior = before
                    if prior is not None:
                        observed += 1
                        if match is not None:
                            old_id, old_cam = prior
                            ident, cam = match
                            events.append(dict(before=start, index=index, low=low, old_id=old_id, id=ident,
                                               old_camera=old_cam, camera=cam, switched=old_id != ident))
                before, low = (index, match), 0
            elif level == "1":
                low += 1
    events.sort(key=lambda e: (not e["switched"], e["index"]))
    return dict(total=total, observed_before=observed, observed_both=len(events),
                retained=sum(not e["switched"] for e in events), events=events)


def evaluate(frames, method, radius):
    from trackeval.metrics import CLEAR, Identity
    sequences = defaultdict(list)
    config = {"THRESHOLD": .5, "PRINT_CONFIG": False}
    clear, identity = CLEAR(config), Identity(config)
    results, identities = {}, {}
    errors = []
    speeds = []
    moving_pairs = false_stops = 0
    events = []
    handoffs = retained = 0
    parked_count = parked_pairs = 0
    drift = []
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
            parked_count += sum(o["kind"] == "car" and o["parked"] for o in gt)
            sim = np.zeros((len(gt), len(tracks)))
            if gt and tracks:
                d = cdist([o["xy"] for o in gt], [o["xy"] for o in tracks])
                same = np.equal.outer([o["kind"] for o in gt], [o["kind"] for o in tracks])
                sim = np.where(same, np.maximum(0., 1. - d / 4.), 0.)
                # Mirror CLEAR's preference only to locate events, then verify totals below.
                priority = np.equal.outer([previous.get(o["id"], -1) for o in gt], [o["id"] for o in tracks])
                cost = np.where(sim >= .5 - np.finfo(float).eps, sim + priority * 1000, 0.)
                previous = {}
                for i, j in zip(*linear_sum_assignment(-cost)):
                    if cost[i, j] == 0:
                        continue
                    token, track = gt[i]["id"], tracks[j]
                    ident = track["id"]
                    cam = track["views"][0]["camera"] if track["views"] else None
                    previous[token] = ident
                    if cam is not None:
                        observed[token] = (ident, cam)
                    errors.append(float(d[i, j]))
                    if token in last:
                        before, old_id, old_cam, was_parked, old_center = last[token]
                        switched = old_id != ident
                        switches += int(switched)
                        transfer = index == before + 1 and None not in (old_cam, cam) and old_cam != cam
                        if (gt[i]["kind"] == "car" and not gt[i]["parked"] and not was_parked and
                                not switched and index == before + 1 and None not in (old_cam, cam)):
                            dt = (f["timestamp_ns"]-frames[before]["timestamp_ns"])*1e-9
                            speed_gt = np.linalg.norm(np.subtract(gt[i]["xy"],old_center))/dt
                            if speed_gt > 1.:
                                moving_pairs += 1
                                false_stops += int(np.linalg.norm(track["velocity"]) <= .5)
                        if (gt[i]["kind"] == "car" and gt[i]["parked"] and was_parked and
                                not switched and index == before + 1 and None not in (old_cam, cam)):
                            parked_pairs += 1
                            speed = float(np.linalg.norm(track["velocity"]))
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
                    last[token] = (index, ident, cam, gt[i]["parked"], gt[i]["xy"])
            for obj in gt:
                token = obj["id"]
                sequences[name, token].append((index, obj.get("visibility"), observed.get(token)))
            data["similarity_scores"].append(sim)
        for label, lookup in ids.items():
            data["num_" + label + "_ids"] = len(lookup)
            data["num_" + label + "_dets"] = sum(map(len, data[label + "_ids"]))
        results[name] = clear.eval_sequence(data)
        identities[name] = identity.eval_sequence(data)
        if switches != results[name]["IDSW"]:
            raise ValueError("Track event review differs from TrackEval")
    clr = clear.combine_sequences(results)
    ids = identity.combine_sequences(identities)
    return dict(occlusion=occlusion_review(sequences), moving_pairs=moving_pairs, false_stops=false_stops, median_position_m=float(np.median(errors)) if errors else None,
                median_parked_mps=float(np.median(speeds)) if speeds else None,
                idf1=float(ids["IDF1"]), switches=int(clr["IDSW"]), matched=int(clr["CLR_TP"]),
                missed=int(clr["CLR_FN"]), false_positives=int(clr["CLR_FP"]),
                handoffs=handoffs, retained=retained, events=events, parked_boxes=parked_count,
                parked_pairs=parked_pairs, parked_drift=len(drift),
                drift=sorted(drift, key=lambda event: -event["speed"]))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    methods = (("depth_kf", "bicycle", "four") if data["type"] == "PoseTracking" else
               ("kf", "ekf", "depth_kf", "depth_ekf", "depth_stop"))
    data["metrics"] = {str(r): {m: evaluate(data["frames"], m, r) for m in methods} for r in (15, 30)}
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")))

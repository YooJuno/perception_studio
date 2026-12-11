"""Supply oriented LiDAR boxes to the upstream TrackEval metrics."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import CLEAR, HOTA, Identity


@dataclass(frozen=True)
class Box:
    identity: str
    geometry: tuple


def oriented_iou(targets, predictions):
    if not targets or not predictions:
        return np.zeros((len(targets), len(predictions)))
    reference, estimated = (np.asarray([box.geometry for box in group]) for group in (targets, predictions))

    def footprint(boxes):
        rectangle = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        xy = rectangle * boxes[:, None, 3:5]
        co, si = np.cos(boxes[:, 6, None]), np.sin(boxes[:, 6, None])
        x = xy[:, :, 0] * co - xy[:, :, 1] * si + boxes[:, 0, None]
        y = xy[:, :, 0] * si + xy[:, :, 1] * co + boxes[:, 1, None]
        return shapely.polygons(np.stack((x, y), axis=-1))

    def limits(boxes):
        return (boxes[:, 2] + sign * boxes[:, 5] / 2 for sign in (-1, 1))

    ref_min, ref_max = limits(reference)
    est_min, est_max = limits(estimated)
    overlap_z = np.maximum(0., np.minimum(ref_max[:, None], est_max) - np.maximum(ref_min[:, None], est_min))
    footprint_ref, footprint_est = footprint(reference), footprint(estimated)
    pairs = shapely.STRtree(footprint_est).query(footprint_ref, predicate="intersects")
    rows, cols = pairs[:, overlap_z[tuple(pairs)] > 0]
    overlap = shapely.area(shapely.intersection(footprint_ref[rows], footprint_est[cols])) * overlap_z[rows, cols]
    total = np.prod(reference[rows, 3:6], axis=1) + np.prod(estimated[cols, 3:6], axis=1) - overlap
    matrix = np.zeros_like(overlap_z)
    matrix[rows, cols] = np.clip(overlap / total, 0., 1.)
    return matrix


def sequence_inputs(targets, predictions):
    if len(targets) != len(predictions):
        raise ValueError("TrackEval requires matching annotation and prediction frames")
    data = {"num_timesteps": len(targets),
            "similarity_scores": [oriented_iou(a, b) for a, b in zip(targets, predictions)]}
    identities = {}
    for label, frames in (("gt", targets), ("tracker", predictions)):
        names = sorted({box.identity for frame in frames for box in frame})
        index = {name: i for i, name in enumerate(names)}
        data[f"{label}_ids"] = [np.array([index[box.identity] for box in frame], dtype=int) for frame in frames]
        data[f"num_{label}_dets"] = sum(map(len, frames))
        data[f"num_{label}_ids"] = len(names)
        identities[label] = names
    return data, identities


def switch_frames(data, identities, frames, threshold):
    """Locate changes counted by CLEAR without altering its metric implementation."""
    last_seen, adjacent = {}, {}
    events, counts = [], Counter()
    for frame, a, b, iou in zip(frames, data["gt_ids"], data["tracker_ids"], data["similarity_scores"]):
        if not len(a) or not len(b):
            counts.update(tp=0, fp=len(b), fn=len(a))
            continue
        preferred = np.asarray([adjacent.get(i, -1) for i in a])
        priority = iou + 1000 * (preferred[:, None] == b)
        priority[iou < threshold - np.finfo(float).eps] = 0
        gt, pred = linear_sum_assignment(-priority)
        pairs = [(a[i], b[j], iou[i, j]) for i, j in zip(gt, pred) if priority[i, j] > np.finfo(float).eps]
        adjacent = {i: j for i, j, _ in pairs}
        counts.update(tp=len(pairs), fp=len(b)-len(pairs), fn=len(a)-len(pairs))
        for i, j, overlap in pairs:
            prior = last_seen.get(i)
            if prior is not None and prior[0] != j:
                events.append({
                    "frame": frame["frame"], "timestamp_ns": frame["timestamp_ns"],
                    "previous_frame": prior[1]["frame"], "previous_timestamp_ns": prior[1]["timestamp_ns"],
                    "ground_truth_id": identities["gt"][i], "previous_track_id": identities["tracker"][prior[0]],
                    "track_id": identities["tracker"][j], "iou_3d": float(overlap),
                })
            last_seen[i] = (j, frame)
    return events, counts


def score_tracking(frames, targets, predictions, threshold=.5):
    data, identities = sequence_inputs(targets, predictions)
    settings = {"THRESHOLD": threshold, "PRINT_CONFIG": False}
    clear, identity, hota = CLEAR(settings), Identity(settings), HOTA()
    clr, ids, hot = (metric.eval_sequence(data) for metric in (clear, identity, hota))
    events, counts = switch_frames(data, identities, frames, threshold)
    if (len(events) != clr["IDSW"] or any(counts[key] != clr["CLR_" + key.upper()] for key in ("tp", "fp", "fn"))):
        raise ValueError("The review events disagree with TrackEval CLEAR assignments")
    return {
        "hota": float(hot["HOTA"].mean()), "association_accuracy": float(hot["AssA"].mean()),
        "idf1": float(ids["IDF1"]), "mota": float(clr["MOTA"]),
        "ground_truth_boxes": data["num_gt_dets"], "tracker_boxes": data["num_tracker_dets"],
        "matched": counts["tp"], "missed": counts["fn"], "false_positives": counts["fp"],
        "switches": len(events),
    }, events

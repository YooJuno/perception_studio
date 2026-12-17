"""Replay matched nuScenes 3D detections through KF and EKF tracking."""

import argparse
from collections import defaultdict
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .fusion_comparison import comparison_input, read_existing_comparison, sha256
    from .surround_filter import Tracker
    from .surround_metrics import DETECTION_TRACKING_METHODS
    from .surround_tracking import TRACK_EVAL, attach_labels, frame_metadata, score_report
else:
    from fusion_comparison import comparison_input, read_existing_comparison, sha256
    from surround_filter import Tracker
    from surround_metrics import DETECTION_TRACKING_METHODS
    from surround_tracking import TRACK_EVAL, attach_labels, frame_metadata, score_report


def measurements(frame, boxes, *, confirm_birth=False):
    """Build world-frame observations using LiDAR geometry and genuine image matches."""
    pose = np.asarray(frame["world_from_lidar"])
    cameras = {camera["camera_id"]: index for index, camera in enumerate(frame["cameras"])}
    output = []
    for box in boxes:
        category = box["class_name"]
        if category not in ("car", "pedestrian"):
            continue
        kind = "person" if category == "pedestrian" else category
        xy = pose[:2, :3] @ box["center"] + pose[:2, 3]
        if not np.isfinite(xy).all():
            raise ValueError("Expected a finite 3D detection center")
        views = [
            dict(camera=cameras[hit["camera"]], box=hit["bounds"], score=hit["score"])
            for hit in box.get("camera_evidence", [])
        ]
        output.append(dict(kind=kind, xy=xy, views=views, sigma=.22 if kind == "person" else .50,
                           tentative_birth=confirm_birth and box.get("camera_recovered", False)))
    return output


def track_detections(frames, root, report):
    rows = []
    timings = defaultdict(list)
    scene = None
    ordered = sorted(frames, key=lambda frame: (frame["scene"], frame["timestamp_ns"]))
    for index, frame in enumerate(ordered):
        if frame["scene"] != scene:
            scene = frame["scene"]
            first_timestamp = frame["timestamp_ns"]
            models = {method: Tracker(method == "confirmed_box_ekf") for method in DETECTION_TRACKING_METHODS}
        row = frame_metadata(frame, root)
        elapsed = (frame["timestamp_ns"] - first_timestamp) * 1.e-9
        detections = report["frames"][frame["frame"]]
        for name, model in models.items():
            started = perf_counter()
            source = "lidar" if name == "lidar_box_kf" else "fusion"
            observations = measurements(frame, detections[source]["boxes"], confirm_birth=name.startswith("confirmed_"))
            row[name] = model.step(elapsed, observations, include_covariance=True)
            timings[name].append((perf_counter() - started) * 1000)
        rows.append(row)
        if index == 0 or (index + 1) % 50 == 0 or index + 1 == len(frames):
            print(f"Tracking 3D detections {index + 1}/{len(frames)}", flush=True)
    return rows, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--runtime-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.scene = args.release = None
    frames, plan = comparison_input(args)
    root = Path(plan["dataset_root"])
    source_hash = sha256(args.report)
    report, modes = read_existing_comparison(args.report, frames, plan["release"])
    provenance = report.get("provenance", {}).get("camera_lidar_recovery")
    if plan["release"] != "v1.0-mini" or modes != ("lidar", "fusion") or not isinstance(provenance, dict):
        raise ValueError("Choose a nuScenes Mini Camera + LiDAR recovery report.")
    if sha256(args.report) != source_hash:
        raise ValueError("The detection report changed while loading.")
    rows, timings = track_detections(frames, root, report)
    attach_labels(rows, root)
    data = dict(type="SurroundDetectionTracking", schema_version=2, dataset="nuScenes Mini", frames=rows,
                trackeval=TRACK_EVAL, gate_m=2., detection_report_sha256=source_hash,
                prepared_sha256=plan["prepared_sha256"], detection_sources=report["sources"],
                max_skew_ms=max(abs(camera["offset_ms"]) for row in rows for camera in row["cameras"]),
                timing=dict(system=platform.system(), machine=platform.machine(), opencv=cv2.__version__,
                            scope="Convert saved 3D boxes and run online association and filtering",
                            **{name + "_ms": dict(zip(("p50", "p95"), np.percentile(samples, [50, 95])))
                               for name, samples in timings.items()}))
    score_report(data, args.runtime_root / ("trackeval-" + TRACK_EVAL), args.output)


if __name__ == "__main__":
    main()

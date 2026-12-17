"""Reproducible multi-camera KF and EKF comparison on nuScenes Mini."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import platform
import time as clock
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .surround_appearance import describe
    from .surround_relink import relink
    from .surround_depth import load_scan
    from .fusion_comparison import CATEGORY, nusc
    from .nuscenes_download import install_lock
    from .surround_observations import detect_all, observations, nusc_frames
    from .surround_filter import Tracker
    from .tracking_evaluation import TRACK_EVAL, scoring_python
else:
    from surround_appearance import describe
    from surround_relink import relink
    from surround_depth import load_scan
    from fusion_comparison import CATEGORY, nusc
    from nuscenes_download import install_lock
    from surround_observations import detect_all, observations, nusc_frames
    from surround_filter import Tracker
    from tracking_evaluation import TRACK_EVAL, scoring_python


def track(frames, root, *, fusion=False):
    with ThreadPoolExecutor(max_workers=3) as workers:
        return _track(frames, root, fusion, workers)


def _track(frames, root, fusion, workers):
    groups = defaultdict(list)
    for frame in frames:
        groups[frame["scene"]].append(frame)
    output = []
    for scene, group in groups.items():
        models = dict(kf=Tracker(False), ekf=Tracker(True))
        if fusion:
            models.update(depth_kf=Tracker(False), depth_ekf=Tracker(True), depth_stop=Tracker(False, stop_mode=True),
                          depth_visual=Tracker(False))
        for frame in group:
            row = frame_metadata(frame, root)
            time = frame["timestamp_ns"]
            start = clock.perf_counter()
            objects = observations(frame)
            elapsed = (time - group[0]["timestamp_ns"])*1.e-9
            for name, model in models.items():
                if name == "depth_kf":
                    row["camera_ms"] = (clock.perf_counter() - start)*1000
                    start = clock.perf_counter()
                    objects = observations(frame, load_scan(frame))
                if name == "depth_stop":
                    row["fusion_ms"] = (clock.perf_counter() - start)*1000
                    start = clock.perf_counter()
                if name == "depth_visual":
                    row["stop_filter_ms"] = (clock.perf_counter() - start)*1000
                    start = clock.perf_counter()
                    objects = describe(objects, frame["cameras"], workers)
                row[name] = model.step(elapsed, objects,
                                       include_covariance=name in ("kf", "ekf", "depth_kf", "depth_ekf"))
            if fusion:
                row["visual_filter_ms"] = (clock.perf_counter() - start)*1000
            output.append(row)
    if not output:
        raise ValueError("No camera keyframes available")
    return output


def frame_metadata(frame, root):
    ego = np.asarray(frame["world_from_ego"])
    sensors = frame["cameras"]
    time = frame["timestamp_ns"]
    if len(sensors) != 6 or len({c["camera_id"] for c in sensors}) != 6 or any(
            abs(c["timestamp_ns"] - time) > 100_000_000 for c in sensors):
        raise ValueError("Expected six distinct camera views within 100 ms of the keyframe")
    cameras = [dict(name=c["camera_id"], image=str(Path(c["image"]).relative_to(root).as_posix()),
                    offset_ms=(c["timestamp_ns"]-time)/1e6) for c in sensors]
    row = dict(frame=frame["frame"], scene=frame["scene"], sample=frame["sample_token"], timestamp_ns=time,
               ego=[*ego[:2, 3], np.arctan2(ego[1, 0], ego[0, 0])], cameras=cameras)
    return row


def reference_view(center, projections):
    """Choose the calibrated view with the most image margin, independently of detections."""
    best = None
    margin = 0.
    for i, (projection, (width, height)) in enumerate(projections):
        x, y, z = projection @ [*center, 1.]
        if z <= 0:
            continue
        u, v = x/z/width, y/z/height
        score = min(u, v, 1-u, 1-v)
        if score > margin:
            best = dict(camera=i, uv=[float(u), float(v)])
            margin = score
    return best


def attach_labels(rows, root):
    tables = root / "v1.0-mini"
    categories = nusc._index(nusc._records(tables / "category.json"), "token", "category")
    labels = nusc._load_annotations(tables, {r["sample"] for r in rows}, categories)
    parked_tags = {a["token"] for a in nusc._records(tables / "attribute.json") if a["name"] == "vehicle.parked"}
    attributes = {(a["sample_token"], a["instance_token"]):
                  (bool(parked_tags.intersection(a["attribute_tokens"])), a["visibility_token"])
                  for a in nusc._records(tables / "sample_annotation.json")}
    # Read calibration only after inference. CAN and recorded-pose variants use identical references.
    by_sample = {r["sample"]: r for r in rows}
    for frame in nusc_frames(root, "v1.0-mini", None, None):
        row = by_sample.pop(frame["sample_token"], None)
        if row is None:
            continue
        if [c["camera_id"] for c in frame["cameras"]] != [c["name"] for c in row["cameras"]]:
            raise ValueError("Camera order changed during scoring")
        lidar_from_world = np.linalg.inv(frame["world_from_lidar"])
        projections = [(np.asarray(c["K"]) @ np.asarray(c["T_camera_source"])[:3] @ lidar_from_world,
                        c["image_size"]) for c in frame["cameras"]]
        row["gt"] = []
        for a in labels.get(row["sample"], ()):
            name = CATEGORY.get(a.category_name)
            if name in ("car", "pedestrian"):
                parked, visibility = attributes[row["sample"], a.instance_token]
                row["gt"].append(dict(id=a.instance_token, kind="person" if name == "pedestrian" else name,
                                      xy=a.translation[:2], parked=parked, visibility=visibility,
                                      reference=reference_view(a.translation, projections)))
    if by_sample:
        raise ValueError("Missing reference camera poses")


def evaluate(rows, root, runtime, output, weights):
    link_time = relink(rows, root)
    attach_labels(rows, root)
    data = dict(type="SurroundTracking", schema_version=2, dataset="nuScenes Mini", frames=rows,
                weights=weights, detector="YOLOX-s", trackeval=TRACK_EVAL, gate_m=2.,
                max_skew_ms=max(abs(c["offset_ms"]) for r in rows for c in r["cameras"]))
    data["timing"] = dict(system=platform.system(), machine=platform.machine(), opencv=cv2.__version__,
                          scope="Six views after detection, both filters, including scan I/O for fusion",
                          **{k: dict(zip(("p50", "p95"), np.percentile([r[k] for r in rows], [50,95])))
                             for k in ("camera_ms", "fusion_ms", "stop_filter_ms", "visual_filter_ms")})
    data["timing"]["link_scene_ms"] = link_time
    score_report(data, runtime, output)


def score_report(data, runtime, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder) / "result"
        stage.mkdir()
        report = stage / "report.json"
        report.write_text(json.dumps(data, allow_nan=False))
        subprocess.run([str(scoring_python(runtime)), "-IBu", str(Path(__file__).with_name("surround_metrics.py")),
                        str(report)], check=True)
        stage.rename(output)


def run(home, output):
    root = home / "datasets/nuscenes-mini/raw"
    cache = home / "surround-tracking"
    if not (root / "v1.0-mini/scene.json").is_file():
        raise ValueError("Download nuScenes Mini before starting surround tracking")
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".lock"):
        cv2.setNumThreads(5)
        frames, weights = detect_all(cache, root)
        rows = track(frames, root, fusion=True)
        evaluate(rows, root, home / "tracking-evaluations" / ("trackeval-" + TRACK_EVAL), output, weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.home, args.output)

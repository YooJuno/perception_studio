"""Draft a LiDAR-supported 3D pedestrian box for a selected camera detection."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

if __package__:
    from .camera_confirmation import overlap
    from .camera_cuboid_projection import image_box
    from .driving_frustum import SHAPES, SPARSE_SHAPES, best_depth_cluster, obstacle_returns, proposal
    from .driving_perception import CAMERA_SCORE, atomic_json, load_recording, read_points
    from .fusion_sweeps import preceding_sweeps
    from .surround_depth import project
else:
    from camera_confirmation import overlap
    from camera_cuboid_projection import image_box
    from driving_frustum import SHAPES, SPARSE_SHAPES, best_depth_cluster, obstacle_returns, proposal
    from driving_perception import CAMERA_SCORE, atomic_json, load_recording, read_points
    from fusion_sweeps import preceding_sweeps
    from surround_depth import project


@dataclass
class ObstacleSweep:
    age_ns: int
    points: np.ndarray
    upright: np.ndarray
    floors: np.ndarray


def prepare_sweeps(frame, history):
    points = [read_points(frame)]
    points.extend(sweep.align(read_points(dict(frame, cloud=sweep.path))) for sweep in history)
    ages = [0, *(sweep.age_ns for sweep in history)]
    return [ObstacleSweep(age, *obstacle_returns(scan, frame["detector_from_lidar"]))
            for age, scan in zip(ages, points, strict=True)]


def fit_velocity(times, positions):
    """Fit a compact surface at several acquisition times in the current detector frame."""
    if len(times) < 3 or times[0] != 0 or np.ptp(times) < .085:
        return None
    before, after = np.triu_indices(len(times), 1)
    delta_t = times[after] - times[before]
    if np.any(delta_t >= 0.):
        return None
    velocity = np.median((positions[after] - positions[before]) / delta_t[:, None], axis=0)
    origin = np.median(positions - times[:, None] * velocity, axis=0)
    errors = np.linalg.norm(positions - (origin + times[:, None] * velocity), axis=1)
    speed = np.linalg.norm(velocity)
    if errors.max() > .16 or speed > 3.5:
        return None
    if speed * np.ptp(times) < .12:
        return np.zeros(2) if np.max(np.linalg.norm(positions - positions[0], axis=1)) <= .22 else None
    return velocity


def linked_surfaces(sweeps, camera, bounds):
    """Find a tightly spaced chain of returns inside the selected camera region."""
    samples, times, centers = [], [], []
    for sweep in sweeps:
        pixels = project(sweep.points, camera, with_indices=True)
        cluster = best_depth_cluster(pixels, bounds, SPARSE_SHAPES["pedestrian"])
        if cluster is None:
            continue
        indices = cluster[:, 3].astype(int)
        center = np.median(sweep.upright[indices], axis=0)
        time = -sweep.age_ns * 1.e-9
        if not samples and sweep.age_ns != 0:
            return None
        if centers and (abs(center[2] - centers[-1][2]) > .55 or
                        np.linalg.norm(center[:2] - centers[-1][:2]) > .19 + 3.5 * (times[-1] - time)):
            break
        samples.append(ObstacleSweep(sweep.age_ns, sweep.points[indices], sweep.upright[indices], sweep.floors[indices]))
        centers.append(center)
        times.append(time)
    if not samples:
        return None
    velocity = fit_velocity(np.asarray(times), np.asarray(centers)[:, :2])
    return None if velocity is None else (samples, velocity)


def fit_box(sweeps, frame, camera, detection, measured, mode, *, velocity=None):
    transform = frame["detector_from_lidar"]
    points, upright = [], []
    for scan in sweeps:
        if velocity is None:
            points.append(scan.points)
            upright.append(scan.upright)
        else:
            shift = np.r_[velocity * scan.age_ns * 1.e-9, 0.]
            points.append(scan.points + shift @ transform[:3, :3])
            upright.append(scan.upright + shift)
    pixels = project(np.concatenate(points), camera, with_indices=True)
    fit = proposal(detection, camera, pixels, np.concatenate(upright), np.concatenate([s.floors for s in sweeps]),
                   transform, minimum_score=CAMERA_SCORE if velocity is not None else None)
    if fit is None:
        return None
    box, indices = fit
    rectangle = image_box(box, camera)
    iou = 0. if rectangle is None else overlap(rectangle, detection["bbox_xyxy"])
    ego_xy = (frame["ego_from_lidar"][:3, :3] @ box["center"] + frame["ego_from_lidar"][:3, 3])[:2]
    if (iou * detection["confidence"] < .35 or np.linalg.norm(ego_xy) > 30. or
            any(np.linalg.norm(np.subtract(box["center"][:2], other["center"][:2])) < SHAPES["pedestrian"].separate_m
                for other in measured)):
        return None
    sources = np.searchsorted(np.cumsum([len(scan) for scan in points]), sorted(indices), side="right")
    used = [(sweeps[j].age_ns, int((sources == j).sum())) for j in np.unique(sources)]
    if velocity is not None and len(used) < 3:
        return None
    return dict(box, mode=mode, reprojection_iou=iou, support=[dict(age_ms=age / 1.e6, returns=count) for age, count in used],
                speed_mps=float(np.linalg.norm(velocity)) if velocity is not None else None)


def proposals(frame, sweeps, camera, detection, measured):
    single = fit_box(sweeps[:1], frame, camera, detection, measured, "single_scan")
    pair = fit_box(sweeps[:2], frame, camera, detection, measured, "ego_aligned_pair") if len(sweeps) > 1 else None
    baseline = single or pair
    linked = linked_surfaces(sweeps, camera, detection["bbox_xyxy"]) if len(sweeps) >= 3 else None
    candidate = None
    if linked is not None:
        surfaces, velocity = linked
        mode = "subject_aligned" if velocity.any() else "ego_aligned_multi_sweep"
        candidate = fit_box(surfaces, frame, camera, detection, measured, mode, velocity=velocity)
        if candidate and baseline:
            separation = np.linalg.norm(np.subtract(candidate["center"], baseline["center"]))
            if separation > .45 or candidate["reprojection_iou"] < baseline["reprojection_iou"] - .06:
                candidate = None
    return single, baseline, candidate or baseline


def scene_inputs(manifest, run):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    index = json.loads((run / "pedestrian-label-gaps.json").read_text(encoding="utf-8"))
    with manifest.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if (report.get("type") != "DrivingPerception" or report.get("schema_version") != 1 or
            report.get("dataset") != "nuscenes" or index.get("type") != "DrivingPedestrianLabelGaps" or
            index.get("schema_version") != 1 or any(report[key] != index[key] for key in
                                                   ("scene", "manifest_sha256", "camera_model")) or
            digest != report["manifest_sha256"]):
        raise ValueError("Choose a completed nuScenes camera analysis for this recording.")
    frames = load_recording(manifest, report["scene"])
    if len(frames) != report["frames"]:
        raise ValueError("The camera analysis does not cover the recording scene.")
    return report, index, frames


def measured_pedestrians(run, frame):
    saved = json.loads((run / "frames" / f'{frame["index"]}.json').read_text(encoding="utf-8"))
    if (saved.get("type") != "DrivingPerceptionFrame" or saved.get("schema_version") != 1 or
            saved["scene"] != frame["scene"] or saved["frame"] != frame["frame"] or
            saved["timestamp_ns"] != frame["timestamp_ns"] or saved["frame_index"] != frame["index"]):
        raise ValueError("The 3D analysis does not match the selected capture.")
    return [b for b in saved["objects"] if b["class_name"] == "pedestrian" and not
            (b.get("coasting") or b.get("interpolated") or b.get("backfilled"))]


def proposal_inputs(run, frame, capture, candidate, measured=None):
    camera = next((c for c in frame["cameras"] if c["camera_id"] == candidate["camera"]), None)
    if (capture["frame"] != frame["frame"] or capture["timestamp_ns"] != frame["timestamp_ns"] or
            camera is None or camera["timestamp_ns"] != candidate["camera_timestamp_ns"]):
        raise ValueError("The candidate has a different capture or camera timestamp.")
    bounds = np.asarray(candidate["bounds"], dtype=float)
    if (bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] < 0.) or
            np.any(bounds[2:] > camera["image_size"]) or np.any(bounds[2:] <= bounds[:2]) or
            not CAMERA_SCORE <= candidate["score"] <= 1.):
        raise ValueError("The candidate does not fit the calibrated camera image.")
    if measured is None:
        measured = measured_pedestrians(run, frame)
    return camera, dict(class_name="pedestrian", bbox_xyxy=bounds.tolist(), confidence=candidate["score"]), measured


def draft(manifest, run, selected, output, sweep_manifest=None, *, clip=False, appearance_model=None):
    report, index, frames = scene_inputs(manifest, run)
    cases = [(row, case) for row in index["rows"] for case in row["detections"]]
    if not 0 <= selected < len(cases):
        raise ValueError("Choose a camera detection from the review list.")
    capture, candidate = cases[selected]
    position = next((i for i, frame in enumerate(frames) if frame["index"] == capture["frame_index"]), None)
    if position is None:
        raise ValueError("The candidate frame is outside the recording scene.")
    frame = frames[position]
    camera, detection, measured = proposal_inputs(run, frame, capture, candidate)
    histories = preceding_sweeps(sweep_manifest or manifest, frames, count=3, max_age_ns=220_000_000)
    _, _, box = proposals(frame, prepare_sweeps(frame, histories[position]), camera, detection, measured)
    result = dict(type="DrivingPedestrianProposal", schema_version=1, scene=frame["scene"], frame=frame["frame"],
                  timestamp_ns=frame["timestamp_ns"], manifest_sha256=report["manifest_sha256"],
                  camera_model=report["camera_model"], candidate_index=selected, camera=candidate["camera"],
                  bounds=candidate["bounds"], proposal=box)
    if clip and box is not None:
        if __package__:
            from .pedestrian_track_clip import build_clip
        else:
            from pedestrian_track_clip import build_clip
        result["clip"] = build_clip(run, frames, histories, cases, position, selected, box, appearance_model)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "proposal.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--candidate", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep-manifest", type=Path)
    parser.add_argument("--clip", action="store_true")
    parser.add_argument("--appearance-model", type=Path)
    args = parser.parse_args()
    try:
        draft(args.manifest, args.run, args.candidate, args.output, args.sweep_manifest,
              clip=args.clip, appearance_model=args.appearance_model)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"3D pedestrian proposal: {error}\n")


if __name__ == "__main__":
    main()

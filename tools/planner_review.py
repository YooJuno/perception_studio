"""Export recorded-trajectory comparisons with the original camera image."""

import argparse
import json
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from .planner_benchmark import MODELS, MOTION_MODELS, benchmark as run_benchmark
    from .nuscenes_download import cancel
    from .research_results import (aligned_trajectories, future_trajectory_targets, import_alpamayo,
                                   records, save_scene, scene_payload)
else:
    from planner_benchmark import MODELS, MOTION_MODELS, benchmark as run_benchmark
    from nuscenes_download import cancel
    from research_results import (aligned_trajectories, future_trajectory_targets, import_alpamayo,
                                  records, save_scene, scene_payload)


LABELS = {"stop": "Stopping", "restart": "Restarting", "left_turn": "Left turn", "right_turn": "Right turn",
          "stationary": "Stationary"}
NAMES = ("Recorded", "Constant velocity", "Joint direct", "Joint residual")
MOTION_NAMES = ("Recorded", "Constant velocity", "Past motion", "Past motion + cameras")
SENSOR_NAMES = ("Recorded", "Motion", "Cameras", "LiDAR", "Cameras + LiDAR")
COLORS = ("#293849", "#a45e24", "#7161a3", "#126e8e", "#078246", "#d44740")


def export_case(frame, target, paths, errors, event, destination, names=NAMES, vla=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cameras = sorted(frame["cameras"], key=lambda row: row["camera_id"])
    camera = next((row for row in cameras if row["camera_id"] in ("image_02", "CAM_FRONT")), cameras[0])
    pixels = cv2.imread(camera["image"], cv2.IMREAD_COLOR)
    if pixels is None or list(pixels.shape[1::-1]) != camera["image_size"]:
        raise ValueError(f"Cannot read review camera {camera['image']}")

    sensors = names[:len(SENSOR_NAMES)] == SENSOR_NAMES
    name = LABELS.get(event, event if sensors else "Trajectory comparison")
    horizon = target["future_offset_ns"][-1] / 1e9
    figure, (image, map_axes) = plt.subplots(1, 2, figsize=(11.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.]})
    figure.subplots_adjust(left=.05, bottom=.18, right=.955, top=.75 if sensors else .78, wspace=.2)
    figure.text(.05, .923, name, fontsize=20, fontweight="bold", color="#192b42")
    figure.text(.05, .865, f"{frame['scene']} · Frame {frame['frame']}", fontsize=10, color="#4a5c71")
    figure.text(.05, .815, "ADE   " + "   /   ".join(f"{label} {value:.2f} m" for label, value in zip(names[1:], errors)),
                fontsize=10, color="#4a5c71")
    image.imshow(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    image.set_title("Front camera", loc="left", fontsize=11)
    image.set_axis_off()
    if sensors:
        if __package__:
            from .planner_sensors import cloud
            from .occupancy_review import project
        else:
            from planner_sensors import cloud
            from occupancy_review import project
        raw, ego = cloud(frame)
        xy, depth = project(raw, camera, pixels.shape[1], pixels.shape[0])
        image.scatter(*xy.T, c=depth, cmap="viridis_r", vmin=0, vmax=45, s=1.3, linewidths=0)
        image.set_title("Front camera + projected LiDAR", loc="left", fontsize=11)
        region = (ego[:, 2] > .25) & (ego[:, 2] < 3.5)
        map_axes.scatter(-ego[region, 1], ego[region, 0], s=1, color="#a9b7c5", linewidths=0)
        extent = np.vstack(paths)
        pad = max(.5, np.abs(extent).max() * .12)
        radius = max(1.25, np.abs(extent[:, 1]).max() + pad, .5 * np.abs(extent[:, 0]).max())
        map_axes.set_xlim(-radius, radius)
        map_axes.set_ylim(min(-pad, extent[:, 0].min() - pad), max(2., extent[:, 0].max() + pad))
        if "stationary" in target["motion_labels"]:
            map_axes.add_patch(plt.Circle((0, 0), .5, color="#677586", fill=False, linestyle=":"))

    overlay = []
    for index, (label, color, trajectory) in enumerate(zip(names, COLORS, paths)):
        points = np.vstack((np.zeros(2), trajectory))
        map_axes.plot(-points[:, 1], points[:, 0], label=label, color=color, linewidth=2.1,
                      marker=".", markersize=4, linestyle="--" if index == 0 else "-", zorder=4 if index == 0 else 3)
        overlay.append({"id": f"trajectory-{index}", "class_name": label,
                        "points": [[float(x), float(y), 0.] for x, y in points]})
    map_axes.set_title(f"{horizon:g} s · Ego coordinates", loc="left", fontsize=11)
    map_axes.set_xlabel("Right (m)")
    map_axes.set_ylabel("Forward (m)")
    map_axes.set_aspect("equal", adjustable="box" if sensors else "datalim")
    map_axes.grid(color="#e1e6ed", linewidth=.8)
    figure.legend(*map_axes.get_legend_handles_labels(), loc="lower center", frameon=False, ncol=len(names), fontsize=9)
    destination.mkdir(parents=True)
    figure.savefig(destination / "review.png", dpi=175)
    plt.close(figure)
    if not cv2.imwrite(str(destination / "front.png"), pixels):
        raise OSError("Could not save the review camera image")
    scene = scene_payload(dict(frame, timestamp_ns=target["timestamp_ns"]), "held-out planning comparison", "ego_flu")
    scene.update(T_world_frame=frame["world_from_ego"], vector_map=overlay)
    save_scene(destination / "scene.json", scene)
    comparison_index = 1 if names == MOTION_NAMES else 0
    selected = len(SENSOR_NAMES) - 2 if sensors else -1
    metadata = {"protocol": "recorded_pose_open_loop", "token": frame["frame"], "scene": frame["scene"],
                "event": name, "motion_labels": target["motion_labels"], "timestamp_ns": target["timestamp_ns"],
                "model_ade_m": dict(zip(names[1:], errors)), "delta": errors[selected] - errors[comparison_index]}
    if vla is not None:
        metadata["vla"] = vla
        metadata["vla_fde_m"] = float(np.linalg.norm(paths[-1][-1] - paths[0][-1]))
    (destination / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def review(recordings, benchmark, output, sensors=False):
    targets = list(records(benchmark / "targets.jsonl"))
    is_ablation = bool(targets and "history_xy_yaw" in targets[0])
    models = MOTION_MODELS if is_ablation else MODELS
    names = MOTION_NAMES if is_ablation else NAMES
    if sensors:
        if __package__:
            from .planner_sensors import MODELS as sensor_models, align_inputs
        else:
            from planner_sensors import MODELS as sensor_models, align_inputs
        models = tuple((model, True) for model in sensor_models)
        names = SENSOR_NAMES
    frames = {(row["dataset"], row["scene"], row["frame"]): row
              for recording in recordings for row in records(recording / "frames.jsonl")}
    if sensors:
        frames = align_inputs(list(frames.values()), targets)
    results = [list(aligned_trajectories(targets, list(records(benchmark / f"{model}.jsonl")))) for model, _ in models]
    cases = []
    for rows in zip(*results):
        target, measured, _ = rows[0]
        plans = [row[2] for row in rows]
        if not sensors:
            plans.insert(0, np.asarray(target["constant_velocity_xy"]))
        errors = [float(np.linalg.norm(plan - measured, axis=1).mean()) for plan in plans]
        cases.append((target, [measured, *plans], errors))
    comparison_index = 1 if is_ablation and not sensors else 0
    ranked = sorted(cases, key=lambda row: (-abs(row[2][-1] - row[2][comparison_index]), row[0]["scene"], row[0]["frame"]))
    chosen = {}
    for name in LABELS:
        item = next((row for row in ranked if name in row[0]["motion_labels"] and row[0]["frame"] not in chosen), None)
        if item is not None:
            chosen[item[0]["frame"]] = (name, item)
    blends = {}
    if sensors and ranked:
        for row, _, xy in aligned_trajectories(targets, list(records(benchmark / "low_speed_blend.jsonl"))):
            blends[row["frame"]] = xy
        # Compare the effect of adding LiDAR with the same history and cameras.
        for direction, label in ((1, "Lower error with LiDAR"), (-1, "Higher error with LiDAR")):
            item = max(ranked, key=lambda row: direction * (row[2][1] - row[2][-1]))
            if direction * (item[2][1] - item[2][-1]) > 0:
                chosen.setdefault(item[0]["frame"], (label, item))
        quiet = [row for row in ranked if "stationary" in row[0]["motion_labels"]
                 and np.linalg.norm(row[1][0], axis=1).max() <= .5]
        if quiet:
            item = max(quiet, key=lambda row: np.linalg.norm(row[1][-1], axis=1).max())
            if np.linalg.norm(item[1][-1], axis=1).max() > .5:
                chosen[item[0]["frame"]] = ("Stationary drift", item)
    if not chosen and ranked:
        chosen[ranked[0][0]["frame"]] = ("worst", ranked[0])
    if not chosen:
        raise ValueError("No held-out predictions for the review")
    for token, (event, (target, paths, errors)) in chosen.items():
        if not token or token in (".", "..") or "/" in token or "\\" in token or Path(token).drive:
            raise ValueError("Invalid review frame identifier")
        frame = frames[(target["dataset"], target["scene"], token)]
        if frame["ego_timestamp_ns"] != target["timestamp_ns"] or frame["timestamp_domain"] != target["timestamp_domain"]:
            raise ValueError(f"Review recording time does not match the target for {token}")
        labels = names
        if sensors and ("stationary" in target["motion_labels"] or "restart" in target["motion_labels"]):
            labels = (*names, "Low-speed prior")
            paths = [*paths, blends[token]]
            errors = [*errors, float(np.linalg.norm(blends[token] - paths[0], axis=1).mean())]
        export_case(frame, target, paths, errors, event, output / token, labels)
    return {"scenes": list(chosen), "output": str(output)}


def kitti_drives(recording, root):
    """Use the active recording, plus the longest prepared excerpt of each other drive."""
    def describe(folder):
        rows = records(folder / "frames.jsonl")
        first = next(rows, None)
        if not first or first["dataset"] != "kitti-raw":
            return None, 0
        name = first["scene"]
        length = 1
        for row in rows:
            if row["dataset"] != "kitti-raw" or row["scene"] != name:
                raise ValueError(f"Expected one KITTI drive per recording in {folder.name}")
            length += 1
        return name, length

    active, _ = describe(recording)
    if not active:
        raise ValueError("Open a KITTI Raw recording")
    drives = {}
    for manifest in sorted(root.glob("prepared*/frames.jsonl")):
        folder = manifest.parent
        if folder.resolve() == recording.resolve():
            continue
        scene, count = describe(folder)
        if scene and scene != active and count > drives.get(scene, (0,))[0]:
            drives[scene] = (count, folder)
    if not drives:
        raise ValueError("Prepare at least two different KITTI Raw drives in the datasets folder")
    return [recording, *(entry[1] for entry in drives.values())]


def kitti_pose_quality(recording):
    # KITTI Raw devkit dataformat.txt, OXTS field 24 (pos_accuracy).
    values = []
    for row in records(recording / "frames.jsonl"):
        scan = Path(row["lidar"])
        if scan.parent.name != "data" or scan.parent.parent.name != "velodyne_points":
            return None
        packet = scan.parents[2] / "oxts" / "data" / (scan.stem + ".txt")
        if not packet.is_file():
            return None
        fields = packet.read_text(encoding="utf-8").split()
        if len(fields) != 30:
            raise ValueError(f"Malformed KITTI OXTS packet {packet.name}")
        value = float(fields[23])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid OXTS position accuracy in {packet.name}")
        values.append(value)
    return [min(values), max(values)] if values else None


def review_sensors(recording, output, kitti_root=None, filter_poses=False):
    if recording.is_file():
        if recording.name != "frames.jsonl":
            raise ValueError("Choose a prepared frames.jsonl")
        recording = recording.parent
    recordings = kitti_drives(recording, kitti_root) if kitti_root else [recording]
    quality = {}
    if kitti_root:
        accepted = []
        for folder in recordings:
            limits = kitti_pose_quality(folder)
            scene = next(records(folder / "frames.jsonl"))["scene"]
            keep = not filter_poses or (limits is not None and limits[1] <= 1.)
            quality[scene] = {"pos_accuracy_range_m": limits, "included": keep}
            if keep:
                accepted.append(folder)
        if len(accepted) < 2:
            raise ValueError("Fewer than two KITTI drives have full OXTS coverage within 1 m. Check the pose filter.")
        recordings = accepted
    if output.exists():
        raise ValueError("Choose a new comparison directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "result"
        scores = run_benchmark(recordings, stage, 6, 500, 0, .1, sensor_ablation=True)
        if quality:
            path = stage / "comparison.json"
            comparison = json.loads(path.read_text(encoding="utf-8"))
            comparison.update(kitti_poses=quality, max_pose_uncertainty_m=1. if filter_poses else None)
            path.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        cases = review(recordings, stage, stage / "review", sensors=True)
        report = {"type": "SensorTrajectoryReview", "schema_version": 1, "frames": scores["evaluation_frames"],
                  "scenes": scores["scenes"], "reviewed_frames": len(cases["scenes"])}
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return output / "report.json"


def review_alpamayo(recording, associations, output, step_ms=100, trajectory_set=0, sample=0):
    manifest = recording / "frames.jsonl" if recording.is_dir() else recording
    frames = list(records(manifest))
    captured = {(row["scene"], row["frame"]): row for row in frames}
    requested = {(row["scene"], row["frame"]) for row in records(associations)}
    targets = [target for target in future_trajectory_targets(frames, 6, 500_000_000)
               if (target["scene"], target["frame"]) in requested]
    if not requested or len(targets) != len(requested):
        raise ValueError("Every Alpamayo capture needs a full 3 s future in the prepared recording")
    if step_ms <= 0 or trajectory_set < 0 or sample < 0:
        raise ValueError("Use a positive waypoint interval and nonnegative candidate indices")
    if output.exists():
        raise FileExistsError(f"Choose a new trajectory review directory: {output}")
    predictions = list(import_alpamayo(targets, associations, step_ms * 10**6, trajectory_set, sample))
    cases = []
    for (target, measured, plan), result in zip(aligned_trajectories(targets, predictions), predictions, strict=True):
        paths = [measured, np.asarray(target["constant_velocity_xy"]), plan]
        error = np.linalg.norm(np.asarray(paths[1:]) - measured, axis=2)
        cases.append((target, paths, error, result.get("vla", {"trajectory_set": trajectory_set, "sample": sample})))
    cases.sort(key=lambda case: (-case[2][1].mean(), case[0]["scene"], case[0]["frame"]))
    stacked = np.stack([case[2] for case in cases])
    names = ("Recorded", "Constant velocity", "Alpamayo 2 Edge")
    scores = {"protocol": "recorded_pose_open_loop", "model_order": ["constant_velocity", "alpamayo2_edge"],
              "models": {key: {"display_name": names[index + 1], "frames": len(cases),
                               "ade_m": float(stacked[:, index].mean()), "fde_m": float(stacked[:, index, -1].mean())}
                         for index, key in enumerate(("constant_velocity", "alpamayo2_edge"))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vla-review-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        for target, paths, errors, text in cases[:12]:
            capture = captured[target["scene"], target["frame"]]
            frame = {**capture, "cameras": [{**camera, "image": str(manifest.parent / camera["image"])}
                                            for camera in capture["cameras"]]}
            event = next((key for key in LABELS if key in target["motion_labels"]), "worst")
            export_case(frame, target, paths, errors.mean(axis=1), event, stage / "review" / target["frame"], names, text)
        for name, data in (("comparison.json", scores), ("report.json", {"type": "AlpamayoTrajectoryReview",
                           "schema_version": 1, "frames": len(cases), "reviewed_frames": min(12, len(cases)),
                           "trajectory_set": trajectory_set, "sample": sample, "step_ms": step_ms})):
            (stage / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark", type=Path)
    mode.add_argument("--sensor-ablation", action="store_true")
    parser.add_argument("--kitti-root", type=Path)
    parser.add_argument("--filter-poses", action="store_true")
    mode.add_argument("--vla-manifest", type=Path)
    parser.add_argument("--step-ms", type=int, default=100)
    parser.add_argument("--trajectory-set", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.sensor_ablation:
            if len(args.recordings) != 1:
                raise ValueError("Choose one nuScenes recording containing several scenes")
            print(review_sensors(args.recordings[0], args.output, args.kitti_root, args.filter_poses))
        elif args.vla_manifest:
            if len(args.recordings) != 1:
                raise ValueError("Choose one prepared recording for Alpamayo review")
            print(review_alpamayo(args.recordings[0], args.vla_manifest, args.output,
                                  args.step_ms, args.trajectory_set, args.sample))
        else:
            print(json.dumps(review(args.recordings, args.benchmark, args.output)))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Planning review: {error}\n")

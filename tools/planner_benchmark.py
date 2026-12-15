"""Compare camera planning baselines with one complete recording held out per fold."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .imitate import camera_features, fit, key, predict
    from .planner_diagnostics import compare
    from .research_results import future_trajectory_targets, records
else:
    from imitate import camera_features, fit, key, predict
    from planner_diagnostics import compare
    from research_results import future_trajectory_targets, records


MODELS = (("joint_direct", False), ("joint_residual", True))
MOTION_MODELS = (("motion_residual", True), ("motion_camera_residual", True))
MOTION_HISTORY_NS = (-1_500_000_000, -1_000_000_000, -500_000_000)
RIDGE_SCALE_FLOOR = .08


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")


def motion_features(targets):
    history = np.asarray([row["history_xy_yaw"] for row in targets])
    poses = np.concatenate((history, np.zeros((len(history), 1, 3))), axis=1)
    durations = np.diff([*MOTION_HISTORY_NS, 0]) / 1e9
    rates = np.diff(poses, axis=1) / durations[None, :, None]
    speeds = np.linalg.norm(rates[:, :, :2], axis=2)
    return np.column_stack((history.reshape(len(history), -1), rates.reshape(len(rates), -1), speeds))


def benchmark(recordings, output, steps, interval_ms, epochs, ridge, motion_ablation=False, sensor_ablation=False):
    frames = [frame for recording in recordings for frame in records(recording / "frames.jsonl")]
    seen = {key(frame) for frame in frames}
    if len(seen) != len(frames):
        raise ValueError("The supplied recordings contain duplicate frames")
    input_scenes = {key(frame)[:2] for frame in frames}
    motion_ablation = motion_ablation or sensor_ablation
    history_offsets = MOTION_HISTORY_NS if motion_ablation else ()
    targets = list(future_trajectory_targets(frames, steps, interval_ms * 1_000_000,
                                             history_offsets_ns=history_offsets))
    if sensor_ablation:
        if __package__:
            from . import planner_sensors as sensors
        else:
            import planner_sensors as sensors
        total_targets = len(targets)
        targets = sensors.causal_targets(frames, targets)
    counts = Counter(key(target)[:2] for target in targets)
    if len(counts) < 2 or counts.keys() != input_scenes:
        raise ValueError("Choose at least two scenes with complete trajectory windows in every scene")
    pixels, rig, offsets = camera_features(frames, targets)
    models = MOTION_MODELS if motion_ablation else MODELS
    if motion_ablation:
        history = motion_features(targets)
        inputs = {MOTION_MODELS[0][0]: (history, ("ego_history",)),
                  MOTION_MODELS[1][0]: (np.column_stack((history, pixels)), ("ego_history", *rig))}
        if sensor_ablation:
            models = tuple((model, True) for model in sensors.MODELS)
            inputs = sensors.sensor_inputs(frames, targets, history, pixels, rig)
        epochs = 0
    else:
        inputs = {model: (pixels, rig) for model, _ in models}
    output.mkdir(parents=True)
    write_rows(output / "targets.jsonl", targets)
    predictions = {model: [] for model, _ in models}
    folds = []
    for fold, (dataset, scene) in enumerate(sorted(counts), 1):
        testing = np.asarray([key(target)[:2] == (dataset, scene) for target in targets])
        train_targets = [target for target, test in zip(targets, testing) if not test]
        test_targets = [target for target, test in zip(targets, testing) if test]
        fold_report = {"test_dataset": dataset, "test_scene": scene, "training_frames": len(train_targets),
                       "evaluation_frames": len(test_targets), "models": {}}
        with TemporaryDirectory() as work:
            for model, residual in models:
                features, channels = inputs[model]
                train_features = (features[~testing], channels, offsets)
                test_features = (features[testing], channels, offsets)
                checkpoint = output / f"fold-{fold:02d}-{model}.npz"
                result = Path(work) / f"{model}.jsonl"
                blocks = []
                if sensor_ablation:
                    start = history.shape[1]
                    if rig[0] in channels:
                        blocks.append(slice(start, start + pixels.shape[1]))
                        start += pixels.shape[1]
                    if "lidar_bev" in channels:
                        blocks.append(slice(start, None))
                fitted = fit(None, train_targets, checkpoint, ridge, epochs, residual, features=train_features,
                             feature_scale_floor=RIDGE_SCALE_FLOOR if motion_ablation else None, scale_blocks=blocks)
                predict(None, test_targets, checkpoint, result, features=test_features)
                predictions[model].extend(records(result))
                fold_report["models"][model] = {**fitted, "checkpoint": checkpoint.name}
        folds.append(fold_report)
    if sensor_ablation:
        predictions["low_speed_blend"] = sensors.low_speed_blend(targets, predictions["motion_fused_residual"])
    report = compare(targets, predictions)
    report.update(split_strategy="leave_one_scene_out", camera_channels=list(rig), future_offset_ns=offsets,
                  joint_epochs=epochs, ridge=ridge, folds=folds)
    if motion_ablation:
        frame_times = {key(frame): frame for frame in frames}
        offsets_ms = [(camera["timestamp_ns"] - target["timestamp_ns"]) / 1e6
                      for target in targets for camera in frame_times[key(target)]["cameras"]]
        report.update(history_offset_ns=list(history_offsets), ridge_scale_floor=RIDGE_SCALE_FLOOR,
                      camera_offset_from_pose_ms=[min(offsets_ms), max(offsets_ms)])
    if sensor_ablation:
        lidar_offsets = [(frame_times[key(t)]["timestamp_ns"] - t["timestamp_ns"]) / 1e6 for t in targets]
        report.update(sensor_dataset=targets[0]["dataset"], lidar_offset_from_pose_ms=[min(lidar_offsets), max(lidar_offsets)])
        labels = {"constant_velocity": "Constant velocity", **sensors.MODELS, "low_speed_blend": "Fusion + low-speed prior"}
        report.update(model_order=list(labels), excluded_late_frames=total_targets - len(targets),
                      sensor_scaling="inverse_sqrt_block_width", full_sensor_weight_mps=1.,
                      lidar_grid_edges_m=[axis.tolist() for axis in sensors.EDGES], sensor_ablation=True)
        for model, label in labels.items():
            report["models"][model]["display_name"] = label
    for model, rows in predictions.items():
        write_rows(output / f"{model}.jsonl", rows)
    with (output / "comparison.json").open("x", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")
    return {"evaluation_frames": len(targets), "scenes": len(folds), "output": str(output),
            "ade_m": {name: row["ade_m"] for name, row in report["models"].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--interval-ms", type=int, default=500)
    parser.add_argument("--joint-epochs", type=int, default=200)
    parser.add_argument("--ridge", type=float, default=.1)
    parser.add_argument("--motion-ablation", action="store_true", help="Compare ego history with ego history plus cameras")
    args = parser.parse_args()
    try:
        if not 1 <= args.steps <= 100 or not 1 <= args.interval_ms <= 5000:
            raise ValueError("Invalid trajectory horizon or interval")
        if not 1 <= args.joint_epochs <= 2000 or not np.isfinite(args.ridge) or args.ridge <= 0:
            raise ValueError("Joint epochs and regularization must be positive")
        print(json.dumps(benchmark(args.recordings, args.output, args.steps, args.interval_ms,
                                   args.joint_epochs, args.ridge, args.motion_ablation)))
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Planning benchmark: {error}\n")


if __name__ == "__main__":
    main()

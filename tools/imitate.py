"""CPU baseline for offline camera-to-trajectory imitation learning."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .research_results import records
else:
    from research_results import records

FEATURE_SHAPE = (12, 6)


def key(row):
    return (row["dataset"], row["scene"], row["frame"])


def examples(recording, targets):
    captures = {key(frame): frame for frame in records(recording / "frames.jsonl")}
    rig = None
    offsets = None
    features = []
    for sample in targets:
        frame = captures[key(sample)]
        cameras = sorted(frame["cameras"], key=lambda camera: camera["camera_id"])
        channels = tuple(camera["camera_id"] for camera in cameras)
        if rig is None:
            rig = channels
            offsets = sample["future_offset_ns"]
        if len(channels) < 2 or channels != rig or sample["future_offset_ns"] != offsets:
            raise ValueError("All samples must share the same camera channels and prediction horizon")
        pixels = []
        for camera in cameras:
            if (camera["timestamp_domain"] != frame["timestamp_domain"] or
                    abs(camera["timestamp_ns"] - frame["timestamp_ns"]) > 50_000_000):
                raise ValueError(f"Camera timestamp differs by more than 50 ms for {key(sample)}")
            image = cv2.imread(camera["image"], cv2.IMREAD_GRAYSCALE)
            if image is None or list(image.shape[::-1]) != camera["image_size"]:
                raise ValueError(f"Cannot read the calibrated image {camera['image']}")
            pixels.append(cv2.resize(image, FEATURE_SHAPE, interpolation=cv2.INTER_AREA).ravel())
        features.append(np.concatenate(pixels) / 255.)
    if not features:
        raise ValueError("No valid camera and future-ego pairs")
    return np.stack(features), rig, offsets


def fit(recording, targets, output, regularization):
    x, rig, offsets = examples(recording, targets)
    reference = np.asarray([row["recorded_xy"] for row in targets], dtype=float)
    if reference.shape != (len(x), len(offsets), 2) or not np.isfinite(reference).all():
        raise ValueError("Targets must have finite X/Y positions for every future time")
    y = reference.reshape(len(x), -1)
    center, intercept = x.mean(0), y.mean(0)
    x = x - center
    weights = np.linalg.solve(x.T @ x + regularization * np.eye(x.shape[1]), x.T @ (y - intercept))
    scenes = sorted({(row["dataset"], row["scene"]) for row in targets})
    with output.open("xb") as checkpoint:
        np.savez_compressed(checkpoint, center=center, intercept=intercept, weights=weights,
                            rig=np.asarray(rig), offsets=np.asarray(offsets), scenes=np.asarray(scenes))
    return {"training_frames": len(targets), "training_scenes": len(scenes)}


def predict(recording, targets, checkpoint, output):
    with np.load(checkpoint, allow_pickle=False) as model:
        training_scenes = {tuple(scene) for scene in model["scenes"]}
        if training_scenes & {(row["dataset"], row["scene"]) for row in targets}:
            raise ValueError("Use whole held-out scenes for evaluation")
        x, rig, offsets = examples(recording, targets)
        if list(rig) != model["rig"].tolist() or offsets != model["offsets"].tolist():
            raise ValueError("The training and evaluation camera rigs or horizons differ")
        prediction = ((x - model["center"]) @ model["weights"] + model["intercept"]).reshape(len(x), -1, 2)
    with output.open("x") as results:
        for row, xy in zip(targets, prediction):
            data = {field: row[field] for field in ("scene", "frame", "timestamp_ns", "timestamp_domain",
                                                    "frame_id", "units", "future_offset_ns")}
            data["predicted_xy"] = xy.tolist()
            results.write(json.dumps(data, allow_nan=False) + "\n")
    return {"evaluation_frames": len(targets)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--ridge", type=float, default=.1)
    evaluate = commands.add_parser("predict")
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    for command in (train, evaluate):
        command.add_argument("recording", type=Path)
        command.add_argument("targets", type=Path)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        targets = list(records(args.targets))
        if args.command == "fit":
            if not np.isfinite(args.ridge) or args.ridge <= 0:
                raise ValueError("Regularization must be positive and finite")
            report = fit(args.recording, targets, args.output, args.ridge)
        else:
            report = predict(args.recording, targets, args.checkpoint, args.output)
        print(json.dumps(report))
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Perception Studio: {error}\n")


if __name__ == "__main__":
    main()

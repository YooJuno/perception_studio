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
    return camera_features(records(recording / "frames.jsonl"), targets)


def camera_features(frames, targets):
    captures = {key(frame): frame for frame in frames}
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


def joint_encode(x, encoder, bias, channels):
    cameras = x.reshape(len(x), channels, -1)
    return np.tanh(cameras @ encoder + bias), cameras


def train_joint(x, y, channels, epochs, regularization):
    rng = np.random.default_rng(42)
    width = 24
    scale = np.maximum(x.std(0), .08)
    x = x / scale
    y_scale = np.maximum(y.std(0), .1)
    y = y / y_scale
    features = x.shape[1] // channels
    encoder = rng.normal(0, features**-.5, (features, width))
    bias = np.zeros(width)
    planner = rng.normal(0, (channels * width)**-.5, (channels * width, y.shape[1]))
    offset = np.zeros(y.shape[1])
    coefficient = regularization / (features * width)
    camera_rows = x.reshape(-1, features)
    initial_loss = final_loss = None
    for epoch in range(epochs + 1):
        encoded, _ = joint_encode(x, encoder, bias, channels)
        shared = encoded.reshape(len(x), -1)
        error = shared @ planner + offset - y
        loss = float(np.mean(error**2))
        if epoch == 0:
            initial_loss = loss
        if epoch == epochs:
            final_loss = loss
            break
        gradient = (2.0 / error.size) * error
        back = (gradient @ planner.T).reshape(encoded.shape) * (1 - encoded**2)
        # Differentiate the supervised waypoint loss through both components.
        encoder -= .035 * (camera_rows.T @ back.reshape(-1, width) + coefficient * encoder)
        bias -= .035 * back.sum((0, 1))
        planner -= .035 * (shared.T @ gradient + coefficient * planner)
        offset -= .035 * gradient.sum(0)
    if not np.isfinite(final_loss):
        raise ValueError("Joint training did not converge to finite parameters")
    return {"encoder": encoder, "encoder_bias": bias, "planner": planner,
            "planner_bias": offset, "feature_scale": scale, "waypoint_scale": y_scale}, {
                "normalized_loss_start": initial_loss, "normalized_loss_end": final_loss}


def velocity_prior(targets, steps):
    prior = np.asarray([row["constant_velocity_xy"] for row in targets], dtype=float)
    if prior.shape != (len(targets), steps, 2) or not np.isfinite(prior).all():
        raise ValueError("The constant-velocity prior must match every prediction horizon")
    return prior


def weight_sensors(x, targets, offsets, start, full_speed):
    # The first constant-velocity waypoint depends only on the last two measured poses.
    prior = velocity_prior(targets, len(offsets))
    speed = np.linalg.norm(prior[:, 0], axis=1) * (1e9 / offsets[0])
    x[:, start:] *= np.minimum(1., speed / full_speed)[:, None]


def fit(recording, targets, output, regularization, epochs=0, residual=False, features=None,
        feature_scale_floor=None, scale_blocks=()):
    x, rig, offsets = examples(recording, targets) if features is None else features
    reference = np.asarray([row["recorded_xy"] for row in targets], dtype=float)
    if reference.shape != (len(x), len(offsets), 2) or not np.isfinite(reference).all():
        raise ValueError("Targets must have finite X/Y positions for every future time")
    correction = reference - velocity_prior(targets, len(offsets)) if residual else reference
    y = correction.reshape(len(x), -1)
    center, intercept = x.mean(0), y.mean(0)
    x = x - center
    if epochs:
        params, report = train_joint(x, y - intercept, len(rig), epochs, regularization)
    else:
        penalty = regularization
        params = {}
        if feature_scale_floor is not None:
            params["ridge_scale"] = np.maximum(x.std(0), feature_scale_floor)
            # Give each extra sensor block one standardized feature's total variance budget.
            for block in scale_blocks:
                params["ridge_scale"][block] *= np.sqrt(params["ridge_scale"][block].size)
            x = x / params["ridge_scale"]
            if scale_blocks:
                params.update(sensor_start=scale_blocks[0].start, full_speed_mps=1.)
                weight_sensors(x, targets, offsets, params["sensor_start"], params["full_speed_mps"])
                params["weighted_mean"] = x.mean(0)
                x -= params["weighted_mean"]
            penalty *= len(x)
        params["weights"] = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (y - intercept))
        report = {}
    scenes = sorted({(row["dataset"], row["scene"]) for row in targets})
    with output.open("xb") as checkpoint:
        np.savez_compressed(checkpoint, center=center, intercept=intercept,
                            rig=np.asarray(rig), offsets=np.asarray(offsets), scenes=np.asarray(scenes),
                            velocity_residual=np.asarray(residual), **params)
    return {"training_frames": len(targets), "training_scenes": len(scenes),
            "velocity_residual": residual, **report}


def predict_features(model, targets, features):
    x, rig, offsets = features
    training_scenes = {tuple(scene) for scene in model["scenes"]}
    if training_scenes & {(row["dataset"], row["scene"]) for row in targets}:
        raise ValueError("Use whole held-out scenes for evaluation")
    if list(rig) != model["rig"].tolist() or offsets != model["offsets"].tolist():
        raise ValueError("The training and evaluation input channels or horizons differ")
    x = x - model["center"]
    if "encoder" in model:
        shared, _ = joint_encode(x / model["feature_scale"], model["encoder"], model["encoder_bias"], len(rig))
        residual = (shared.reshape(len(x), -1) @ model["planner"] + model["planner_bias"]) * model["waypoint_scale"]
    else:
        if "ridge_scale" in model:
            x = x / model["ridge_scale"]
        if "sensor_start" in model:
            weight_sensors(x, targets, offsets, model["sensor_start"].item(), model["full_speed_mps"].item())
            x -= model["weighted_mean"]
        residual = x @ model["weights"]
    prediction = (residual + model["intercept"]).reshape(len(x), -1, 2)
    if "velocity_residual" in model and model["velocity_residual"].item():
        prediction += velocity_prior(targets, len(offsets))
    return prediction


def predict(recording, targets, checkpoint, output, features=None):
    with np.load(checkpoint, allow_pickle=False) as model:
        prediction = predict_features(model, targets, examples(recording, targets) if features is None else features)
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
    train.add_argument("--joint-epochs", type=int, default=0, help="Joint camera encoder and waypoint-head training")
    train.add_argument("--velocity-residual", action="store_true", help="Learn the correction to the past-motion prior")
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
            if not 0 <= args.joint_epochs <= 2000:
                raise ValueError("Joint epochs must be between 0 and 2000")
            report = fit(args.recording, targets, args.output, args.ridge, args.joint_epochs, args.velocity_residual)
        else:
            report = predict(args.recording, targets, args.checkpoint, args.output)
        print(json.dumps(report))
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Perception Studio: {error}\n")


if __name__ == "__main__":
    main()

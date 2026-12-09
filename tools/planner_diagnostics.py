"""Compare planning results on identical recorded frames and local coordinate axes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

if __package__:
    from .research_results import aligned_trajectories, records
else:
    from research_results import aligned_trajectories, records


def summary(samples):
    values = np.array([(row["ade_m"], row["fde_m"], row["final_forward_error_m"], row["final_left_error_m"])
                       for row in samples])
    return {"frames": len(samples), "ade_m": float(values[:, 0].mean()), "fde_m": float(values[:, 1].mean()),
            "p95_fde_m": float(np.percentile(values[:, 1], 95)),
            "final_forward_bias_m": float(values[:, 2].mean()), "final_left_bias_m": float(values[:, 3].mean())}


def frame_metrics(targets, predictions):
    result = []
    for target, reference, plan in aligned_trajectories(targets, predictions):
        residual = plan - reference
        distances = np.linalg.norm(residual, axis=1)
        horizon = target["future_offset_ns"][-1] * 1e-9
        if horizon <= 0:
            raise ValueError("Evaluation horizon must be positive")
        observed_velocity = np.asarray(target["constant_velocity_xy"][-1], dtype=float) / horizon
        if observed_velocity.shape != (2,) or not np.isfinite(observed_velocity).all():
            raise ValueError("Invalid past-motion prior")
        speed = float(np.linalg.norm(observed_velocity))
        speed_band = "under_2_mps" if speed < 2 else "2_to_8_mps" if speed < 8 else "8_mps_and_up"
        result.append({"scene": target["scene"], "frame": target["frame"], "timestamp_ns": target["timestamp_ns"],
            "ade_m": float(distances.mean()), "fde_m": float(distances[-1]),
            "final_forward_error_m": float(residual[-1, 0]), "final_left_error_m": float(residual[-1, 1]),
            "start_speed_mps": speed, "start_speed_band": speed_band})
    if not result:
        raise ValueError("No matching trajectory frames")
    return result


def compare(targets, models):
    prior = frame_metrics(targets, [])
    reports = {}
    for name, predictions in (("constant_velocity", None), *models.items()):
        rows = frame_metrics(targets, predictions) if predictions is not None else prior
        speed_bands = defaultdict(list)
        scenes = defaultdict(list)
        for row in rows:
            speed_bands[row["start_speed_band"]].append(row)
            scenes[row["scene"]].append(row)
        changes = [{**row, "ade_delta_vs_velocity_m": row["ade_m"] - ref["ade_m"]}
                   for row, ref in zip(rows, prior)]
        worst = sorted(changes, key=lambda row: row["ade_delta_vs_velocity_m"], reverse=True)[:10]
        reports[name] = {**summary(rows),
                         "by_scene": {scene: summary(frames) for scene, frames in scenes.items()},
                         "by_start_speed": {band: summary(frames) for band, frames in speed_bands.items()},
                         "worst_vs_constant_velocity": [row for row in worst if row["ade_delta_vs_velocity_m"] > 0]}
    return {"protocol": "recorded_pose_open_loop", "models": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", type=Path)
    parser.add_argument("--predictions", metavar="NAME=PATH", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        models = {}
        for item in args.predictions:
            name, path = item.split("=", 1)
            if not name or name == "constant_velocity" or name in models:
                raise ValueError(f"Invalid or repeated model name: {name}")
            rows = list(records(Path(path)))
            if not rows:
                raise ValueError(f"Prediction file is empty: {path}")
            models[name] = rows
        report = compare(list(records(args.targets)), models)
        with args.output.open("x") as output:
            json.dump(report, output, indent=2, allow_nan=False)
        print(json.dumps({name: {key: result[key] for key in ("frames", "ade_m", "fde_m")}
                          for name, result in report["models"].items()}))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Planning diagnostics: {error}\n")


if __name__ == "__main__":
    main()

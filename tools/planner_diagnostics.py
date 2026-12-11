"""Compare planning results on identical recorded frames and local coordinate axes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

if __package__:
    from .research_results import MAX_POSE_GAP_NS, aligned_trajectories, records
else:
    from research_results import MAX_POSE_GAP_NS, aligned_trajectories, records

DRIFT_THRESHOLD_M = .5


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
            "timestamp_domain": target.get("timestamp_domain", ""),
            "ade_m": float(distances.mean()), "fde_m": float(distances[-1]),
                       "recorded_max_displacement_m": float(np.linalg.norm(reference, axis=1).max()),
                       "predicted_max_displacement_m": float(np.linalg.norm(plan, axis=1).max()),
            "final_forward_error_m": float(residual[-1, 0]), "final_left_error_m": float(residual[-1, 1]),
            "start_speed_mps": speed, "start_speed_band": speed_band, "motion_labels": target.get("motion_labels", [])})
    if not result:
        raise ValueError("No matching trajectory frames")
    return result


def motion_summaries(scenes):
    episodes = defaultdict(list)
    for rows in scenes.values():
        previous = None
        for row in sorted(rows, key=lambda sample: (sample["timestamp_domain"], sample["timestamp_ns"])):
            adjacent = (previous is not None and row["timestamp_domain"] == previous["timestamp_domain"] and
                        0 < row["timestamp_ns"] - previous["timestamp_ns"] <= MAX_POSE_GAP_NS)
            for label in sorted(set(row["motion_labels"])):
                if not adjacent or label not in previous["motion_labels"]:
                    episodes[label].append([])
                episodes[label][-1].append(row)
            previous = row
    reports = {}
    for label, segments in episodes.items():
        episode_metrics = [summary(rows) for rows in segments]
        reports[label] = {**summary([frame for rows in segments for frame in rows]), "episodes": len(segments),
                          "episode_macro_ade_m": float(np.mean([row["ade_m"] for row in episode_metrics])),
                          "episode_macro_fde_m": float(np.mean([row["fde_m"] for row in episode_metrics]))}
    return reports


def stationary_drift(rows):
    displacement = [row["predicted_max_displacement_m"] for row in rows if
                    "stationary" in row["motion_labels"] and row["recorded_max_displacement_m"] <= DRIFT_THRESHOLD_M]
    if not displacement:
        return None
    return {"threshold_m": DRIFT_THRESHOLD_M, "frames": len(displacement),
            "frames_above_threshold": sum(value > DRIFT_THRESHOLD_M for value in displacement),
            "p95_max_displacement_m": float(np.percentile(displacement, 95))}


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
        scene_summaries = {scene: summary(frames) for scene, frames in scenes.items()}
        reports[name] = {**summary(rows),
                         "scene_macro_ade_m": float(np.mean([row["ade_m"] for row in scene_summaries.values()])),
                         "scene_macro_fde_m": float(np.mean([row["fde_m"] for row in scene_summaries.values()])),
                         "by_scene": scene_summaries,
                         "by_start_speed": {band: summary(frames) for band, frames in speed_bands.items()},
                         "by_motion": motion_summaries(scenes),
                         "stationary_drift": stationary_drift(rows),
                         "worst_vs_constant_velocity": [row for row in worst if row["ade_delta_vs_velocity_m"] > 0]}
    return {"protocol": "recorded_pose_open_loop", "episode_max_start_gap_ms": MAX_POSE_GAP_NS / 1e6, "models": reports}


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

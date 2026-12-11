"""Export recorded-trajectory comparisons with the original camera image."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .planner_benchmark import MODELS, MOTION_MODELS
    from .research_results import aligned_trajectories, records, save_scene, scene_payload
else:
    from planner_benchmark import MODELS, MOTION_MODELS
    from research_results import aligned_trajectories, records, save_scene, scene_payload


LABELS = {"stop": "Stopping", "restart": "Restarting", "left_turn": "Left turn", "right_turn": "Right turn",
          "stationary": "Stationary"}
NAMES = ("Recorded", "Constant velocity", "Joint direct", "Joint residual")
MOTION_NAMES = ("Recorded", "Constant velocity", "Past motion", "Past motion + cameras")
COLORS = ("#293849", "#a45e24", "#7161a3", "#126e8e")


def export_case(frame, target, paths, errors, event, destination, names=NAMES):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cameras = sorted(frame["cameras"], key=lambda row: row["camera_id"])
    camera = next((row for row in cameras if row["camera_id"] in ("image_02", "CAM_FRONT")), cameras[0])
    pixels = cv2.imread(camera["image"], cv2.IMREAD_COLOR)
    if pixels is None or list(pixels.shape[1::-1]) != camera["image_size"]:
        raise ValueError(f"Cannot read review camera {camera['image']}")

    name = LABELS.get(event, "Trajectory comparison")
    horizon = target["future_offset_ns"][-1] / 1e9
    figure, (image, map_axes) = plt.subplots(1, 2, figsize=(11.2, 5.8), gridspec_kw={"width_ratios": [1.35, 1.]})
    figure.subplots_adjust(left=.05, bottom=.18, right=.955, top=.78, wspace=.2)
    figure.text(.05, .923, name, fontsize=20, fontweight="bold", color="#192b42")
    figure.text(.05, .865, f"{frame['scene']} · Frame {frame['frame']}", fontsize=10, color="#4a5c71")
    figure.text(.05, .815, "ADE   " + "   /   ".join(f"{label} {value:.2f} m" for label, value in zip(names[1:], errors)),
                fontsize=10, color="#4a5c71")
    image.imshow(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    image.set_title("Front camera", loc="left", fontsize=11)
    image.set_axis_off()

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
    map_axes.set_aspect("equal", adjustable="datalim")
    map_axes.grid(color="#e1e6ed", linewidth=.8)
    figure.legend(*map_axes.get_legend_handles_labels(), loc="lower center", frameon=False, ncol=4, fontsize=9)
    destination.mkdir(parents=True)
    figure.savefig(destination / "review.png", dpi=175)
    plt.close(figure)
    if not cv2.imwrite(str(destination / "front.png"), pixels):
        raise OSError("Could not save the review camera image")
    scene = scene_payload(dict(frame, timestamp_ns=target["timestamp_ns"]), "held-out planning comparison", "ego_flu")
    scene.update(T_world_frame=frame["world_from_ego"], vector_map=overlay)
    save_scene(destination / "scene.json", scene)
    comparison_index = 1 if names == MOTION_NAMES else 0
    metadata = {"protocol": "recorded_pose_open_loop", "token": frame["frame"], "scene": frame["scene"],
                "event": name, "motion_labels": target["motion_labels"], "timestamp_ns": target["timestamp_ns"],
                "model_ade_m": dict(zip(names[1:], errors)), "delta": errors[-1] - errors[comparison_index]}
    (destination / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def review(recordings, benchmark, output):
    targets = list(records(benchmark / "targets.jsonl"))
    is_ablation = bool(targets and "history_xy_yaw" in targets[0])
    models = MOTION_MODELS if is_ablation else MODELS
    names = MOTION_NAMES if is_ablation else NAMES
    frames = {(row["dataset"], row["scene"], row["frame"]): row
              for recording in recordings for row in records(recording / "frames.jsonl")}
    results = [list(aligned_trajectories(targets, list(records(benchmark / f"{model}.jsonl")))) for model, _ in models]
    cases = []
    for (target, measured, first), (_, _, second) in zip(*results):
        plans = [np.asarray(target["constant_velocity_xy"]), first, second]
        errors = [float(np.linalg.norm(plan - measured, axis=1).mean()) for plan in plans]
        cases.append((target, [measured, *plans], errors))
    comparison_index = 1 if is_ablation else 0
    ranked = sorted(cases, key=lambda row: (-abs(row[2][-1] - row[2][comparison_index]), row[0]["scene"], row[0]["frame"]))
    chosen = {}
    for name in LABELS:
        item = next((row for row in ranked if name in row[0]["motion_labels"] and row[0]["frame"] not in chosen), None)
        if item is not None:
            chosen[item[0]["frame"]] = (name, item)
    if not chosen and ranked:
        chosen[ranked[0][0]["frame"]] = ("worst", ranked[0])
    if not chosen:
        raise ValueError("No held-out predictions for the review")
    for token, (event, (target, paths, errors)) in chosen.items():
        frame = frames[(target["dataset"], target["scene"], token)]
        if frame["ego_timestamp_ns"] != target["timestamp_ns"] or frame["timestamp_domain"] != target["timestamp_domain"]:
            raise ValueError(f"Review recording time does not match the target for {token}")
        export_case(frame, target, paths, errors, event, output / token, names)
    return {"scenes": list(chosen), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(review(args.recordings, args.benchmark, args.output)))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Planning review: {error}\n")

"""Replay scored NAVSIM trajectories on the original camera and map."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

if __package__:
    from .navsim_branches import read_details
    from .navsim_evaluation import NAVSIM_ROOT, SCRIPT_DIR, SPLITS, load_predictions, read_score_rows, split_tokens
else:
    from navsim_branches import read_details
    from navsim_evaluation import NAVSIM_ROOT, SCRIPT_DIR, SPLITS, load_predictions, read_score_rows, split_tokens

METRICS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
           "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "lane_keeping",
           "history_comfort", "two_frame_extended_comfort")


def stage_metrics(row, stage):
    suffix = f"_stage_{'one' if stage == 'first' else 'two'}"
    values = {field: float(row[field + suffix]) for field in METRICS if row.get(field + suffix)}
    values["score"] = float(row["score"])
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite values in the official NAVSIM report")
    return values


def choose_tokens(options, candidates, baseline, model, branches=None):
    if options.token:
        if len(set(options.token)) != len(options.token) or not set(options.token) <= candidates:
            raise ValueError("Choose distinct native tokens from the selected stage")
        return options.token
    if options.selection == "weighted-loss":
        if branches is None:
            raise ValueError("Weighted loss selection needs Stage 2 scores with branch details")
        return sorted((token for token in candidates if branches[token]["epdms_loss"] > 1e-9),
                      key=lambda token: (-branches[token]["epdms_loss"], token))[:options.count]
    deltas = {token: model[token]["score"] - baseline[token]["score"] for token in candidates}
    if options.selection == "regressions":
        return sorted((token for token in candidates if deltas[token] < -1e-9),
                      key=lambda token: (deltas[token], token))[:options.count]
    if options.selection == "improvements":
        return sorted((token for token in candidates if deltas[token] > 1e-9),
                      key=lambda token: (-deltas[token], token))[:options.count]
    return sorted(candidates, key=lambda token: (model[token]["score"], token))[:options.count]


def scene_loader(dataset, split, stage, tokens, maps):
    os.environ["NUPLAN_MAPS_ROOT"] = str(maps)
    sys.path.insert(0, str(NAVSIM_ROOT))
    from hydra.utils import instantiate
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataloader import SceneLoader
    from omegaconf import OmegaConf

    config = SCRIPT_DIR / "config/common/train_test_split"
    frame_filter = instantiate(OmegaConf.load(config / "scene_filter" / f"{split}.yaml"))
    frame_filter.include_synthetic_scenes = stage == "second"
    if stage == "first":
        frame_filter.tokens = list(tokens)
    else:
        frame_filter.tokens = []
        frame_filter.synthetic_scene_tokens = list(tokens)
    data_split = yaml.safe_load((config / f"{split}.yaml").read_text())["data_split"]
    sensors = SensorConfig.build_no_sensors()
    sensors.cam_f0 = [frame_filter.num_history_frames - 1]
    synthetic = dataset / split
    return SceneLoader(data_path=dataset / "navsim_logs" / data_split,
                       original_sensor_path=dataset / "sensor_blobs" / data_split,
                       synthetic_scenes_path=synthetic / "synthetic_scene_pickles",
                       synthetic_sensor_path=synthetic / "sensor_blobs",
                       scene_filter=frame_filter, sensor_config=sensors)


def render(scene, output, stage, paths, metrics, branch=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from navsim.visualization.bev import add_configured_bev_on_ax, add_oriented_box_to_bev_ax, add_trajectory_to_bev_ax
    from navsim.visualization.camera import add_camera_ax
    from navsim.visualization.config import TRAJECTORY_CONFIG
    from navsim.visualization.plots import configure_ax, configure_bev_ax

    sys.path.insert(0, str(NAVSIM_ROOT.parents[1] / "modules/vision/python"))
    from studio_scene_io import save_scene

    last = scene.frames[scene.scene_metadata.num_history_frames - 1]
    camera = last.cameras.cam_f0
    if camera.image is None:
        raise ValueError(f"The front camera is missing for scene {scene.scene_metadata.initial_token}")
    token = scene.scene_metadata.initial_token
    figure = plt.figure(figsize=(11.2, 5.8), facecolor="white")
    layout = figure.add_gridspec(1, 2, left=.042, right=.962, top=.76, bottom=.16,
                                 wspace=.055, width_ratios=[1.12, 1.])
    camera_axes, map_axes = (figure.add_subplot(layout[0, col]) for col in (0, 1))
    add_camera_ax(camera_axes, camera)
    camera_axes.set_axis_off()
    camera_axes.set_title("Front camera", loc="left", fontsize=11, pad=10)
    add_configured_bev_on_ax(map_axes, scene.map_api, last)
    configure_ax(configure_bev_ax(map_axes))
    bounds = np.vstack([trajectory.poses[:, :2] for _, trajectory in paths])
    forward, lateral = bounds.T
    map_axes.set_xlim(max(8., float(lateral.max()) + 5), min(-8., float(lateral.min()) - 5))
    map_axes.set_ylim(min(-6., float(forward.min()) - 4), max(12., float(forward.max()) + 6))
    map_axes.set_title("Rear-axle trajectories · 4 s", loc="left", fontsize=11, pad=10)
    styles = ("#a35820", "#156dc5", "#167a69")
    lines, legend = [], []
    for index, (name, trajectory) in enumerate(paths):
        colour = styles[index]
        add_trajectory_to_bev_ax(map_axes, trajectory, {**TRAJECTORY_CONFIG["agent"], "line_color": colour,
                                                       "marker_edge_color": colour, "line_width": 2.4})
        if index < 2:
            footprint = CarFootprint.build_from_rear_axle(
                rear_axle_pose=StateSE2(*trajectory.poses[-1]), vehicle_parameters=get_pacifica_parameters())
            add_oriented_box_to_bev_ax(map_axes, footprint.oriented_box, {
                **TRAJECTORY_CONFIG["agent"], "line_color": colour, "fill_color": colour,
                "fill_color_alpha": .12, "line_style": "--", "line_width": 1.1,
            }, add_heading=False)
        legend.append(Line2D([0], [0], color=colour, lw=2.4, label=name))
        points = [[0., 0., 0.], *[[float(x), float(y), 0.] for x, y, _ in trajectory.poses]]
        lines.append({"id": f"trajectory-{index}", "class_name": name, "points": points})
    figure.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False, fontsize=9)
    figure.text(.042, .917, "NAVSIM trajectory review", fontsize=19, fontweight="bold", color="#192b42")
    first_score, second_score = (result["score"] for _, result in metrics)
    figure.text(.042, .850, f"{token}   ·   {stage.capitalize()} stage   ·   "
                           f"{metrics[0][0]} {first_score:.3f}   /   {metrics[1][0]} {second_score:.3f}",
                fontsize=10, color="#4a5c71")
    penalties = (("no_at_fault_collisions", "No at-fault collision"), ("drivable_area_compliance", "Drivable area"),
                 ("driving_direction_compliance", "Driving direction"), ("traffic_light_compliance", "Traffic lights"))
    changes = []
    for field, label in penalties:
        old, new = (values.get(field) for _, values in metrics)
        if old is not None and new is not None and old != new:
            changes.append(f"{label} {old:g} → {new:g}")
    if changes:
        figure.text(.042, .802, "   ·   ".join(changes), fontsize=9.5, color="#4a5c71")
    output.mkdir(parents=True)
    figure.savefig(output / "review.png", dpi=175)
    plt.close(figure)
    Image.fromarray(camera.image).save(output / "front.png")
    snapshot = {
        "schema_version": 1, "type": "SceneSnapshot", "scene_id": token,
        "timestamp_ns": int(last.timestamp) * 1000, "timestamp_domain": "navsim_log_clock",
        "frame_id": "ego_flu", "units": "meters", "source": "prediction",
        "provenance": {"producer": "perception_studio.navsim_review", "dataset_id": "navsim",
                       "model_id": "trajectory-comparison"},
        "vector_map": lines[:2],
    }
    save_scene(output / "scene.json", snapshot)
    if len(lines) == 3:
        save_scene(output / "reference.json", {
            **snapshot, "source": "ground_truth", "vector_map": lines[2:],
            "provenance": {"producer": "official NAVSIM scene", "dataset_id": "navsim", "annotation_origin": "dataset"},
        })
    report = {"token": token, "stage": stage, "map": scene.scene_metadata.map_name,
              "models": dict(metrics), "delta": second_score - first_score}
    if branch is not None:
        report["branch"] = branch
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--split", choices=SPLITS, default=SPLITS[0])
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--stage", choices=("first", "second"), default="first")
    parser.add_argument("--baseline", required=True, type=Path, help="Trajectory JSONL for the chosen stage")
    parser.add_argument("--candidate", required=True, type=Path, help="Trajectory JSONL for the chosen stage")
    parser.add_argument("--baseline-scores", required=True, type=Path, help="Official two-stage score CSV")
    parser.add_argument("--candidate-scores", required=True, type=Path, help="Official two-stage score CSV")
    parser.add_argument("--baseline-name", default="Baseline")
    parser.add_argument("--candidate-name", default="Candidate")
    parser.add_argument("--token", action="append")
    parser.add_argument("--selection", choices=("regressions", "improvements", "lowest", "weighted-loss"),
                        default="regressions")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.count <= 0 or args.baseline_name == args.candidate_name:
            raise ValueError("Choose a positive scene count and distinct model names")
        if not (args.maps / "nuplan-maps-v1.0.json").is_file():
            raise ValueError("Select the extracted nuPlan maps directory")
        first, second = split_tokens(args.split, args.group)
        stage_tokens = first if args.stage == "first" else second
        baseline_path = load_predictions(args.baseline, stage_tokens, "baseline")
        candidate_path = load_predictions(args.candidate, stage_tokens, "candidate")
        baseline_rows = read_score_rows(args.baseline_scores, first | second)
        candidate_rows = read_score_rows(args.candidate_scores, first | second)
        baseline = {token: stage_metrics(baseline_rows[token], args.stage) for token in stage_tokens}
        candidate = {token: stage_metrics(candidate_rows[token], args.stage) for token in stage_tokens}
        baseline_branches = candidate_branches = None
        if args.stage == "second":
            baseline_branches = read_details(args.baseline_scores, (first, second))
            candidate_branches = read_details(args.candidate_scores, (first, second))
        if args.selection == "weighted-loss" and (baseline_branches is None or candidate_branches is None):
            raise ValueError("Weighted loss selection needs Stage 2 scores from --branch-details for both models")
        chosen = choose_tokens(args, stage_tokens, baseline, candidate, candidate_branches)
        if not chosen:
            print(json.dumps({"scenes": []}))
            return
        loader = scene_loader(args.dataset.resolve(), args.split, args.stage, chosen, args.maps.resolve())
        from navsim.common.dataclasses import Trajectory
        for token in chosen:
            if token not in loader.tokens:
                raise ValueError(f"NAVSIM could not load the selected token: {token}")
            scene = loader.get_scene_from_token(token)
            paths = [(args.baseline_name, Trajectory(baseline_path[token])),
                     (args.candidate_name, Trajectory(candidate_path[token]))]
            if args.stage == "first":
                paths.append(("Recorded trajectory", scene.get_future_trajectory()))
            branch = None
            if baseline_branches is not None and candidate_branches is not None:
                old, new = baseline_branches[token], candidate_branches[token]
                if old["parent"] != new["parent"]:
                    raise ValueError(f"Different Stage 1 parents for {token}")
                branch = {"parent": old["parent"], "models": [{"name": args.baseline_name, **old},
                                                              {"name": args.candidate_name, **new}]}
            render(scene, args.output / token, args.stage, paths,
                   [(args.baseline_name, baseline[token]), (args.candidate_name, candidate[token])], branch)
        print(json.dumps({"scenes": chosen, "output": str(args.output.resolve())}))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"NAVSIM review: {error}\n")


if __name__ == "__main__":
    main()

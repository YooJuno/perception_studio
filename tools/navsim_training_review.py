"""Export original map and trajectory cases from a verified NAVSIM training run."""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

if __package__:
    from .navsim_training import CONFIG, UPSTREAM, OFFSETS_NS, source_inputs, trajectory_errors, sha256, write_json
else:
    from navsim_training import CONFIG, UPSTREAM, OFFSETS_NS, source_inputs, trajectory_errors, sha256, write_json


def choose_cases(rows, count):
    if count < 1:
        raise ValueError("Choose a positive number of review cases")
    ranked = []
    for row in rows:
        target = [row["recorded_xyh"]]
        model = trajectory_errors([row["predicted_xyh"]], target)
        baseline = trajectory_errors([row["constant_velocity_xyh"]], target)
        ranked.append((model["ade_m"] - baseline["ade_m"], model["ade_m"], row))
    regressions = sorted((value for value in ranked if value[0] > 1e-9), key=lambda value: (-value[0], value[2]["token"]))
    selected = [value[2] for value in regressions[:max(1, count // 2)]]
    for _, _, row in sorted(ranked, key=lambda value: (-value[1], value[2]["token"])):
        if len(selected) >= count:
            break
        if row["token"] not in {value["token"] for value in selected}:
            selected.append(row)
    return selected


def render(scene, row, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from navsim.common.dataclasses import Trajectory
    from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
    from navsim.visualization.config import TRAJECTORY_CONFIG
    from navsim.visualization.plots import configure_ax, configure_bev_ax

    sys.path.insert(0, str(UPSTREAM.parents[1] / "modules/vision/python"))
    from studio_scene_io import save_scene

    current = scene.frames[scene.scene_metadata.num_history_frames - 1]
    real = scene.get_future_trajectory(num_trajectory_frames=8).poses
    if not np.allclose(real, row["recorded_xyh"], atol=1e-6, rtol=1e-6):
        raise ValueError("A review trajectory does not match its original scene's future poses")
    paths = [("Constant velocity", row["constant_velocity_xyh"], "#b47726"),
             ("EgoStatusMLP", row["predicted_xyh"], "#247ac3"),
             ("Recorded", row["recorded_xyh"], "#23805c")]
    model = trajectory_errors([row["predicted_xyh"]], [real])
    baseline = trajectory_errors([row["constant_velocity_xyh"]], [real])
    delta = model["ade_m"] - baseline["ade_m"]
    figure, axes = plt.subplots(figsize=(9, 7), facecolor="white")
    try:
        figure.subplots_adjust(left=.075, right=.97, top=.78, bottom=.13)
        add_configured_bev_on_ax(axes, scene.map_api, current)
        configure_ax(configure_bev_ax(axes))
        lines, handles = [], []
        for index, (name, values, color) in enumerate(paths):
            poses = np.asarray(values, dtype=np.float32)
            trajectory = Trajectory(poses)
            add_trajectory_to_bev_ax(axes, trajectory, {**TRAJECTORY_CONFIG["agent"], "line_color": color,
                    "marker_edge_color": color, "line_width": 2.5, "line_style": ("--", "--", "-")[index],
                    "marker": ("^", "s", "o")[index], "marker_size": (5, 6, 4)[index], "zorder": (4, 5, 3)[index]})
            handles.append(matplotlib.lines.Line2D([0], [0], color=color, lw=2.5,
                            linestyle=("--", "--", "-")[index], marker=("^", "s", "o")[index], label=name))
            axes.annotate(name + " 4 s", xy=(poses[-1, 1], poses[-1, 0]),
                          xytext=((14, 13), (14, -22), (-12, 13))[index], textcoords="offset points",
                          color=color, fontsize=9, ha="right" if index == 2 else "left")
            lines.append({"id": "trajectory-" + str(index), "class_name": name,
                          "points": [[0., 0., 0.]] + [[float(x), float(y), 0.] for x, y, _ in poses]})
        bounds = np.vstack([np.asarray(path[1])[:, :2] for path in paths])
        forward, lateral = bounds.T
        axes.set_xlim(max(8., float(lateral.max()) + 5), min(-8., float(lateral.min()) - 5))
        axes.set_ylim(min(-6., float(forward.min()) - 4), max(12., float(forward.max()) + 6))
        axes.set_title("Original map and objects · rear-axle trajectories · 4 s", loc="left", fontsize=11)
        figure.text(.075, .94, "NAVSIM held-out trajectory", fontsize=18, fontweight="bold", color="#192b42")
        figure.text(.075, .895, scene.scene_metadata.log_name + "  ·  " + row["token"], fontsize=8, color="#4a5c71")
        figure.text(.075, .85, f"ADE / FDE:  Constant velocity {baseline['ade_m']:.2f} / {baseline['fde_m']:.2f} m"
                    f"     EgoStatusMLP {model['ade_m']:.2f} / {model['fde_m']:.2f} m", fontsize=10)
        figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
        output.mkdir(parents=True)
        figure.savefig(output / "review.png", dpi=145)
    finally:
        plt.close(figure)
    snapshot = {"schema_version": 1, "type": "SceneSnapshot", "scene_id": row["token"],
                "timestamp_ns": int(current.timestamp) * 1000, "timestamp_domain": "navsim_log_clock",
                "frame_id": "ego_flu", "units": "meters", "source": "prediction",
                "provenance": {"producer": "perception_studio.navsim_training_review", "dataset_id": "navsim",
                               "model_id": "EgoStatusMLP-vs-ConstantVelocity"}, "vector_map": lines[:2]}
    save_scene(output / "scene.json", snapshot)
    save_scene(output / "reference.json", {**snapshot, "source": "ground_truth", "vector_map": lines[2:],
        "provenance": {"producer": "official NAVSIM scene", "dataset_id": "navsim", "annotation_origin": "dataset"}})
    write_json(output / "metrics.json", {"token": row["token"], "protocol": "recorded_pose_open_loop",
               "scene": scene.scene_metadata.log_name, "event": "Model regression" if delta > 0 else "Trajectory error",
               "delta": delta, "camera_available": False, "map": scene.scene_metadata.map_name,
               "models": {"constant_velocity": baseline, "ego_status_mlp": model}})


def export(args, stage):
    record_path = args.run / "provenance.json"
    record = json.loads(record_path.read_text())
    kind = record.get("type")
    if kind not in ("NavsimOriginalTraining", "NavsimCheckpointVerification") or record.get("schema_version") != 1:
        raise ValueError("Choose an original NAVSIM training or checkpoint verification run")
    dataset = record["dataset"]
    source = SimpleNamespace(logs=Path(dataset["logs"]), maps=Path(dataset["maps"]), sensors=Path(dataset["sensor_root"]))
    actual = source_inputs(source)
    if (actual["source"] != record["source"] or any(actual["dataset"][key] != dataset[key]
            for key in ("train_logs", "val_logs", "log_sha256", "map_sha256"))):
        raise ValueError("The original map or held-out recordings changed after validation")
    names = ("predictions.jsonl", "summary.json") if kind == "NavsimCheckpointVerification" else (
        "trained-validation/predictions.jsonl", "trained-validation/summary.json")
    for name in names:
        if record["artifacts"][name] != sha256(args.run / name):
            raise ValueError("A validation prediction or summary changed after its recorded run")
    rows = [json.loads(line) for line in (args.run / names[0]).read_text().splitlines() if line.strip()]
    if len({row["token"] for row in rows}) != len(rows) or any(
            not re.fullmatch("[0-9a-f]{16}", row["token"])
            or row["frame_id"] != "navsim_rear_axle" or row["units"] != "meters_radians"
            or row["future_offset_ns"] != OFFSETS_NS.tolist() for row in rows):
        raise ValueError("Expected unique native NAVSIM validation trajectories and physical time offsets")
    summary = json.loads((args.run / names[1]).read_text())
    targets = [row["recorded_xyh"] for row in rows]
    models = {}
    for key, name, field in (("constant_velocity", "Constant velocity", "constant_velocity_xyh"),
                              ("ego_status_mlp", "EgoStatusMLP", "predicted_xyh")):
        metrics = trajectory_errors([row[field] for row in rows], targets)
        expected = summary["ConstantVelocity" if key == "constant_velocity" else "EgoStatusMLP"]
        if metrics != expected:
            raise ValueError("The validation summary does not match all saved trajectories")
        models[key] = {**metrics, "frames": metrics["samples"], "display_name": name}
    selected = choose_cases(rows, args.count)
    os.environ["NUPLAN_MAPS_ROOT"] = str(source.maps)
    sys.path.insert(0, str(UPSTREAM))
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.common.dataclasses import SensorConfig
    from navsim.common.dataloader import SceneLoader
    scene_filter = instantiate(OmegaConf.load(CONFIG / "common/train_test_split/scene_filter/all_scenes.yaml"))
    scene_filter.log_names = dataset["val_logs"]
    scene_filter.tokens = [row["token"] for row in selected]
    scenes = SceneLoader(data_path=source.logs, original_sensor_path=source.sensors,
                         scene_filter=scene_filter, sensor_config=SensorConfig.build_no_sensors())
    if set(scenes.tokens) != set(scene_filter.tokens):
        raise ValueError("Selected review cases are missing from the original held-out logs")
    for index, row in enumerate(selected):
        print(f"Rendering {index + 1}/{len(selected)} {row['token']}", flush=True)
        render(scenes.get_scene_from_token(row["token"]), row, stage / "review" / row["token"])
    write_json(stage / "comparison.json", {"protocol": "recorded_pose_open_loop", "dataset": "OpenScene Mini",
               "scope": summary["scope"], "model_order": ["constant_velocity", "ego_status_mlp"], "models": models,
               "case_selection": "Largest regressions followed by largest model displacement errors",
               "review_tokens": [row["token"] for row in selected]})
    return {"type": "NavsimTrainingReview", "schema_version": 1, "source": actual["source"],
            "validation_run_sha256": sha256(record_path), "dataset": dataset,
            "runtime": {"python": platform.python_version()},
            "artifacts": {str(path.relative_to(stage)): sha256(path) for path in stage.rglob("*") if path.is_file()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.run, args.output = args.run.absolute(), args.output.absolute()
    try:
        if os.path.lexists(args.output):
            raise FileExistsError("Choose a new trajectory review directory")
        if args.count < 1:
            raise ValueError("Choose a positive number of review cases")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".navsim-review-", dir=args.output.parent) as directory:
            stage = Path(directory) / "result"
            stage.mkdir()
            record = export(args, stage)
            write_json(stage / "provenance.json", record)
            if os.path.lexists(args.output):
                raise FileExistsError("Another process created the review output")
            stage.rename(args.output)
        print(args.output)
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"NAVSIM training review: {error}\n")


if __name__ == "__main__":
    main()

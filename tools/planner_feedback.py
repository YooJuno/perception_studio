"""Run trained sensor folds in a bounded Waymax ego simulation."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
import signal
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .feedback_render import render
    from .feedback_neural import training
    from .feedback_simulation import active_policies, MAX_SHIFT, MAX_YAW, MIN_SUPPORT, OFFSETS, segments, run_segment
    from .imitate import key
    from .nuscenes_download import cancel
    from .occupancy_alignment import reference_boxes
    from .planner_benchmark import MOTION_HISTORY_NS
    from .planner_review import kitti_drives
    from .planner_sensors import align_inputs, causal_targets
    from .processing_queue import digest, read_json, write_json
    from .research_results import future_trajectory_targets, records
    from .waymax_feedback import dynamics
    from .waymax_runtime import REVISION, prepare
else:
    from feedback_render import render
    from feedback_neural import training
    from feedback_simulation import active_policies, MAX_SHIFT, MAX_YAW, MIN_SUPPORT, OFFSETS, segments, run_segment
    from imitate import key
    from nuscenes_download import cancel
    from occupancy_alignment import reference_boxes
    from planner_benchmark import MOTION_HISTORY_NS
    from planner_review import kitti_drives
    from planner_sensors import align_inputs, causal_targets
    from processing_queue import digest, read_json, write_json
    from research_results import future_trajectory_targets, records
    from waymax_feedback import dynamics
    from waymax_runtime import REVISION, prepare


def inputs(manifest, comparison, datasets):
    report = read_json(comparison / "comparison.json")
    if (not report.get("sensor_ablation") or report["future_offset_ns"] != OFFSETS or
            report["split_strategy"] != "leave_one_scene_out"):
        raise ValueError("Open a three-second camera + LiDAR comparison")
    if manifest.is_file():
        if manifest.name != "frames.jsonl":
            raise ValueError("Expected a prepared recording")
        manifest = manifest.parent
    dataset = report["sensor_dataset"]
    if dataset == "kitti-raw":
        drives = report["kitti_poses"]
        folders = [folder for folder in kitti_drives(manifest, datasets)
                   if drives.get(next(records(folder / "frames.jsonl"))["scene"], {}).get("included")]
    elif dataset == "nuscenes":
        folders = [manifest]
    else:
        raise ValueError("Unsupported sensor rig")
    frames = [row for folder in folders for row in records(folder / "frames.jsonl")]
    if not frames or any(r["dataset"] != dataset for r in frames) or len(set(map(key, frames))) != len(frames):
        raise ValueError("Reopen the original sensor recording")
    targets = list(future_trajectory_targets(frames, 6, OFFSETS[0], history_offsets_ns=MOTION_HISTORY_NS))
    targets = causal_targets(frames, targets)
    if not targets or targets != list(records(comparison / "targets.jsonl")):
        raise ValueError("Recording, poses or split changed. Run the sensor comparison again.")
    source = align_inputs(frames, targets)
    grouped = defaultdict(list)
    for target in targets:
        row = source[key(target)]
        if sorted(c["camera_id"] for c in row["cameras"]) != report["camera_channels"]:
            raise ValueError("Camera channels no longer match training")
        grouped[target["scene"]].append(target)
    if [fold["test_scene"] for fold in report["folds"]] != sorted(grouped):
        raise ValueError("The original training folds do not match the recording")
    annotations = None
    if dataset == "nuscenes":
        raw = Path(frames[0]["lidar"]).parents[2]
        if (raw / "v1.0-mini" / "sample_annotation.json").is_file():
            annotations = reference_boxes(raw, manifest)
    return report, source, grouped, annotations


def checkpoints(folder, index, fold, scenes):
    models, hashes = {}, {}
    for name, variant in (("motion", "motion_residual"), ("fusion", "motion_fused_residual")):
        filename = f"fold-{index:02d}-{variant}.npz"
        if fold["models"][variant]["checkpoint"] != filename:
            raise ValueError("Unexpected sensor checkpoint path")
        path = folder / filename
        hashes[name] = digest(path)
        with np.load(path, allow_pickle=False) as archive:
            weights = {k: archive[k] for k in archive.files}
        trained = set(map(tuple, weights["scenes"]))
        expected = {(fold["test_dataset"], s) for s in scenes if s != fold["test_scene"]}
        if trained != expected or not weights["velocity_residual"].item():
            raise ValueError("Invalid training split or model type")
        models[name] = weights
    return models, hashes


def evaluate(manifest, comparison, cache, output, neural=False, environment=None):
    if output.exists():
        raise ValueError("Choose a new feedback folder")
    report, frames, groups, annotations = inputs(manifest, comparison, cache.parent / "datasets")
    baselines = {}
    for name in ("motion_residual", "motion_fused_residual", "low_speed_blend"):
        baselines[name] = {(r["scene"], r["frame"]): r["predicted_xy"]
                           for r in records(comparison / (name + ".jsonl"))}
    prepare(cache)
    episodes, skipped, hashes = [], [], {}
    output.parent.mkdir(parents=True, exist_ok=True)
    policies = active_policies(neural)
    with TemporaryDirectory(dir=output.parent) as work, ExitStack() as stack:
        stage = Path(work) / "result"
        stage.mkdir()
        if neural:
            worker, network = stack.enter_context(training(cache.parent / "navsim-training", stage, frames,
                                                           groups, report["camera_channels"], environment))
        query = stack.enter_context(dynamics(cache))
        # Compile once outside all recorded intervals.
        query(states=[[0.] * 4] * len(policies), controls=[[0., 0.]] * len(policies), dt=.5)
        for index, fold in enumerate(report["folds"], 1):
            scene = fold["test_scene"]
            models, hashes[scene] = checkpoints(comparison, index, fold, groups)
            if neural:
                print(f"Training TransFuser block · held out {scene}", flush=True)
                result = worker.request(scene=scene, fold=index)
                metrics = result["metrics"]
                if (metrics["test_scene"] != scene or metrics["training_scenes"] != sorted(set(groups)-{scene})
                        or metrics["test_frames"] != len(groups[scene])
                        or set(result["predictions"]) != {row["frame"] for row in groups[scene]}):
                    raise ValueError("Invalid held-out neural predictions")
                models["neural"] = worker
                network["folds"].append(metrics)
                hashes[scene]["neural"] = metrics["sha256"]
            intervals = list(segments(groups[scene]))
            if not intervals:
                skipped.append(scene)
            for interval in intervals:
                number = len(episodes)
                print(f"{scene} · feedback segment {number+1}", flush=True)
                def save_view(step, policy, *view):
                    render(stage / f"{number}-{policy}-{step}.jpg", policies[policy], *view)
                episode = run_segment(interval, frames, models, report["camera_channels"], annotations or {},
                                      query, save_view)
                # The simulated state has not deviated at the segment start. Any
                # difference here indicates mismatched data, weights or preprocessing.
                for trace, model in zip(episode["traces"], ("motion_residual", "motion_fused_residual",
                                                            "motion_fused_residual", "low_speed_blend")):
                    if "plan" in trace[0] and not np.allclose(trace[0]["plan"], baselines[model][scene, episode["start"]],
                                                              atol=1.e-6, rtol=1.e-6):
                        raise ValueError(f"Initial {model} forecast differs from the original comparison in {scene}")
                if neural:
                    first = episode["traces"][-1][0]
                    if "plan" in first and not np.allclose(first["plan"], result["predictions"][episode["start"]],
                                                            atol=2e-5, rtol=1.e-5):
                        raise ValueError(f"Replayed sensor inputs differ from held-out prediction for {scene}")
                episodes.append(episode)
        if not episodes:
            raise ValueError("No continuous two-second sensor intervals in the selected drives")
        payload = dict(type="SensorFeedback", schema_version=1, dataset=report["sensor_dataset"],
                       waymax_revision=REVISION, policies=policies, segments=episodes, skipped_scenes=skipped,
                       comparison_sha256=digest(comparison / "comparison.json"), checkpoints=hashes,
                       annotated_boxes=annotations is not None, max_shift_m=MAX_SHIFT, max_yaw_deg=np.rad2deg(MAX_YAW),
                       minimum_support=MIN_SUPPORT, traffic="recorded")
        if neural:
            folds = network["folds"]
            network["frames"] = sum(f["test_frames"] for f in folds)
            for metric in ("ade_m", "fde_m"):
                network[metric] = sum(f[metric]*f["test_frames"] for f in folds)/network["frames"]
            network["ridge_ade_m"] = report["models"]["motion_fused_residual"]["ade_m"]
            network["ridge_fde_m"] = report["models"]["motion_fused_residual"]["fde_m"]
            payload.update(schema_version=2, network=network)
        write_json(stage / "report.json", payload, compact=True)
        stage.rename(output)
    return output / "report.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--waymax", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neural", action="store_true", help="Train a fifth planner using the NAVSIM TransFuser block")
    parser.add_argument("--cuda-environment", type=Path, help="Use an existing NAVSIM CUDA environment for training")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    try:
        print(evaluate(args.manifest, args.comparison, args.waymax, args.output, args.neural or args.cuda_environment is not None, args.cuda_environment))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as problem:
        parser.exit(1, f"Sensor feedback: {problem}\n")

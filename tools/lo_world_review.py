"""Run the original LO-World checkpoint on real nuScenes Mini recordings."""

import argparse
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import lo_world_runtime as runtime
    from .occupancy_forecast import FREE, UNKNOWN, MINI_VALIDATION, LabelSequence, grid_centers, grid_lookup, matrix, render, sample_lookup, statistics
    from .perception_data import rigid_transform
    from .processing_queue import digest, write_json
    from .research_results import records
else:
    import lo_world_runtime as runtime
    from occupancy_forecast import FREE, UNKNOWN, MINI_VALIDATION, LabelSequence, grid_centers, grid_lookup, matrix, render, sample_lookup, statistics
    from perception_data import rigid_transform
    from processing_queue import digest, write_json
    from research_results import records


MODES = ("persistence", "recorded_motion", "constant_velocity")


def lidar_inputs(frame):
    from projects.datasets.transforms.utils import pts2range_np
    from tools.precompute_nuscenes_lidar_range import DEFAULT_PC_RANGE, _filter_egocar_points

    extrinsic = np.linalg.solve(rigid_transform(frame["world_from_ego"]), rigid_transform(frame["world_from_lidar"]))
    path = Path(frame["lidar"])
    if frame["dataset"] != "nuscenes" or not path.name.endswith(".pcd.bin") or path.stat().st_size % 20:
        raise ValueError("Choose original nuScenes five-float LiDAR scans")
    points = _filter_egocar_points(np.fromfile(path, dtype="<f4").reshape(-1, 5), 1.85, 4.084)
    image = pts2range_np(points, lidar2ego=extrinsic.astype(np.float32), pc_range=DEFAULT_PC_RANGE)
    return image, extrinsic


def planned_poses(frames, index):
    current, earlier = frames[index], frames[index - 2]
    velocity = (current["pose"][:3, 3] - earlier["pose"][:3, 3]) / ((current["time_ns"] - earlier["time_ns"]) / 1e9)
    targets = frames[index+1:index+7]
    recorded = np.stack([frame["pose"] for frame in targets])
    extrapolated = np.repeat(current["pose"][None], len(targets), axis=0)
    # The model observes a constant-velocity plan on its nominal 2 Hz clock.
    extrapolated[:, :3, 3] += np.arange(1, 7)[:, None] * .5 * velocity
    return recorded, extrapolated


def prior_states(model, sequence, capture, scene, frames):
    import torch
    from mmdet3d.structures import Det3DDataSample

    latent, paths = [], []
    for frame in frames:
        row = capture[frame["sample"]]
        depths, extrinsic = lidar_inputs(row)
        path = sequence.original(f"gts/{scene}/{frame['sample']}/labels.npz")
        with np.load(path, allow_pickle=False) as source:
            semantics = source["semantics"]
        sample = Det3DDataSample(metainfo={"lidar2ego": extrinsic.astype(np.float32)})
        state, _, _ = model.vae.encode_fused({"range_imgs": torch.from_numpy(depths[None]),
            "voxel_semantics": torch.from_numpy(semantics[None])}, [sample])
        latent.append(state.sample().unsqueeze(1))
        paths.append({"sample": frame["sample"], "lidar_sha256": digest(Path(row["lidar"])), "label_sha256": digest(path)})
    return latent[-1], torch.cat(latent[:-1], dim=1), depths, extrinsic, semantics, paths


def points_in(points, pose):
    return (points[:, :3] @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def chamfer(points, reference):
    from scipy.spatial import cKDTree

    if points.size == 0 or reference.size == 0:
        return None
    first = cKDTree(reference).query(points, workers=2)[0]
    second = cKDTree(points).query(reference, workers=2)[0]
    return float(np.square(first).mean() + np.square(second).mean())


def analyze(model, sequence, captured, scene, frames, index, grid, trials, counts, stage, evidence):
    import torch
    from mmdet3d.structures import Det3DDataSample
    from tools.bevworld_generation.rollout import rollout

    anchor = frames[index]
    torch.manual_seed(42)
    current, history, depth, extrinsic, baseline, source = prior_states(model, sequence, captured, scene, frames[index-4:index+1])
    recorded_path, velocity_path = planned_poses(frames, index)
    forecasts, runtimes = {}, {}
    for mode, poses in (("recorded_motion", recorded_path), ("constant_velocity", velocity_path)):
        controls = np.stack([np.linalg.solve(pose, anchor["pose"]) for pose in poses])
        forecasts[mode], runtimes[mode], _ = rollout(model, current, history, torch.from_numpy(controls[None]).float(), None, 6, 42)

    camera = Det3DDataSample(metainfo={"lidar2ego": extrinsic.astype(np.float32)})
    current_points = model.vae._range_depth_to_points_lidar(torch.from_numpy(depth[..., 0])).numpy()
    for step, future in enumerate(frames[index+1:index+7]):
        future_depth, future_extrinsic = lidar_inputs(captured[future["sample"]])
        observed = model.vae._range_depth_to_points_lidar(torch.from_numpy(future_depth[..., 0])).numpy()[:, :3]
        reference = sequence.label(scene, future["sample"])
        base_lookup = grid_lookup(np.linalg.solve(anchor["pose"], future["pose"]), grid)
        velocity_lookup = grid_lookup(np.linalg.solve(velocity_path[step], future["pose"]), grid)
        shared = base_lookup[1] & velocity_lookup[1]
        real_lidar = future["pose"] @ future_extrinsic
        held = points_in(current_points, np.linalg.solve(real_lidar, anchor["pose"] @ extrinsic))
        candidates = {"persistence": (sample_lookup(baseline, base_lookup), held)}
        for mode, control in (("recorded_motion", recorded_path), ("constant_velocity", velocity_path)):
            occ, cloud = model._decode_latent_batch(forecasts[mode][:, step], [camera])
            predicted = occ[0].numpy().astype(np.uint8, copy=False)
            if mode == "constant_velocity":
                predicted = sample_lookup(predicted, velocity_lookup)
            cloud_in_reference = points_in(cloud[0].numpy(), np.linalg.solve(real_lidar, control[step] @ extrinsic))
            candidates[mode] = predicted, cloud_in_reference
        metrics = {}
        for mode, (occ, points) in candidates.items():
            hist = matrix(occ, reference, shared)
            counts[(mode, step)] += hist
            metrics[mode] = {**statistics(hist), "lidar_chamfer_m2": chamfer(points, observed), "lidar_points": len(points)}
        trial = {"scene": scene, "anchor": anchor["sample"], "target": future["sample"], "horizon_s": .5 * (step + 1),
                 "elapsed_seconds": (future["time_ns"] - anchor["time_ns"]) / 1e9, "metrics": metrics}
        trials.append(trial)
        if step == 5:
            choice = abs((metrics["recorded_motion"]["voxel_iou"] or 0.) - (metrics["constant_velocity"]["voxel_iou"] or 0.))
            if scene not in evidence or choice > evidence[scene][0]:
                evidence[scene] = choice, trial
                trial["preview"] = f"{scene}-3s.png"
                render(stage / trial["preview"], reference, [candidates[mode][0] for mode in MODES], shared)
                for mode, (_, points) in candidates.items():
                    write_cloud(stage / f"{scene}-{mode}.bin", points)
                write_cloud(stage / f"{scene}-recorded.bin", observed)
                trial["lidar_files"] = {mode: f"{scene}-{mode}.bin" for mode in (*MODES, "recorded")}
    return {"scene": scene, "anchor": anchor["sample"], "inputs": source, "forecast_seconds": runtimes,
            "recorded_ego_trajectory": recorded_path.tolist(), "constant_velocity_ego_trajectory": velocity_path.tolist()}


def write_cloud(path, points):
    raw = np.ones((len(points), 4), dtype="<f4")
    raw[:, :3] = points
    raw.tofile(path)


def review(args):
    import torch

    model, tensors = runtime.load_model(args.source, args.checkpoint, args.threads)
    sequence = LabelSequence(args.labels, args.recording, args.scene or MINI_VALIDATION)
    captured = {row["sample_token"]: row for row in records(args.recording) if row["scene"] in sequence.scenes}
    grid = grid_centers()
    counts = defaultdict(lambda: np.zeros((UNKNOWN + 1, UNKNOWN + 1), dtype=np.int64))
    trials, anchors, evidence = [], [], {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("Choose a new LO-World report directory")
    with TemporaryDirectory(prefix=".lo-world-", dir=args.output.parent) as temp, torch.inference_mode():
        stage = Path(temp) / "result"
        stage.mkdir()
        for scene, frames in sequence.scenes.items():
            choices = np.linspace(4, len(frames) - 7, args.anchors + 2, dtype=int)[1:-1]
            for index in np.unique(choices):
                anchors.append(analyze(model, sequence, captured, scene, frames, int(index), grid, trials, counts, stage, evidence))
                print(f"{scene} · {len(anchors)} recorded anchors forecast", flush=True)
        for trial in trials:
            if "preview" in trial and evidence[trial["scene"]][1] is not trial:
                del trial["preview"], trial["lidar_files"]
        summary = {}
        for mode in MODES:
            summary[mode] = []
            for step in range(6):
                horizon = .5 * (step + 1)
                distances = [row["metrics"][mode]["lidar_chamfer_m2"] for row in trials if row["horizon_s"] == horizon]
                valid = [value for value in distances if value is not None]
                summary[mode].append({"horizon_s": horizon, **statistics(counts[(mode, step)]),
                                      "lidar_chamfer_m2": float(np.mean(valid)) if valid else None, "lidar_scored": len(valid)})
        write_json(stage / "report.json", {"schema_version": 1, "type": "LoWorldMiniForecast",
            "checkpoint": {"revision": runtime.MODEL_REVISION, "sha256": runtime.CHECKPOINT_SHA, "state_tensors": tensors},
            "code_revision": runtime.REVISION, "runtime": {"device": "cpu", "torch": torch.__version__, "mmcv_lite": version("mmcv-lite")},
            "protocol": {"history_plus_current": 5, "target_visibility": "camera_mask_and_shared_grid_overlap",
                         "input_occupancy": "original_occ3d_semantics", "training_loss": "not_loaded_for_inference",
                         "lidar_metric": "sum_of_directional_mean_squared_nearest_distances_m2"},
            "recording_sha256": digest(args.recording), "labels_sha256": digest(args.labels / "provenance.json"),
            "anchors": anchors, "trials": trials, "summary": summary})
        stage.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--scene", action="append")
    parser.add_argument("--anchors", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=6)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--direct", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("source", "checkpoint", "recording", "labels", "output", "cache"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve())
    if args.scene and len(set(args.scene)) != len(args.scene):
        parser.error("Choose distinct nuScenes Mini scenes")
    args.source = runtime.original(args.cache / "original", args.source)
    args.checkpoint = runtime.checkpoint(args.cache, args.checkpoint)
    if args.direct:
        review(args)
    else:
        python = runtime.cpu_environment(args.cache)
        subprocess.run([python, "-u", __file__, *sys.argv[1:], "--direct", "--source", args.source,
                        "--checkpoint", args.checkpoint], check=True)

#!/usr/bin/env python3
"""Run the original LCF3D nuScenes Mini evaluator and save its LiDAR baseline."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile


REVISION = "a288fdf1d60366b5f4fe4a8d4e93fd1be48b6080"
REPOSITORY = "https://github.com/CarloSgaravatti/LCF3D"
VERSION = "v1.0-mini"
SPLIT = "mini_val"
CONFIG = "configs/example_cfg_nuscenes.json"
SWEEPS = 10
MODELS = {
    "detector2d": (
        "model_configs/nuscenes/faster_rcnn_nuimages_nuscenes.py",
        "https://drive.google.com/file/d/13gjpdClc7BblBwZwwxthr4Oqx5qxGh5X/view",
        "141fbe2888d5dc7019a427cdb6b413574a28b7dfac4199a5488e86fc022e4752",
    ),
    "detector3d": (
        "mmdetection3d/configs/pointpillars/pointpillars_hv_fpn_sbn-all_8xb4-2x_nus-3d.py",
        "https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/"
        "hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d/"
        "hv_pointpillars_fpn_sbn-all_4x8_2x_nus-3d_20210826_104936-fca299c1.pth",
        "fca299c162adb38c1094cb8cdd15315d53f3cd333646b7a8531e29d7ced97dbf",
    ),
    "frustum_detector": (
        "model_configs/nuscenes/frustum_pointnet_nuscenes.py",
        "https://drive.google.com/file/d/16gkDjgxqEXryFhWml5dPmcNvI2xWc-eS/view",
        "4e15610e6a1bee12bf11998f07df2544117e29a7cd865abbd9162d205527643f",
    ),
}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, document):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def portable_metrics(value):
    # The official devkit reports disabled error metrics (for example cone velocity) as NaN.
    if isinstance(value, dict):
        return {key: portable_metrics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_metrics(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_cuda(device):
    match = re.fullmatch(r"cuda:(0|[1-9]\d*)", device)
    if not match:
        raise ValueError("Use a CUDA device such as cuda:0 to run the original LCF3D models.")
    try:
        import torch
    except ImportError as problem:
        raise RuntimeError("Run with Python from the original LCF3D CUDA environment (PyTorch is missing).") from problem
    if not torch.cuda.is_available() or int(match[1]) >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {device} is unavailable. No LCF3D inference was run.")
    return {"device": device, "torch": torch.__version__, "cuda": torch.version.cuda}


def configure(upstream, checkpoints, directory):
    revision = subprocess.run(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                              check=True, text=True, capture_output=True).stdout.strip()
    if revision != REVISION:
        raise ValueError(f"LCF3D checkout must be at {REVISION}; found {revision}.")
    changes = subprocess.run(["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"],
                             check=True, text=True, capture_output=True).stdout.strip()
    if changes:
        raise ValueError("The LCF3D checkout has modified tracked files. Use a clean copy of the pinned revision.")

    source = upstream / "src"
    config = read_json(source / CONFIG)
    weights = {}
    for component, (config_path, official_weights, expected_hash) in MODELS.items():
        checkpoint = checkpoints[component]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{component} checkpoint is missing: {checkpoint}")
        checksum = sha256(checkpoint)
        if checksum != expected_hash:
            raise ValueError(f"{component} checkpoint does not match the pinned original download: {checkpoint.name}")
        model_config = source / config_path
        config[component]["cfg_path"] = str(model_config)
        config[component]["checkpoint_path"] = str(checkpoint)
        weights[component] = {
            "checkpoint_name": checkpoint.name,
            "sha256": checksum,
            "reference_checkpoint_url": official_weights,
            "config": config_path,
            "config_sha256": sha256(model_config),
        }
    config_path = directory / "lcf3d-config.json"
    write_json(config_path, config)
    provenance = {"upstream_repository": REPOSITORY, "upstream_revision": revision, "config": CONFIG,
                  "upstream_config_sha256": sha256(source / CONFIG),
                  "resolved_config_sha256": sha256(config_path), "checkpoints": weights}
    return source, config_path, provenance


def verify_scan_windows(nusc, sample_tokens, dataset_root):
    checked = set()
    references = 0
    for sample in sample_tokens:
        token = nusc.get("sample", sample)["data"]["LIDAR_TOP"]
        for _ in range(SWEEPS):
            record = nusc.get("sample_data", token)
            if token not in checked:
                scan = dataset_root / record["filename"]
                if not scan.is_file():
                    raise FileNotFoundError(f"Missing LiDAR sweep for sample {sample}: {scan}")
                size = scan.stat().st_size
                if not size or size % 20:
                    raise ValueError(f"Invalid nuScenes LiDAR sweep: {scan}")
                checked.add(token)
            references += 1
            token = record["prev"]
            if not token:
                break
    return {"sweeps_per_sample_max": SWEEPS, "sweep_references": references, "unique_scans": len(checked)}


def serialize_lidar(original, nusc, token, detection, class_names, detection_config):
    lidar = nusc.get("sample_data", nusc.get("sample", token)["data"]["LIDAR_TOP"])
    calibration = nusc.get("calibrated_sensor", lidar["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", lidar["ego_pose_token"])
    transforms = {
        "lidar_points": {"lidar2ego": original._to_4x4(calibration["rotation"], calibration["translation"])},
        "ego2global": original._to_4x4(pose["rotation"], pose["translation"]),
    }
    boxes, _ = original.output_to_nusc_box(detection)
    result = []
    for box in original.lidar_nusc_box_to_global(transforms, boxes, class_names, detection_config):
        center, size = box.center.tolist(), box.wlh.tolist()
        if any(not math.isfinite(v) for v in center + size) or any(v <= 0 for v in size):
            continue
        name, attribute = original._get_nuscenes_attr(box, class_names)
        result.append({
            "sample_token": token, "translation": center, "size": size,
            "rotation": box.orientation.elements.tolist(), "velocity": box.velocity[:2].tolist(),
            "detection_name": name, "detection_score": float(box.score), "attribute_name": attribute,
        })
    return result


def infer(source, config_path, dataset_root, device, directory):
    sys.path[:0] = [str(source), str(source / "mmdetection3d")]
    import eval_nuscenes as original
    import multi_view_inference

    nusc = original.NuScenes(version=VERSION, dataroot=str(dataset_root), verbose=False)
    scenes = original.create_splits_scenes()[SPLIT]
    sample_tokens = original._collect_sample_tokens(nusc, scenes)
    scans = verify_scan_windows(nusc, sample_tokens, dataset_root)
    class_names = read_json(config_path)["classes"]
    detection_config = original.config_factory("detection_cvpr_2019")
    captured = []
    inferencer = multi_view_inference.LateFusionMultiViewInferencer

    class RecordLidarBaseline(inferencer):
        def lidar_branch_inference(self, pc_file, points=None):
            result = super().lidar_branch_inference(pc_file, points=points)
            boxes, _, labels, scores, _, _ = result
            # Record the same filtered LiDAR pass before the original fusion changes its boxes and scores.
            captured.append((Path(pc_file).resolve(), {
                "bboxes_3d": self.box_type_3d(boxes.detach().cpu().clone(), box_dim=boxes.shape[-1]),
                "labels_3d": labels.detach().cpu().clone(),
                "scores_3d": scores.detach().cpu().clone(),
            }))
            return result

    evaluator = source / "eval_nuscenes.py"
    args = [str(evaluator), "-output_dir", str(directory), "-nuscenes_root_path", str(dataset_root),
            "-late_fusion_config", str(config_path), "-device", device, "--version", VERSION, "--eval_set", SPLIT,
            "--sweep_num", str(SWEEPS)]
    old_args = sys.argv
    multi_view_inference.LateFusionMultiViewInferencer = RecordLidarBaseline
    try:
        sys.argv = args
        # Keep the author's camera order, 10 sweeps and XYZ/time defaults. The recovery model adds its fifth feature.
        runpy.run_path(str(evaluator), run_name="__main__")
    finally:
        sys.argv = old_args
        multi_view_inference.LateFusionMultiViewInferencer = inferencer

    fusion_path = directory / "results_nusc.json"
    fusion = read_json(fusion_path)
    if len(captured) != len(sample_tokens) or set(fusion["results"]) != set(sample_tokens):
        raise RuntimeError("The original evaluator did not cover the complete nuScenes Mini validation split.")
    lidar = {"meta": {**fusion["meta"], "use_camera": False}, "results": {}}
    for token, (scan, prediction) in zip(sample_tokens, captured):
        lidar_sample = nusc.get("sample_data", nusc.get("sample", token)["data"]["LIDAR_TOP"])
        if scan != (dataset_root / lidar_sample["filename"]).resolve():
            raise RuntimeError(f"The recorded LiDAR pass does not match nuScenes sample {token}.")
        lidar["results"][token] = serialize_lidar(original, nusc, token, prediction, class_names, detection_config)

    lidar_path = directory / "lidar.json"
    write_json(lidar_path, lidar)
    fusion_path.rename(directory / "fusion.json")
    fusion_metrics = directory / "metrics.json"
    write_json(fusion_metrics, portable_metrics(read_json(fusion_metrics)))
    lidar_eval = original.NuScenesEval(nusc, config=detection_config, result_path=str(lidar_path),
                                       eval_set=SPLIT, output_dir=str(directory / "lidar-eval"), verbose=False)
    write_json(directory / "lidar_metrics.json", portable_metrics(lidar_eval.main(render_curves=False)))
    return {"version": VERSION, "split": SPLIT, "scenes": scenes, "samples": len(sample_tokens), **scans,
            "metrics": {"fusion": "metrics.json", "lidar": "lidar_metrics.json"}}


def run(args):
    output = args.output.absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new output directory: {output}")
    runtime = require_cuda(args.device)
    checkpoints = {"detector2d": args.camera_weights.resolve(), "detector3d": args.lidar_weights.resolve(),
                   "frustum_detector": args.frustum_weights.resolve()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".lcf3d-", dir=output.parent) as temporary:
        directory = Path(temporary) / "results"
        directory.mkdir()
        source, config_path, provenance = configure(args.upstream.resolve(), checkpoints, directory)
        dataset = infer(source, config_path, args.dataset_root.resolve(), args.device, directory)
        artifacts = {name: sha256(directory / name)
                     for name in ("lidar.json", "fusion.json", "metrics.json", "lidar_metrics.json")}
        provenance.update(runtime=runtime, dataset=dataset, artifacts=artifacts, schema_version=1)
        write_json(directory / "provenance.json", provenance)
        parent = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(parent, fcntl.LOCK_EX)
            if os.path.lexists(output):
                raise FileExistsError(f"Output already exists: {output}")
            directory.rename(output)
        finally:
            os.close(parent)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path, help="Pinned original LCF3D Git checkout")
    parser.add_argument("--dataset-root", required=True, type=Path, help="Official nuScenes Mini root")
    parser.add_argument("--camera-weights", required=True, type=Path, help="LCF3D's nuScenes Faster R-CNN weights")
    parser.add_argument("--lidar-weights", required=True, type=Path, help="NuScenes PointPillars FPN weights (fca299c1)")
    parser.add_argument("--frustum-weights", required=True, type=Path, help="LCF3D's nuScenes Frustum PointNet weights")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the two results and provenance")
    parser.add_argument("--device", default="cuda:0")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as problem:
        parser.exit(1, f"LCF3D: {problem}\n")


if __name__ == "__main__":
    main()

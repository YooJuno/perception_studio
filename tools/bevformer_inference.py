"""Prepare the author's BEVFormer-Tiny inputs and run its nuScenes Mini evaluation."""

import argparse
import hashlib
from importlib.metadata import version
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np


REPOSITORY = "https://github.com/fundamentalvision/BEVFormer"
REVISION = "846fb5bcf0ff746f4f50dfa436c7ccbf7e3122bd"
CONFIG = "projects/configs/bevformer/bevformer_tiny.py"
CHECKPOINT_URL = "https://github.com/zhiqi-li/storage/releases/download/v1.0/bevformer_tiny_epoch_24.pth"
CHECKPOINT_SHA256 = "7305046dbaa4fe8b1fa6d6acb9e0e3d605a70a3c473f763e936103428d2b2f12"
VERSION = "v1.0-mini"
SPLIT = "mini_val"
CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")


# The author's Python 3.8 environment stays independent of Studio's Python 3.10+ tools.
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_samples(dataset):
    from nuscenes.utils.splits import create_splits_scenes

    names = set(create_splits_scenes()[SPLIT])
    scenes = {scene["token"]: scene for scene in dataset.scene if scene["name"] in names}
    tokens = {sample["token"] for sample in dataset.sample if sample["scene_token"] in scenes}
    if len(scenes) != len(names) or len(tokens) != sum(scene["nbr_samples"] for scene in scenes.values()):
        raise ValueError("The original dataset is missing validation scenes or samples")
    return tokens


def verify_source(upstream, checkpoint):
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Use BEVFormer revision {REVISION}. Found {revision}")
    changes = subprocess.check_output(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    if changes:
        raise ValueError("Use an unmodified checkout of the pinned BEVFormer revision")
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("The checkpoint differs from the author's BEVFormer-Tiny epoch 24 download")
    return {"repository": REPOSITORY, "revision": revision, "config": CONFIG,
            "config_sha256": sha256(upstream / CONFIG),
            "checkpoint": {"url": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256}}


def audit_infos(infos, expected):
    tokens = [info["token"] for info in infos]
    if len(tokens) != len(set(tokens)):
        raise ValueError("The temporal annotations contain repeated samples")
    if not expected or set(tokens) != expected:
        raise ValueError(f"Use the complete {SPLIT} split ({len(expected - set(tokens))} missing, "
                         f"{len(set(tokens) - expected)} outside the split)")
    scenes = {}
    for info in sorted(infos, key=lambda row: row["timestamp"]):
        previous = scenes.get(info["scene_token"])
        if info["frame_idx"] != (previous["frame_idx"] + 1 if previous else 0):
            raise ValueError("Temporal frame indices must restart at each scene and advance in order")
        if info["prev"] != (previous["token"] if previous else ""):
            raise ValueError("The temporal annotations omit a scene's preceding frame")
        if previous and previous["next"] != info["token"]:
            raise ValueError("Temporal next/previous links disagree")
        if previous and info["timestamp"] <= previous["timestamp"]:
            raise ValueError("Evaluation timestamps must advance within each scene")
        if set(info["cams"]) != set(CAMERAS):
            raise ValueError("Every evaluation frame needs all six nuScenes cameras")
        for camera in info["cams"].values():
            if not Path(camera["data_path"]).is_file():
                raise FileNotFoundError(f"Missing evaluation camera image: {camera['data_path']}")
        motion = np.asarray(info["can_bus"], dtype=float)
        if motion.shape != (18,) or not np.isfinite(motion).all() or not motion[:16].any():
            raise ValueError("The original CAN bus pose is missing or invalid for an evaluation frame")
        scenes[info["scene_token"]] = info
    if any(info["next"] for info in scenes.values()):
        raise ValueError("The temporal annotations omit a scene's final frame")
    return {"version": VERSION, "split": SPLIT, "samples": len(tokens), "scenes": len(scenes),
            "camera_images": len(tokens) * len(CAMERAS), "can_bus_frames": len(tokens)}


def prepare(args, directory):
    import mmcv
    from nuscenes import NuScenes
    from nuscenes.can_bus.can_bus_api import NuScenesCanBus
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version=VERSION, dataroot=str(args.dataset_root), verbose=False)
    expected = expected_samples(nusc)
    can_bus = NuScenesCanBus(dataroot=str(args.canbus_root))
    can_files = {}
    for scene in nusc.scene:
        if scene["name"] in create_splits_scenes()[SPLIT]:
            can_bus.get_messages(scene["name"], "pose")
            pose_file = args.canbus_root / "can_bus" / (scene["name"] + "_pose.json")
            can_files[pose_file.name] = sha256(pose_file)
    path = args.upstream / "tools/data_converter/nuscenes_converter.py"
    spec = importlib.util.spec_from_file_location("bevformer_nuscenes_converter", path)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    converter.create_nuscenes_infos(str(args.dataset_root), str(directory), str(args.canbus_root),
                                    "nuscenes", version=VERSION)
    annotation = directory / "nuscenes_infos_temporal_val.pkl"
    info = mmcv.load(str(annotation))
    dataset = audit_infos(info["infos"], expected)
    dataset.update(root=str(args.dataset_root), canbus_root=str(args.canbus_root),
                   can_bus_pose_sha256=can_files)
    images = {Path(camera["data_path"]) for frame in info["infos"] for camera in frame["cams"].values()}
    dataset["camera_sha256"] = {str(path.relative_to(args.dataset_root)): sha256(path) for path in sorted(images)}
    tables = args.dataset_root / VERSION
    dataset["table_sha256"] = {path.name: sha256(path) for path in sorted(tables.glob("*.json"))}
    return dataset


def infer(args, directory):
    import importlib
    import torch
    import torch.distributed as distributed
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.apis import set_random_seed
    from mmdet3d.models import build_model
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataset
    from nuscenes import NuScenes

    class CpuDataParallel(MMDataParallel):
        def scatter(self, inputs, kwargs, device_ids):
            inputs, batches = super().scatter(inputs, kwargs, device_ids)
            # MMCV 1.4 CPU scatter adds a leading singleton to the collated image batch.
            # Restore the author's [batch, camera, channel, height, width] input.
            for batch in batches:
                batch["img"] = [image.squeeze(0) for image in batch["img"]]
            return inputs, batches

    use_cuda = args.device == "cuda:0"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. BEVFormer inference has not run")
    evaluator = Path(__file__).resolve().with_name("nuscenes_official_metrics.py")
    probe = ("import sys\nimport runpy\nimport ijson\n"
             "from nuscenes.eval.detection.evaluate import NuScenesEval\n"
             "sys.path.insert(0, sys.argv[1])\n"
             "runpy.run_path(sys.argv[2], run_name='evaluator_preflight')\n")
    subprocess.run([str(args.evaluation_python), "-c", probe, str(evaluator.parent), str(evaluator)], check=True)
    prepared = read_json(args.prepared / "provenance.json")
    if prepared["type"] != "BEVFormerPreparedInputs" or prepared["source"] != args.source:
        raise ValueError("The prepared inputs use a different BEVFormer source or checkpoint")
    annotation = args.prepared / "nuscenes_infos_temporal_val.pkl"
    if sha256(annotation) != prepared["annotation_sha256"]:
        raise ValueError("The prepared temporal annotations have changed")
    dataset_root = Path(prepared["dataset"]["root"])
    for name, checksum in prepared["dataset"]["table_sha256"].items():
        if sha256(dataset_root / VERSION / name) != checksum:
            raise ValueError(f"The nuScenes source table changed: {name}")
    for name, checksum in prepared["dataset"]["camera_sha256"].items():
        if sha256(dataset_root / name) != checksum:
            raise ValueError(f"The evaluation image changed: {name}")
    importlib.import_module("projects.mmdet3d_plugin")
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    from projects.mmdet3d_plugin.bevformer.apis.test import custom_multi_gpu_test

    cfg = Config.fromfile(str(args.upstream / CONFIG))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.update(data_root=str(dataset_root), ann_file=str(annotation), test_mode=True)
    dataset = build_dataset(cfg.data.test)
    nusc = NuScenes(version=VERSION, dataroot=str(dataset_root), verbose=False)
    expected = expected_samples(nusc)
    audit_infos(dataset.data_infos, expected)
    set_random_seed(0)
    if use_cuda:
        torch.cuda.set_device(0)
        distributed.init_process_group("nccl", init_method=(directory / "distributed-init").as_uri(), rank=0, world_size=1)
    timings = []
    try:
        loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2, dist=use_cuda, shuffle=False,
                                  nonshuffler_sampler=cfg.data.nonshuffler_sampler)
        model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
        checkpoint = load_checkpoint(model, str(args.checkpoint), map_location="cpu", strict=True)
        model.CLASSES = checkpoint.get("meta", {}).get("CLASSES", dataset.CLASSES)
        model = (MMDistributedDataParallel(model.cuda(), device_ids=[0], broadcast_buffers=False) if use_cuda
                 else CpuDataParallel(model, device_ids=[]))

        def begin_forward(module, inputs):
            if use_cuda:
                torch.cuda.synchronize()
            timings.append(time.perf_counter())

        def end_forward(module, inputs, output):
            if use_cuda:
                torch.cuda.synchronize()
            timings[-1] = (time.perf_counter() - timings[-1]) * 1000

        before = model.register_forward_pre_hook(begin_forward)
        after = model.register_forward_hook(end_forward)
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            if use_cuda:
                predictions = custom_multi_gpu_test(model, loader, tmpdir=str(directory / "collect"))
            else:
                predictions = single_gpu_test(model, loader)
        finally:
            before.remove()
            after.remove()
        peak_bytes = torch.cuda.max_memory_allocated() if use_cuda else None
        paths, temporary = dataset.format_results(predictions, jsonfile_prefix=str(directory / "predictions"))
        try:
            source = paths["pts_bbox"] if isinstance(paths, dict) else paths
            shutil.copyfile(source, directory / "results_nusc.json")
        finally:
            if temporary is not None:
                temporary.cleanup()
    finally:
        if use_cuda:
            distributed.destroy_process_group()
    if len(timings) != len(dataset):
        raise RuntimeError("BEVFormer did not produce one forward timing per evaluation frame")
    excluded = min(5, len(timings) - 1)
    measured = np.asarray(timings[excluded:])
    timing = {"scope": "model forward with device synchronization for CUDA (image loading and evaluation excluded)",
              "per_frame_ms": timings, "initial_frames_excluded_from_summary": excluded,
              "mean_ms": float(measured.mean()), "p95_ms": float(np.percentile(measured, 95)),
              "peak_allocated_bytes": peak_bytes}
    write_json(directory / "timings.json", timing)
    evaluation = subprocess.run([str(args.evaluation_python), str(evaluator), str(args.recording),
                                 "--submission", str(directory / "results_nusc.json"),
                                 "--output", str(directory / "evaluation"),
                                 "--dataset-root", str(dataset_root), "--split", SPLIT],
                                check=True, text=True, stdout=subprocess.PIPE)
    metrics = json.loads(evaluation.stdout)
    metrics["output"] = "evaluation"
    return {"dataset": prepared["dataset"], "metrics": metrics,
            "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda, "device": args.device,
                        "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
                        "packages": {name: version(name) for name in
                                     ("torchvision", "mmcv-full", "mmdet", "mmdet3d", "mmsegmentation", "numpy")}},
            "prepared_provenance_sha256": sha256(args.prepared / "provenance.json"),
            "artifacts": {name: sha256(directory / name) for name in ("results_nusc.json", "timings.json")}}


def run(args):
    args.upstream = args.upstream.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.source = verify_source(args.upstream, args.checkpoint)
    sys.path.insert(0, str(args.upstream))
    output = args.output.absolute()
    if os.path.lexists(output):
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bevformer-", dir=output.parent) as temporary:
        directory = Path(temporary) / "result"
        directory.mkdir()
        if args.action == "prepare":
            args.dataset_root = args.dataset_root.resolve(strict=True)
            args.canbus_root = args.canbus_root.resolve(strict=True)
            dataset = prepare(args, directory)
            provenance = {"type": "BEVFormerPreparedInputs", "dataset": dataset,
                          "annotation_sha256": sha256(directory / "nuscenes_infos_temporal_val.pkl")}
        else:
            provenance = {"type": "BEVFormerInference", **infer(args, directory)}
        provenance.update(schema_version=1, source=args.source)
        write_json(directory / "provenance.json", provenance)
        if os.path.lexists(output):
            raise FileExistsError(f"Output already exists: {output}")
        directory.rename(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "run"):
        command = commands.add_parser(name)
        command.add_argument("--upstream", required=True, type=Path)
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name == "prepare":
            command.add_argument("--dataset-root", required=True, type=Path)
            command.add_argument("--canbus-root", required=True, type=Path, help="Directory containing can_bus/")
        else:
            command.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
            command.add_argument("--evaluation-python", required=True, type=Path,
                                 help="Studio Python with nuscenes-devkit for official evaluation")
            command.add_argument("--prepared", required=True, type=Path)
            command.add_argument("--recording", required=True, type=Path, help="Complete prepared Mini validation recording")
    try:
        run(parser.parse_args())
    except (AssertionError, ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"BEVFormer: {error}\n")


if __name__ == "__main__":
    main()

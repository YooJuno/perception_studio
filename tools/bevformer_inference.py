"""Prepare the author's BEVFormer-Tiny inputs and run its nuScenes Mini evaluation."""

import argparse
import hashlib
from importlib.metadata import version
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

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


def expected_samples(dataset, split=SPLIT):
    from nuscenes.utils.splits import create_splits_scenes

    names = set(create_splits_scenes()[split])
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


def audit_infos(infos, expected, split=SPLIT):
    tokens = [info["token"] for info in infos]
    if len(tokens) != len(set(tokens)):
        raise ValueError("The temporal annotations contain repeated samples")
    if not expected or set(tokens) != expected:
        raise ValueError(f"Use the complete {split} split ({len(expected - set(tokens))} missing, "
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
    return {"version": VERSION, "split": split, "samples": len(tokens), "scenes": len(scenes),
            "camera_images": len(tokens) * len(CAMERAS), "can_bus_frames": len(tokens)}


def prepare(args, directory):
    import mmcv
    from nuscenes import NuScenes
    from nuscenes.can_bus.can_bus_api import NuScenesCanBus
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version=VERSION, dataroot=str(args.dataset_root), verbose=False)
    expected = expected_samples(nusc)
    train_tokens = expected_samples(nusc, "mini_train") if args.include_training else set()
    if train_tokens & expected:
        raise ValueError("Training and evaluation must use different nuScenes scenes")
    can_bus = NuScenesCanBus(dataroot=str(args.canbus_root))
    can_files = {}
    for scene in nusc.scene:
        if scene["name"] in create_splits_scenes()[SPLIT] + (create_splits_scenes()["mini_train"] if train_tokens else []):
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
    training = mmcv.load(str(directory / "nuscenes_infos_temporal_train.pkl"))["infos"] if train_tokens else []
    if training:
        dataset["training"] = audit_infos(training, train_tokens, "mini_train")
    dataset.update(root=str(args.dataset_root), canbus_root=str(args.canbus_root),
                   can_bus_pose_sha256=can_files)
    images = {Path(camera["data_path"]) for frame in info["infos"] + training for camera in frame["cams"].values()}
    dataset["camera_sha256"] = {str(path.relative_to(args.dataset_root)): sha256(path) for path in sorted(images)}
    tables = args.dataset_root / VERSION
    dataset["table_sha256"] = {path.name: sha256(path) for path in sorted(tables.glob("*.json"))}
    return dataset


def checked_prepared(args):
    prepared = read_json(args.prepared / "provenance.json")
    if prepared["type"] != "BEVFormerPreparedInputs" or prepared["source"] != args.source:
        raise ValueError("The prepared inputs use a different BEVFormer source or checkpoint")
    if sha256(args.prepared / "nuscenes_infos_temporal_val.pkl") != prepared["annotation_sha256"]:
        raise ValueError("The prepared temporal annotations have changed")
    root = Path(prepared["dataset"]["root"])
    for name, checksum in prepared["dataset"]["table_sha256"].items():
        if sha256(root / VERSION / name) != checksum:
            raise ValueError(f"The nuScenes source table changed: {name}")
    for name, checksum in prepared["dataset"]["camera_sha256"].items():
        if sha256(root / name) != checksum:
            raise ValueError(f"A prepared camera image changed: {name}")
    return prepared, root


def audit_training_split(train, validation, train_tokens, validation_tokens):
    training = audit_infos(train, train_tokens, "mini_train")
    evaluation = audit_infos(validation, validation_tokens)
    if train_tokens & validation_tokens or {row["scene_token"] for row in train} & {row["scene_token"] for row in validation}:
        raise ValueError("Training and evaluation must use different nuScenes scenes")
    return {"training": training, "evaluation": evaluation}


def train(args, directory):
    import importlib
    import torch
    import mmcv
    from mmcv.parallel import MMDataParallel, scatter
    from mmcv.runner import Hook, build_optimizer, build_runner, load_checkpoint, save_checkpoint
    from mmdet.apis import set_random_seed
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset
    from nuscenes import NuScenes

    use_cuda = args.device == "cuda:0"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. BEVFormer training has not run")
    prepared, root = checked_prepared(args)
    annotation = args.prepared / "nuscenes_infos_temporal_train.pkl"
    if "training" not in prepared["dataset"] or sha256(annotation) != prepared.get("train_annotation_sha256"):
        raise ValueError("Prepare training inputs with --include-training before starting training")
    nusc = NuScenes(version=VERSION, dataroot=str(root), verbose=False)
    split = audit_training_split(mmcv.load(str(annotation))["infos"],
                                 mmcv.load(str(args.prepared / "nuscenes_infos_temporal_val.pkl"))["infos"],
                                 expected_samples(nusc, "mini_train"), expected_samples(nusc))
    importlib.import_module("projects.mmdet3d_plugin")
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader

    class CpuTrainParallel(MMDataParallel):
        def train_step(self, data, optimizer):
            batch = scatter(data, [-1])[0]
            batch["img"] = batch["img"].squeeze(0)
            batch["gt_labels_3d"] = [labels.squeeze(0) for labels in batch["gt_labels_3d"]]
            return self.module.train_step(batch, optimizer)

    class IterationBudgetReached(Exception):
        pass

    history = []

    class RecordTraining(Hook):
        def after_train_iter(self, runner):
            losses = {name: float(value) for name, value in runner.outputs["log_vars"].items()}
            if any(not math.isfinite(value) for value in losses.values()):
                raise RuntimeError("Training produced a non-finite loss; no checkpoint was published")
            history.append({"iteration": runner.iter + 1, "epoch": runner.epoch + 1, "losses": losses,
                            "learning_rates": runner.current_lr()})
            if args.iterations is not None and len(history) >= args.iterations:
                raise IterationBudgetReached()

    set_random_seed(args.seed)
    cfg = mmcv.Config.fromfile(str(args.upstream / CONFIG))
    cfg.model.pretrained = None
    cfg.data.train.update(data_root=str(root), ann_file=str(annotation))
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(dataset, samples_per_gpu=cfg.data.samples_per_gpu, workers_per_gpu=0,
                              dist=False, shuffle=True, seed=args.seed,
                              shuffler_sampler=cfg.data.shuffler_sampler,
                              nonshuffler_sampler=cfg.data.nonshuffler_sampler)
    module = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    load_checkpoint(module, str(args.checkpoint), map_location="cpu", strict=True)
    module.CLASSES = dataset.CLASSES
    if not use_cuda:
        grid_mask_forward = module.grid_mask.forward

        def cpu_grid_mask(images):
            # The original augmentation hard-codes mask.cuda(); only redirect that device transfer.
            with patch.object(torch.Tensor, "cuda", lambda tensor, *unused, **options: tensor.to(images.device)):
                return grid_mask_forward(images)

        module.grid_mask.forward = cpu_grid_mask
    model = MMDataParallel(module.cuda(), device_ids=[0]) if use_cuda else CpuTrainParallel(module, device_ids=[])
    optimizer = build_optimizer(model, cfg.optimizer)
    logger = logging.getLogger("perception.bevformer.train")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())
    runner = build_runner(cfg.runner, default_args={"model": model, "optimizer": optimizer,
                          "work_dir": str(directory), "logger": logger, "meta": {"seed": args.seed}})
    runner.register_training_hooks(cfg.lr_config, cfg.optimizer_config, cfg.checkpoint_config,
                                   {"interval": 1, "hooks": [{"type": "TextLoggerHook"}]})
    runner.register_hook(RecordTraining(), priority="LOWEST")

    def parameter_digest():
        digest = hashlib.sha256()
        for name, parameter in module.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    before = parameter_digest()
    started = time.perf_counter()
    try:
        runner.run([loader], [("train", 1)])
    except IterationBudgetReached:
        runner.call_hook("after_run")
    after = parameter_digest()
    if not history or before == after:
        raise RuntimeError("Training did not update model parameters; no checkpoint was published")
    checkpoint = directory / "trained.pth"
    save_checkpoint(model, str(checkpoint), optimizer=optimizer,
                    meta={"CLASSES": dataset.CLASSES, "iterations": len(history), "split": "mini_train",
                          "upstream_revision": REVISION, "seed": args.seed})
    write_json(directory / "training.json", {"history": history, "parameter_sha256_before": before,
               "parameter_sha256_after": after, "wall_seconds": time.perf_counter() - started,
               "configured_epochs": cfg.runner.max_epochs, "optimizer": dict(cfg.optimizer),
               "lr_config": dict(cfg.lr_config), "iterations_requested": args.iterations})
    return {"dataset": prepared["dataset"], "splits": split, "iterations": len(history),
            "initialization": "official pretrained checkpoint", "scope": "bounded fine-tuning" if args.iterations else "configured training",
            "prepared_provenance_sha256": sha256(args.prepared / "provenance.json"),
            "runtime": {"torch": torch.__version__, "device": args.device, "cuda": torch.version.cuda,
                        "cpu_adapters": ["Remove MMCV CPU scatter singleton dimensions", "GridMask mask transfer to input device"] if not use_cuda else []},
            "artifacts": {name: sha256(directory / name) for name in ("trained.pth", "training.json")}}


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
    prepared, dataset_root = checked_prepared(args)
    annotation = args.prepared / "nuscenes_infos_temporal_val.pkl"
    if sha256(annotation) != prepared["annotation_sha256"]:
        raise ValueError("The prepared temporal annotations have changed")
    checkpoint_path = args.checkpoint
    trained = None
    if args.trained_run:
        trained = read_json(args.trained_run / "provenance.json")
        checkpoint_path = args.trained_run / "trained.pth"
        if (trained["type"] != "BEVFormerTraining" or trained["source"] != args.source
                or trained["prepared_provenance_sha256"] != sha256(args.prepared / "provenance.json")
                or trained["artifacts"]["trained.pth"] != sha256(checkpoint_path)):
            raise ValueError("The trained checkpoint does not match this source, prepared data and training record")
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
        checkpoint = load_checkpoint(model, str(checkpoint_path), map_location="cpu", strict=True)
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
            "training": {"provenance_sha256": sha256(args.trained_run / "provenance.json"),
                         "checkpoint_sha256": sha256(checkpoint_path), "iterations": trained["iterations"]} if trained else None,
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
            if args.include_training:
                provenance["train_annotation_sha256"] = sha256(directory / "nuscenes_infos_temporal_train.pkl")
        elif args.action == "train":
            provenance = {"type": "BEVFormerTraining", **train(args, directory)}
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
    for name in ("prepare", "train", "run"):
        command = commands.add_parser(name)
        command.add_argument("--upstream", required=True, type=Path)
        command.add_argument("--checkpoint", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name == "prepare":
            command.add_argument("--dataset-root", required=True, type=Path)
            command.add_argument("--canbus-root", required=True, type=Path, help="Directory containing can_bus/")
            command.add_argument("--include-training", action="store_true", help="Audit and hash the disjoint Mini training split too")
        else:
            command.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
            command.add_argument("--prepared", required=True, type=Path)
            if name == "train":
                command.add_argument("--iterations", type=int, help="Stop after this many optimizer steps; otherwise use all configured epochs")
                command.add_argument("--seed", type=int, default=0)
            else:
                command.add_argument("--evaluation-python", required=True, type=Path,
                                     help="Studio Python with nuscenes-devkit for official evaluation")
                command.add_argument("--recording", required=True, type=Path, help="Complete prepared Mini validation recording")
                command.add_argument("--trained-run", type=Path, help="Use a verified trained.pth from a recorded Studio training run")
    try:
        args = parser.parse_args()
        if args.action == "train" and args.iterations is not None and args.iterations < 1:
            raise ValueError("Choose a positive training iteration budget")
        run(args)
    except (AssertionError, ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"BEVFormer: {error}\n")


if __name__ == "__main__":
    main()

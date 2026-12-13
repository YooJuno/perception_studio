"""Run CVT-Occ's original BEVFormer occupancy baseline on complete nuScenes Mini scenes."""

import argparse
import hashlib
import importlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import types
from unittest.mock import patch

import numpy as np

if __package__:
    from .bevformer_inference import audit_infos, audit_training_split, expected_samples, sha256, write_json
    from .spatial_retrieval_inputs import original_checkout, tables
else:
    from bevformer_inference import audit_infos, audit_training_split, expected_samples, sha256, write_json
    from spatial_retrieval_inputs import original_checkout, tables


REPOSITORY = "https://github.com/Tsinghua-MARS-Lab/CVT-Occ"
REVISION = "42c1d4e49d5f170840e991db1c3d73f56791d53f"
CONFIG = "projects/configs/cvtocc/bevformer_nuscenes.py"
CHECKPOINT_URL = "https://drive.google.com/uc?id=1x81JjFIALkVq_U6ZVUaTkVedyH5rTrjQ"
CHECKPOINT_SHA256 = "ee78c17c93c90e662109c002fdb145206008c482a9432cc0bf78692f9cd600ed"


def read_json(path):
    return json.loads(path.read_text())


def replace_json(path, document):
    with TemporaryDirectory(prefix=".occ-json-", dir=path.parent) as temporary:
        staged = Path(temporary) / "value.json"
        write_json(staged, document)
        staged.replace(path)


def check_labels(root, dataset):
    record = read_json(root / "provenance.json")
    if (record.get("type") != "Occ3DMiniInputs" or record.get("schema_version") != 1
            or record["dataset"]["version"] != "v1.0-mini" or record["dataset"]["tables_sha256"] != tables(dataset)):
        raise ValueError("Use audited Occ3D Mini labels for the same original nuScenes tables")
    for name, checksum in record["artifacts"].items():
        path = (root / name).resolve()
        path.relative_to(root.resolve())
        if sha256(path) != checksum:
            raise ValueError(f"An audited occupancy input changed: {name}")
    return record


def source_identity(args):
    original_checkout(args.upstream, REVISION)
    if sha256(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Use the author's original BEVFormer occupancy 24 epoch checkpoint")
    return {"repository": REPOSITORY, "revision": REVISION, "config": CONFIG,
            "config_sha256": sha256(args.upstream / CONFIG),
            "checkpoint": {"url": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256}}


def prepare(args):
    import mmcv
    from nuscenes import NuScenes

    identity = source_identity(args)
    check_labels(args.labels, args.dataset_root)
    if os.path.lexists(args.output):
        raise FileExistsError("Choose a new original occupancy input directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cvt-occ-inputs-", dir=args.output.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        # The author's converter reads this exact filename; contents retain the audited original fields.
        (stage / "annotations.json").write_bytes((args.labels / "annotations-mini.json").read_bytes())
        path = args.upstream / "tools/data_converter/nuscenes_occ_converter_own.py"
        spec = importlib.util.spec_from_file_location("studio_cvt_original_converter", path)
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)
        converter.create_nuscenes_occ_infos(str(args.dataset_root), str(stage), str(stage), str(args.canbus_root),
                                           "occ", version="v1.0-mini", max_sweeps=10)
        train_path, val_path = (stage / f"occ_infos_temporal_{split}.pkl" for split in ("train", "val"))
        train, val = (mmcv.load(str(path))["infos"] for path in (train_path, val_path))
        nusc = NuScenes(version="v1.0-mini", dataroot=str(args.dataset_root), verbose=False)
        split = audit_training_split(train, val, expected_samples(nusc, "mini_train"), expected_samples(nusc))
        images = {camera["data_path"]: sha256(Path(camera["data_path"])) for info in train + val for camera in info["cams"].values()}
        record = {"type": "CVTOccOriginalInputs", "schema_version": 1, "source": identity,
                  "dataset": {"root": str(args.dataset_root), "tables_sha256": tables(args.dataset_root), "splits": split,
                              "camera_sha256": images}, "labels_provenance_sha256": sha256(args.labels / "provenance.json"),
                  "artifacts": {name: sha256(stage / name) for name in
                                ("annotations.json", train_path.name, val_path.name)}}
        write_json(stage / "provenance.json", record)
        if os.path.lexists(args.output):
            raise FileExistsError("Another process created the prepared input directory")
        stage.rename(args.output)
    print(args.output)


def register_original(upstream):
    # Namespace packages skip unrelated SOLOFusion imports, as recommended by the author's installation guide.
    packages = ("", "core", "core.bbox", "core.bbox.assigners", "core.bbox.coders", "core.bbox.match_costs",
                "models", "models.utils", "bevformer", "bevformer.modules", "bevformer.detectors",
                "bevformer.dense_heads", "datasets")
    for name in ["projects"] + ["projects.mmdet3d_plugin" + ("." + suffix if suffix else "") for suffix in packages]:
        module = types.ModuleType(name)
        module.__path__ = [str(upstream.joinpath(*name.split(".")))]
        sys.modules[name] = module
    modules = ("core.bbox.assigners.hungarian_assigner_3d", "core.bbox.coders.nms_free_coder", "core.bbox.match_costs.match_cost",
               "bevformer.modules.encoder", "bevformer.modules.occ_transformer", "bevformer.dense_heads.occformer_head",
               "bevformer.detectors.occformer", "datasets.pipelines", "datasets.nuscenes_occ")
    for name in modules:
        importlib.import_module("projects.mmdet3d_plugin." + name)


def check_cursor(rows, tokens, output):
    if [row["sample_token"] for row in rows] != tokens[:len(rows)]:
        raise ValueError("Resume history does not follow the same original complete scenes")
    for row in rows:
        path = output / "predictions" / (row["sample_token"] + ".npy")
        path.resolve().relative_to(output.resolve())
        if sha256(path) != row["prediction_sha256"]:
            raise ValueError("An already completed occupancy prediction changed")


def move_history(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: move_history(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_history(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_history(item, device) for item in value)
    return value


def run(args):
    import torch
    import mmcv
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from nuscenes import NuScenes

    identity = source_identity(args)
    prepared = read_json(args.prepared / "provenance.json")
    if prepared.get("type") != "CVTOccOriginalInputs" or prepared.get("source") != identity:
        raise ValueError("Prepare inputs with this same original source and checkpoint")
    root = Path(prepared["dataset"]["root"])
    check_labels(args.labels, root)
    if (prepared["dataset"]["tables_sha256"] != tables(root)
            or prepared["labels_provenance_sha256"] != sha256(args.labels / "provenance.json")):
        raise ValueError("The prepared occupancy metadata or labels changed")
    for name, checksum in prepared["artifacts"].items():
        if sha256(args.prepared / name) != checksum:
            raise ValueError("The original converted occupancy inputs changed")
    for name, checksum in prepared["dataset"]["camera_sha256"].items():
        if sha256(Path(name)) != checksum:
            raise ValueError("An original camera image changed after input preparation")
    if (platform.python_version_tuple()[:2] != ("3", "8") or torch.__version__.split("+")[0] != "1.10.0"
            or mmcv.__version__ != "1.4.0" or version("mmdet") != "2.22.0" or version("mmdet3d") != "0.17.1"):
        raise ValueError("Use the original CVT-Occ Python 3.8 / Torch 1.10 / MMCV 1.4 / MMDet 2.22 / MMDet3D 0.17.1 runtime")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; choose the original CPU reference path")
    torch.set_num_threads(args.threads)
    register_original(args.upstream)
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    from projects.mmdet3d_plugin.datasets.occ_metrics import Metric_mIoU

    class CpuParallel(MMDataParallel):
        def scatter(self, inputs, kwargs, devices):
            inputs, batches = super().scatter(inputs, kwargs, devices)
            for batch in batches:
                batch["img"] = [image.squeeze(0) for image in batch["img"]]
            return inputs, batches

    cfg = mmcv.Config.fromfile(str(args.upstream / CONFIG))
    cfg.model.pretrained, cfg.model.train_cfg, cfg.model.save_results = None, None, True
    cfg.data.test.update(data_root=str(root), ann_file=str(args.prepared / "occ_infos_temporal_val.pkl"), test_mode=True)
    for transform in cfg.data.test.pipeline:
        if transform["type"] == "LoadOccGTFromFileNuScenes":
            transform["data_root"] = str(args.labels)
    dataset = build_dataset(cfg.data.test)
    nusc = NuScenes(version="v1.0-mini", dataroot=str(root), verbose=False)
    scope = audit_infos(dataset.data_infos, expected_samples(nusc))
    tokens = [info["token"] for info in dataset.data_infos]
    runtime = {"python": platform.python_version(), "torch": torch.__version__, "mmcv": mmcv.__version__,
               "mmdet": version("mmdet"), "mmdet3d": version("mmdet3d"), "device": str(device), "threads": args.threads,
               "adapters": ["Import selected original modules; skip unused SOLOFusion dependencies",
                            "Remove MMCV CPU scatter image singleton", "Original metric's unused CUDA zeros allocated on CPU"]
                           if device.type == "cpu" else []}
    run_identity = {"source": identity, "prepared_sha256": sha256(args.prepared / "provenance.json"),
                    "labels_sha256": sha256(args.labels / "provenance.json"), "scope": scope, "runtime": runtime}
    identity_hash = hashlib.sha256(json.dumps(run_identity, sort_keys=True).encode()).hexdigest()
    if args.resume:
        if read_json(args.output / "provenance.json").get("identity") != run_identity:
            raise ValueError("Resume requires the same model, inputs and runtime")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "predictions").mkdir()
        write_json(args.output / "provenance.json", {"type": "CVTOccOriginalRun", "schema_version": 1, "identity": run_identity})
    (args.output / "predictions").resolve().relative_to(args.output.resolve())
    module = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(module, str(args.checkpoint), map_location="cpu", strict=True)
    print(f"Strictly loaded {sum(p.numel() for p in module.parameters())} original parameters", flush=True)
    wrapper = CpuParallel(module, device_ids=[]) if device.type == "cpu" else MMDataParallel(module.to(device), device_ids=[device.index or 0])
    wrapper.eval()
    rows = []
    if args.resume:
        checkpoint = torch.load(str(args.output / "history.pth"), map_location="cpu")
        if checkpoint["identity_sha256"] != identity_hash:
            raise ValueError("The temporal feature checkpoint belongs to a different run")
        rows = checkpoint["rows"]
        check_cursor(rows, tokens, args.output)
        module.prev_frame_info = move_history(checkpoint["history"], device)
    metric = Metric_mIoU(cfg.point_cloud_range, cfg.voxel_size, cfg.CLASS_NAMES)
    for row in rows:
        metric.add_batch(count_matrix=np.asarray(row["count_matrix"]), scene_id=row["scene_id"], frame_id=row["frame_id"])
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False,
                             shuffler_sampler=cfg.data.shuffler_sampler, nonshuffler_sampler=cfg.data.nonshuffler_sampler)
    target = min(args.max_frames or len(tokens), len(tokens))
    original_zeros = torch.zeros

    def device_zeros(*values, **options):
        if options.get("device") == "cuda" and device.type == "cpu":
            options["device"] = "cpu"
        return original_zeros(*values, **options)

    def publish(status, error=None):
        per_class = metric.per_class_iu(metric.hist)
        usable = per_class[:-1][np.isfinite(per_class[:-1])]
        timings = [row["forward_ms"] for row in rows][min(5, max(0, len(rows) - 1)):]
        summary = {"type": "CVTOccMiniEvaluation", "schema_version": 1, "status": status, "samples": len(rows),
                   "expected_samples": len(tokens), "complete_split": len(rows) == len(tokens), "scope": scope,
                   "miou_nonfree": float(usable.mean()) if len(usable) else None,
                   "class_iou": {name: float(value) if np.isfinite(value) else None for name, value in zip(cfg.CLASS_NAMES, per_class)},
                   "count_matrix_axes": ["prediction", "ground_truth"], "camera_visible_voxels": int(metric.hist.sum()),
                   "forward_ms": {"mean": float(np.mean(timings)), "p95": float(np.percentile(timings, 95)), "samples": len(timings)} if timings else None,
                   "frames": rows}
        if error:
            summary["error"] = error
        replace_json(args.output / "evaluation.json", summary)

    try:
        for index, data in enumerate(loader):
            if index < len(rows):
                continue
            if index >= target:
                break
            started = time.perf_counter()
            with torch.no_grad():
                result = wrapper(return_loss=False, rescale=True, **data)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            prediction = result["occ_pred"]
            if prediction.shape != (1, 200, 200, 16) or prediction.dtype != np.uint8 or np.any(prediction > 17):
                raise ValueError("The original model returned an invalid occupancy volume")
            gt, mask = result["occ_gt"].to(device), result["mask_camera"].to(device)
            # Preserve the author's forward_test call order (prediction rows / ground-truth columns).
            with patch.object(torch, "zeros", device_zeros):
                counts = module.pts_bbox_head.eval_metrics(torch.from_numpy(prediction).to(device), gt, mask)["count_matrix"]
            info = dataset.data_infos[index]
            meta = module.prev_frame_info["prev_img_metas_list"][-1]
            destination = args.output / "predictions" / (info["token"] + ".npy")
            with TemporaryDirectory(prefix=".occ-frame-", dir=args.output) as temporary:
                staged = Path(temporary) / "prediction.npy"
                np.save(staged, prediction[0], allow_pickle=False)
                staged.replace(destination)
            row = {"sample_token": info["token"], "timestamp_ns": int(info["timestamp"]) * 1000,
                   "scene_id": int(meta["scene_idx"]), "frame_id": int(info["frame_idx"]), "forward_ms": elapsed,
                   "prediction_sha256": sha256(destination), "count_matrix": counts.tolist()}
            rows.append(row)
            metric.add_batch(count_matrix=counts, scene_id=row["scene_id"], frame_id=row["frame_id"])
            with TemporaryDirectory(prefix=".occ-history-", dir=args.output) as temporary:
                staged = Path(temporary) / "history.pth"
                torch.save({"identity_sha256": identity_hash, "rows": rows,
                            "history": move_history(module.prev_frame_info, "cpu")}, str(staged))
                staged.replace(args.output / "history.pth")
            publish("running")
            print(f"{len(rows)}/{len(tokens)} {info['token']} forward {elapsed / 1000:.2f}s", flush=True)
        publish("complete" if len(rows) == len(tokens) else "partial")
        original_log = types.SimpleNamespace(log_buffer=types.SimpleNamespace(output={}, ready=False))
        metric.print_iou(metric.hist, runner=original_log)
        replace_json(args.output / "original_metrics.json", original_log.log_buffer.output)
    except (Exception, KeyboardInterrupt) as error:
        publish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", str(error))
        raise
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "run"):
        command = commands.add_parser(name)
        for field in ("upstream", "checkpoint", "labels", "output"):
            command.add_argument("--" + field, type=Path, required=True)
        if name == "prepare":
            command.add_argument("--dataset-root", type=Path, required=True)
            command.add_argument("--canbus-root", type=Path, required=True)
        else:
            command.add_argument("--prepared", type=Path, required=True)
            command.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
            command.add_argument("--threads", type=int, default=8)
            command.add_argument("--max-frames", type=int, help="Bounded path check; reports remain partial until all 81 frames finish")
            command.add_argument("--resume", action="store_true", help="Restore original temporal features and continue the same run")
    args = parser.parse_args()
    try:
        for key, value in vars(args).items():
            if isinstance(value, Path):
                setattr(args, key, value.absolute())
        if args.action == "run" and (args.threads < 1 or (args.max_frames is not None and args.max_frames < 1)):
            raise ValueError("Use positive thread and frame counts")
        prepare(args) if args.action == "prepare" else run(args)
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"CVT-Occ: {error}\n")


if __name__ == "__main__":
    main()

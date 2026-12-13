"""Run the pinned original CVPR 2026 MonoIA model on KITTI images and export Studio scenes."""

import argparse
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256 as digest
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import types
from unittest.mock import patch

import numpy as np


REPOSITORY = "https://github.com/alanzhangcs/MonoIA"
REVISION = "69d6ee30ca5e44848727387dd44af6d56d62c24f"
MODEL_REVISION = "e9c56d4f474bda66de8926f9dae8008c656addf7"
CHECKPOINT_URL = f"https://huggingface.co/zhihao406/MonoIA/resolve/{MODEL_REVISION}/MonoIA_KITTI_Val.pth"
CHECKPOINT_SHA256 = "b9c6f6f5136f426f510fb3473d2ddfc7d0bbce349831a1eb0fa736645c6fcdf8"
CONFIG = "config/monoia_val.yaml"


def sha256(path):
    checksum = digest()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_identity(upstream, checkpoint):
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != REVISION:
        raise ValueError(f"Use MonoIA revision {REVISION}; found {actual}")
    changed = subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain",
                                       "--untracked-files=no"], text=True).strip()
    if changed:
        raise ValueError("Use an unmodified checkout of the original MonoIA revision")
    if sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Use the author's pinned MonoIA KITTI validation checkpoint")
    return {"repository": REPOSITORY, "revision": REVISION, "config": CONFIG,
            "config_sha256": sha256(upstream / CONFIG),
            "focal_embeddings_sha256": sha256(upstream / "focal_list_feat.npy"),
            "checkpoint": {"url": CHECKPOINT_URL, "sha256": CHECKPOINT_SHA256}}


@lru_cache(maxsize=1)
def scene_helpers():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/vision/python"))
    from studio_scene_io import _rotation_quaternion, rigid_transform, validate_scene
    return _rotation_quaternion, rigid_transform, validate_scene


def detection_box(row, calibration, index):
    quaternion, rigid_transform, unused = scene_helpers()
    values = np.asarray(row, dtype=float)
    if values.shape != (14,) or not np.isfinite(values).all() or int(values[0]) != values[0] or not 0 <= values[0] < 3:
        raise ValueError("Expected a finite original MonoIA KITTI detection")
    height, width, length = values[6:9]
    if min(height, width, length) <= 0:
        raise ValueError("The model produced a non-positive 3D box size")
    camera_from_lidar = np.eye(4)
    camera_from_lidar[:3, :3] = calibration.R0 @ calibration.V2C[:, :3]
    camera_from_lidar[:3, 3] = calibration.R0 @ calibration.V2C[:, 3]
    lidar_from_camera = np.linalg.inv(rigid_transform(camera_from_lidar))
    center_camera = np.r_[values[9:12], 1.]
    center_camera[1] -= height / 2
    yaw = values[12]
    cosine, sine = math.cos(yaw), math.sin(yaw)
    # KITTI local length/right/up axes in the rectified camera (right/down/forward).
    camera_rotation = np.array([[cosine, sine, 0.], [0., 0., -1.], [-sine, cosine, 0.]])
    result = {"id": f"prediction-{index}", "class_name": ("Pedestrian", "Car", "Cyclist")[int(values[0])],
              "center": (lidar_from_camera @ center_camera)[:3].tolist(), "size": [length, width, height],
              "orientation_xyzw": quaternion(lidar_from_camera[:3, :3] @ camera_rotation)}
    # The author's uncertainty-weighted ranking score is not constrained to a probability.
    if 0 <= values[13] <= 1:
        result["confidence"] = float(values[13])
    return result


def frame_metadata(path):
    frames = {}
    if path is None:
        return frames
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        frame = json.loads(line)
        identifier = frame["frame"]
        if not isinstance(identifier, str) or not identifier.isascii() or not identifier.isdigit() or identifier in frames:
            raise ValueError("Frame metadata needs unique numeric string identifiers")
        timestamp = frame["timestamp_ns"]
        if (type(timestamp) is not int or not -(2**63) <= timestamp < 2**63
                or not isinstance(frame.get("timestamp_domain"), str) or not frame["timestamp_domain"].strip()):
            raise ValueError("Frame metadata needs exact integer nanoseconds and a declared timestamp domain")
        frames[identifier] = frame
    return frames


def cpu_attention(torch):
    # Importing the author dataset also imports its optional CUDA-only benchmark evaluator.
    evaluator = types.ModuleType("lib.datasets.kitti.kitti_eval_python.rotate_iou")

    def unavailable(*args, **kwargs):
        raise RuntimeError("The author's KITTI CUDA IoU evaluator is unavailable on this CPU runtime")

    evaluator.rotate_iou_gpu_eval = unavailable
    sys.modules[evaluator.__name__] = evaluator
    extension = types.ModuleType("MultiScaleDeformableAttention")
    sys.modules[extension.__name__] = extension
    from lib.models.monoia.ops.functions import ms_deform_attn_func as attention

    def reference(value, shapes, starts, locations, weights, step):
        if value.is_cuda:
            raise RuntimeError("The CPU attention adapter cannot execute CUDA tensors")
        return attention.ms_deform_attn_core_pytorch(value, shapes, locations, weights)

    attention.MSDeformAttnFunction.apply = staticmethod(reference)


def infer(args, directory, source):
    import torch
    import yaml
    from PIL import Image

    use_cuda = args.device == "cuda:0"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. MonoIA inference has not run")
    if args.official_evaluation and (not use_cuda or args.split != "val"):
        raise ValueError("The original KITTI benchmark evaluator requires CUDA and a labeled validation split")
    sys.path.insert(0, str(args.upstream))
    if not use_cuda:
        cpu_attention(torch)
    from lib.helpers.model_helper import build_model
    from lib.helpers.decode_helper import decode_detections, extract_dets_from_outputs
    from lib.datasets.kitti.kitti_dataset import KITTI_Dataset

    class RgbDataset(KITTI_Dataset):
        def get_image(self, index):
            # Palette PNGs retain their decoded RGB pixels without modifying the input file.
            return super().get_image(index).convert("RGB")

    torch.manual_seed(444)
    np.random.seed(444)
    cfg = yaml.safe_load((args.upstream / CONFIG).read_text())
    cfg["model"].update(device=args.device, focal_embedding_path=str(args.upstream / "focal_list_feat.npy"))
    cfg["dataset"]["root_dir"] = str(args.dataset_root)
    dataset = RgbDataset(args.split, cfg["dataset"], data_augmentation=False)
    ids = dataset.idx_list
    if (not ids or any(not name.isascii() or not name.isdigit() for name in ids)
            or len(ids) != len({int(name) for name in ids})):
        raise ValueError("The KITTI split must contain unique numeric frame identifiers")
    if args.frame and (len(args.frame) != len(set(args.frame)) or set(args.frame) - set(ids)):
        raise ValueError("Choose unique frames that belong to this KITTI split")
    selected = [index for index, name in enumerate(ids) if not args.frame or name in args.frame]
    if args.official_evaluation and len(selected) != len(dataset):
        raise ValueError("Use the complete provided validation split for its benchmark evaluation")
    metadata = frame_metadata(args.frame_metadata)
    if args.frame_metadata and any(ids[index] not in metadata for index in selected):
        raise ValueError("Frame metadata must cover every selected input frame")
    inputs = {}
    for index in selected:
        name = ids[index]
        files = {"image": Path(dataset.image_dir) / f"{int(name):06d}.png",
                 "calibration": Path(dataset.calib_dir) / f"{int(name):06d}.txt"}
        if args.split == "val":
            files["labels"] = Path(dataset.label_dir) / f"{int(name):06d}.txt"
        inputs[name] = {key: {"path": str(path), "sha256": sha256(path)} for key, path in files.items()}
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    backbone = {key[len("backbone."):]: value for key, value in checkpoint["model_state"].items()
                if key.startswith("backbone.")}
    # The full checkpoint contains all backbone tensors; avoid downloading a second initialization.
    with patch.object(torch.hub, "load_state_dict_from_url", lambda *a, **kw: backbone):
        with patch.object(torch.cuda, "current_device", lambda: torch.device("cpu")) if not use_cuda else nullcontext():
            model, unused_criterion = build_model(cfg["model"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model = model.to(args.device).eval()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, selected), batch_size=1,
                                        shuffle=False, num_workers=0)
    quaternion, rigid_transform, validate_scene = scene_helpers()
    scenes = directory / "scenes"
    predictions = directory / "predictions"
    scenes.mkdir()
    predictions.mkdir()
    rows, timings, recording = {}, [], []
    for batch, (images, calibs, targets, info) in enumerate(loader):
        images, calibs = images.to(args.device), calibs.to(args.device)
        targets = {name: value.to(args.device) for name, value in targets.items()}
        image_sizes = info["img_size"].to(args.device)
        if use_cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            with patch.object(torch.Tensor, "cuda", lambda tensor, *a, **kw: tensor.to(images.device)) if not use_cuda else nullcontext():
                outputs = model(images, calibs, targets, image_sizes, dn_args=0)
        if use_cuda:
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - started) * 1000)
        dets = extract_dets_from_outputs(outputs, K=dataset.max_objs, topk=cfg["tester"]["topk"]).detach().cpu().numpy()
        name = ids[selected[batch]]
        calibration = dataset.get_calib(int(name))
        numpy_info = {key: value.numpy() for key, value in info.items()}
        decoded = decode_detections(dets, numpy_info, [calibration], dataset.cls_mean_size, cfg["tester"]["threshold"])[int(name)]
        rows[name] = [[float(value) for value in row] for row in decoded]
        clock = metadata.get(name, {})
        scene = {"schema_version": 1, "type": "SceneSnapshot", "scene_id": name,
                 "timestamp_ns": clock.get("timestamp_ns", 0), "timestamp_domain": clock.get("timestamp_domain", "unspecified"),
                 "frame_id": "lidar_flu", "units": "meters", "source": "prediction",
                 "provenance": {"producer": "perception_studio.monoia", "model_id": "MonoIA KITTI Val (CVPR 2026)",
                     "model_sha256": CHECKPOINT_SHA256, "dataset_id": "kitti",
                     "notes": "Original uncertainty-weighted scores are preserved in detections.json and KITTI predictions. "
                              + ("Timestamp is supplied by the input metadata." if clock else "Acquisition time was not supplied; zero is an unspecified-time sentinel.")},
                 "boxes": [detection_box(row, calibration, i) for i, row in enumerate(decoded)]}
        validate_scene(scene)
        write_json(scenes / (name + ".json"), scene)
        with (predictions / (name + ".txt")).open("x") as stream:
            for row in decoded:
                stream.write(dataset.class_name[int(row[0])] + " 0.0 0 " + " ".join(f"{value:.2f}" for value in row[1:]) + "\n")
        scan = Path(dataset.data_dir) / "velodyne" / f"{int(name):06d}.bin"
        if scan.is_file():
            if scan.stat().st_size == 0 or scan.stat().st_size % 16:
                raise ValueError("The corresponding KITTI scan is not an XYZI float32 stream")
            rectified = np.eye(4)
            rectified[:3, :3] = calibration.R0 @ calibration.V2C[:, :3]
            rectified[:3, 3] = calibration.R0 @ calibration.V2C[:, 3]
            camera_from_rectified = np.eye(4)
            camera_from_rectified[:3, 3] = np.linalg.solve(calibration.P2[:, :3], calibration.P2[:, 3])
            image_path = Path(dataset.image_dir) / f"{int(name):06d}.png"
            with Image.open(image_path) as image:
                size = list(image.size)
            camera = {"camera_id": "image_2", "calibration_id": "kitti-" + name, "calibrated": True,
                      "image": str(image_path), "K": calibration.P2[:, :3].tolist(), "image_size": size,
                      "T_camera_source": rigid_transform(camera_from_rectified @ rectified).tolist()}
            if clock:
                camera.update(timestamp_ns=clock["timestamp_ns"], timestamp_domain=clock["timestamp_domain"])
            # KITTI object scans have no acquisition timestamps. Do not copy the image clock to LiDAR.
            recording.append({"dataset": "kitti", "scene": clock.get("scene", "KITTI-" + args.split),
                              "frame": name, "lidar": str(scan), "cameras": [camera],
                              "timestamp_ns": 0, "timestamp_domain": "unspecified"})
            inputs[name]["lidar_for_display"] = {"path": str(scan), "sha256": sha256(scan)}
        print(f"{name}: {len(decoded)} boxes, forward {timings[-1]:.1f} ms", flush=True)
    write_json(directory / "detections.json", {"columns": ["class_id", "alpha", "x1", "y1", "x2", "y2", "height", "width", "length",
               "camera_x", "camera_y_bottom", "camera_z", "rotation_y", "score"], "frames": rows})
    write_json(directory / "timings.json", {"scope": "model forward; loading, preprocessing and decoding excluded",
               "per_frame_ms": timings, "mean_ms": float(np.mean(timings)), "p95_ms": float(np.percentile(timings, 95))})
    if recording:
        with (directory / "frames.jsonl").open("x") as stream:
            for frame in recording:
                stream.write(json.dumps(frame, allow_nan=False) + "\n")
    if args.official_evaluation:
        logger = logging.getLogger("MonoIA.KITTI")
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
        score = dataset.eval(str(predictions), logger)
        write_json(directory / "metrics.json", {"metric": "Car moderate AP3D R40", "score": float(score),
                   "samples": len(selected), "split_sha256": sha256(Path(dataset.split_file))})
    return {"type": "MonoIAInference", "schema_version": 1, "source": source,
            "dataset": {"root": str(args.dataset_root), "split": args.split, "samples": len(selected), "inputs": inputs,
                        "split_sha256": sha256(Path(dataset.split_file)),
                        "frame_metadata_sha256": sha256(args.frame_metadata) if args.frame_metadata else None},
            "runtime": {"device": args.device, "packages": {name: version(name) for name in ("torch", "torchvision", "numpy", "pillow")},
                        "parameters": sum(parameter.numel() for parameter in model.parameters()),
                        "attention": "author CUDA extension" if use_cuda else "author ms_deform_attn_core_pytorch reference",
                        "cpu_adapters": [] if use_cuda else ["Focal tensors on input device", "Unused loss constructor on CPU", "CUDA benchmark evaluator disabled"]},
            "artifacts": {str(path.relative_to(directory)): sha256(path) for path in sorted(directory.rglob("*")) if path.is_file()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "checkpoint", "dataset-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--frame", action="append", help="Selected KITTI split identifier; repeat for multiple frames")
    parser.add_argument("--frame-metadata", type=Path, help="Optional JSONL with exact input timestamps; never inferred from file names")
    parser.add_argument("--official-evaluation", action="store_true", help="Run the author's CUDA KITTI evaluator on the complete supplied val split")
    args = parser.parse_args()
    try:
        for name in ("upstream", "checkpoint", "dataset_root"):
            setattr(args, name, getattr(args, name).resolve(strict=True))
        source = source_identity(args.upstream, args.checkpoint)
        output = args.output.absolute()
        if os.path.lexists(output):
            raise FileExistsError("Choose a new MonoIA result directory")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".monoia-", dir=output.parent) as temporary:
            stage = Path(temporary) / "result"
            stage.mkdir()
            write_json(stage / "provenance.json", infer(args, stage, source))
            if os.path.lexists(output):
                raise FileExistsError("The result directory was created by another process")
            stage.rename(output)
        print(output)
    except (AssertionError, ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"MonoIA: {error}\n")


if __name__ == "__main__":
    main()

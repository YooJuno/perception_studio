"""Run the unchanged DriveMA vLLM evaluator on locally available Waymo cameras."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

if __package__:
    from .drivema_review import REVISION, get, index_rows, prepare, review
    from .nuscenes_download import download, install_lock
    from .processing_queue import digest
else:
    from drivema_review import REVISION, get, index_rows, prepare, review
    from nuscenes_download import download, install_lock
    from processing_queue import digest


MODEL_REVISION = "d5f4905d2032da943a7ae8f22d5b2b8efbe4b0f7"
WEIGHT_SHA = "f7342f9c1dd3b32f61ace5ee3f582f2eb8bea4aca9212fd879a4a3ce2dbfc3a8"
WEIGHT_BYTES = 4_426_558_864
MODEL = "zwc2003/DriveMA-2B"
MODEL_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
               "generation_config.json", "processor_config.json", "preprocessor_config.json")
AUTHOR_SCRIPT = "run_vllm_infer_mutil_turn.py"
SCRIPT_SHA = "1eef79019574908f97afbb7dd840d229404f443f63448c5455c2456da01675e9"
CAMERAS = ("front_left", "front", "front_right")


def cuda_runtime(python):
    code = ("import json, torch, transformers, vllm; "
            "assert torch.cuda.is_available(), 'No CUDA device available'; "
            "print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, "
            "'vllm': vllm.__version__, 'device': torch.cuda.get_device_name(0)}))")
    try:
        result = subprocess.check_output([python, "-c", code], text=True, stderr=subprocess.STDOUT, timeout=45)
        return json.loads(result.splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise RuntimeError("DriveMA inference needs a CUDA Python environment with PyTorch, Transformers and vLLM. "
                           "Set PERCEPTION_DRIVEMA_CUDA_PYTHON to that interpreter where needed.") from exc


def selected_frames(meta, images, limit):
    if limit < 1 or limit > 479:
        raise ValueError("Choose 1–479 DriveMA validation captures")
    root = (images / "images" / "val").resolve()
    if not root.is_dir():
        raise ValueError("Select the Waymo dataset folder containing images/val")
    complete, image_hashes = [], {}
    for sid, row in index_rows(meta).items():
        if not re.fullmatch(r"[0-9a-f]{32}-[0-9]+", sid):
            raise ValueError(f"Unexpected DriveMA sample ID {sid}")
        scene = sid.split("-", 1)[0]
        cameras = {sensor: (root / scene / f"{sid}_{sensor}.jpg").resolve() for sensor in CAMERAS}
        if not all(path.is_relative_to(root) and path.is_file() for path in cameras.values()):
            continue
        for path in cameras.values():
            with Image.open(path) as frame:
                if frame.format != "JPEG" or max(frame.size) > 5000:
                    raise ValueError(f"Invalid Waymo camera JPEG {path.name}")
                frame.verify()
        image_hashes[sid] = {sensor: digest(path) for sensor, path in cameras.items()}
        complete.append({**row, "images": {sensor: str(path) for sensor, path in cameras.items()}})
        if len(complete) == limit:
            break
    if not complete:
        raise ValueError("None of the 479 validation captures has all three front Waymo cameras in this folder")
    return complete, image_hashes


def model_path(cache, provided=None):
    root = provided.resolve() if provided else cache / "models" / MODEL_REVISION
    weights = root / "model.safetensors"
    if not provided:
        root.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/"
        with install_lock(root / ".download.lock"):
            for name in MODEL_FILES:
                if (root / name).is_file():
                    continue
                target = root / f"{name}.part"
                get(url + name + "?download=true", target, 25_000_000)
                target.replace(root / name)
            if not weights.exists():
                pending = weights.with_suffix(".part")
                left = WEIGHT_BYTES - (pending.stat().st_size if pending.exists() else 0)
                if shutil.disk_usage(root).free < left + 500_000_000:
                    raise ValueError("DriveMA-2B needs additional storage for its 4.43 GB weight file")
                download(pending, url + weights.name + "?download=true", label="DriveMA-2B", max_bytes=WEIGHT_BYTES)
                if digest(pending) != WEIGHT_SHA:
                    pending.unlink()
                    raise ValueError("DriveMA-2B weight checksum differs from the published checkpoint")
                pending.replace(weights)
                pending.with_suffix(pending.suffix + ".json").unlink(missing_ok=True)
                return root.resolve()
    if (not all((root / name).is_file() for name in MODEL_FILES) or not weights.is_file() or
            weights.stat().st_size != WEIGHT_BYTES or digest(weights) != WEIGHT_SHA):
        raise ValueError("Select the official DriveMA-2B checkpoint with all of its model files")
    return root.resolve()


def infer(cache, output, images, limit, checkpoint):
    python = os.environ.get("PERCEPTION_DRIVEMA_CUDA_PYTHON", sys.executable)
    runtime = cuda_runtime(python)
    source, (meta, _) = prepare(cache)
    cases, image_hashes = selected_frames(meta, images, limit)
    print(f"Running original DriveMA with {len(cases)} complete Waymo captures", flush=True)
    model = model_path(cache, checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".drivema-infer-", dir=output.parent) as temp:
        temp = Path(temp)
        binary = source / AUTHOR_SCRIPT
        with install_lock(cache / ".prepare.lock"):
            if not binary.is_file() or digest(binary) != SCRIPT_SHA:
                partial = temp / AUTHOR_SCRIPT
                get(f"https://raw.githubusercontent.com/Tsinghua-MARS-Lab/DriveMA/{REVISION}/tools/infer_scripts/{AUTHOR_SCRIPT}",
                    partial, 200_000)
                if digest(partial) != SCRIPT_SHA:
                    raise ValueError("DriveMA author inference source has an unexpected checksum")
                partial.replace(binary)
        inputs = temp / "waymo-inputs.jsonl"
        inputs.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in cases), encoding="utf-8")
        predictions = temp / "predictions.jsonl"
        subprocess.run([python, "-u", str(binary), "--input_jsonl", str(inputs), "--output_jsonl", str(predictions),
                        "--model_path", str(model), "--batch_size", "1", "--temperature", "0", "--repeat_num", "1"], check=True)
        if index_rows(predictions, 0).keys() != image_hashes.keys():
            raise ValueError("The author runtime did not return one response for every selected Waymo capture")
        provenance = {"model": MODEL, "revision": MODEL_REVISION, "weights_sha256": WEIGHT_SHA,
                      "script_sha256": SCRIPT_SHA, "image_sha256": image_hashes, "runtime": runtime}
        return review(cache, output, predictions, 0, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    print(infer(args.cache.resolve(), args.output.resolve(), args.images, args.limit, args.checkpoint), flush=True)

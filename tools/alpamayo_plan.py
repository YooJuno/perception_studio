"""Run NVIDIA Alpamayo 1.5 on a single Scene frame's causal input bundle."""

import argparse
import json
from pathlib import Path
import sys

MODEL = "nvidia/Alpamayo-1.5-10B"
STEP_NS = 100_000_000
IMAGE_COUNT = 4
HISTORY_COUNT = 16
WAYPOINT_COUNT = 64


def validate_request(request):
    if (request["type"] != "AlpamayoInput" or request["schema_version"] != 1
            or request["coordinate_frame"] != "ego_flu"):
        raise ValueError("Unsupported Alpamayo input format.")
    cutoff = request["timestamp_ns"]
    if type(cutoff) is not int or cutoff < 0:
        raise ValueError("Invalid Alpamayo frame timestamp.")
    history = request["ego_history"]
    expected = list(range(cutoff - (HISTORY_COUNT - 1) * STEP_NS, cutoff + 1, STEP_NS))
    if [pose["timestamp_ns"] for pose in history] != expected:
        raise ValueError("Invalid causal ego history.")
    cameras = request["cameras"]
    roles = [camera["index"] for camera in cameras]
    if 1 not in roles or roles != sorted(set(roles)) or not set(roles) <= {0, 1, 2, 6}:
        raise ValueError("Invalid Alpamayo camera roles.")
    for camera in cameras:
        images = camera["images"]
        if len(images) != IMAGE_COUNT or len({image["path"] for image in images}) != IMAGE_COUNT:
            raise ValueError("Alpamayo requires four distinct images per camera.")
        previous = -1
        for index, image in enumerate(images):
            target = cutoff - (IMAGE_COUNT - 1 - index) * STEP_NS
            times = (image["timestamp_ns"], image["source_timestamp_ns"])
            observed = max(times)
            if (any(type(stamp) is not int or not 0 <= stamp <= target for stamp in times)
                    or observed <= previous or target - observed > STEP_NS):
                raise ValueError("Invalid camera history. A camera image exceeds its time window.")
            previous = observed


def predict(request):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install NVIDIA Alpamayo 1.5 and set PERCEPTION_ALPAMAYO_PYTHON to its Python executable.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("Alpamayo requires a CUDA GPU. This Python environment cannot access one.")
    try:
        from alpamayo1_5 import helper
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Install NVIDIA Alpamayo 1.5 in the environment used by PERCEPTION_ALPAMAYO_PYTHON.") from exc

    frames = []
    for camera in request["cameras"]:
        for entry in camera["images"]:
            with Image.open(entry["path"]) as image:
                resized = ImageOps.pad(image.convert("RGB"), (576, 320), method=Image.Resampling.BILINEAR)
                frames.append(torch.from_numpy(np.array(resized)).permute(2, 0, 1))
    indices = torch.tensor([camera["index"] for camera in request["cameras"]])
    messages = helper.create_message(torch.stack(frames), camera_indices=indices)
    print("Loading Alpamayo 1.5 model", flush=True)
    model = Alpamayo1_5.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    processor = helper.get_processor(model.tokenizer)
    tokens = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                           continue_final_message=True, return_dict=True, return_tensors="pt")
    history = request["ego_history"]
    data = helper.to_device({
        "tokenized_data": tokens,
        "ego_history_xyz": torch.tensor([pose["xyz"] for pose in history], dtype=torch.float32)[None, None],
        "ego_history_rot": torch.tensor([pose["rotation"] for pose in history], dtype=torch.float32)[None, None],
    }, "cuda")
    print("Computing the trajectory from camera and ego history", flush=True)
    torch.cuda.manual_seed_all(42)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=data, top_p=.98, temperature=.6, num_traj_samples=1, max_generation_length=256,
            return_extra=True,
        )
    if tuple(xyz.shape) != (1, 1, 1, WAYPOINT_COUNT, 3) or not torch.isfinite(xyz).all().item():
        raise ValueError("Alpamayo returned an invalid trajectory.")
    explanation = np.asarray(extra["cot"]).reshape(-1)
    return xyz[0, 0, 0].float().cpu().tolist(), str(explanation[0])[:4096] if explanation.size else ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        validate_request(request)
        waypoints, explanation = predict(request)
        output = {key: request[key] for key in ("scene", "frame", "timestamp_ns", "coordinate_frame")}
        output.update(type="AlpamayoPlan", schema_version=1, model=MODEL, step_ns=STEP_NS,
                      waypoints=waypoints, explanation=explanation)
        temporary = args.result.with_suffix(".tmp")
        temporary.write_text(json.dumps(output, allow_nan=False), encoding="utf-8")
        temporary.replace(args.result)
    except Exception as exc:
        print(f"Alpamayo: {' '.join(str(exc).split())[:550]}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

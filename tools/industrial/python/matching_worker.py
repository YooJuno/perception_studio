"""Run verified original SuperPoint/LightGlue locally without inference downloads."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

from matching_assets import ASSETS, REVISION, provenance, verify_assets
from runtime_environment import watch_parent


def load_models(directory):
    import torch
    verify_assets(directory)
    if version("torch").split("+")[0] != "2.6.0":
        raise ValueError("Reinstall the pinned learned feature runtime")
    sys.path.insert(0, str(directory / "source.zip" / f"LightGlue-{REVISION}"))
    from lightglue import SuperPoint, LightGlue
    torch.set_num_threads(2)
    previous = torch.hub.load_state_dict_from_url

    def local_weights(url, *args, **kwargs):
        name = Path(urlparse(url).path).name
        if name not in ASSETS or ASSETS[name][0] != url:
            raise ValueError("The feature model requested an undeclared weight artifact")
        return torch.load(directory / name, map_location="cpu", weights_only=True)

    try:
        torch.hub.load_state_dict_from_url = local_weights
        extractor = SuperPoint(max_num_keypoints=1024).eval().cpu()
        matcher = LightGlue(features="superpoint", flash=False).eval().cpu()
    finally:
        torch.hub.load_state_dict_from_url = previous
    return extractor, matcher


def match(directory, request):
    import cv2
    import numpy as np
    import torch
    started = time.perf_counter()
    extractor, matcher = load_models(directory)
    pairs = request["pairs"]
    if not isinstance(pairs, list) or len(pairs) > 128:
        raise ValueError("Select at most 128 image pairs")
    cache = {}

    def features(path, mask_path):
        key = path, mask_path
        if key not in cache:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None or image.shape[:2] != mask.shape or max(image.shape[:2]) > 8192:
                raise ValueError("Learned features need a bounded image and mask on the same grid")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
            result = extractor.extract(tensor, resize=1024)
            points = result["keypoints"][0].detach().cpu().numpy()
            pixel = np.rint(points).astype(int)
            valid = ((pixel[:, 0] >= 0) & (pixel[:, 1] >= 0) &
                     (pixel[:, 0] < mask.shape[1]) & (pixel[:, 1] < mask.shape[0]))
            indices = np.flatnonzero(valid)
            indices = indices[mask[pixel[indices, 1], pixel[indices, 0]] > 0]
            for name in ("keypoints", "keypoint_scores", "descriptors"):
                if name in result: result[name] = result[name][:, indices]
            cache[key] = result
        return cache[key]

    rows = []
    with torch.inference_mode():
        for pair in pairs:
            first, second = features(pair["image0"], pair["mask0"]), features(pair["image1"], pair["mask1"])
            indices = np.empty((0, 2), np.int64)
            if first["keypoints"].shape[1] and second["keypoints"].shape[1]:
                indices = matcher({"image0": first, "image1": second})["matches"][0].cpu().numpy()
            a = first["keypoints"][0].cpu().numpy()
            b = second["keypoints"][0].cpu().numpy()
            rows.append({"source": pair["source"], "target": pair["target"], "keypoint_ids0": indices[:, 0].tolist(),
                         "points0": a[indices[:, 0]].tolist(), "points1": b[indices[:, 1]].tolist()})
    return {"pairs": rows, "provenance": {**provenance(), "torch": version("torch"), "device": "cpu"},
            "elapsed_ms": (time.perf_counter() - started) * 1000}


def main():
    # The native app owns dataset_study, which owns this isolated model worker.
    # Stop inference even when that intermediate process is killed by a deadline.
    watch_parent()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = match(args.directory, json.loads(args.request.read_text()))
    except Exception as error:
        result = {"error": str(error)}
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, allow_nan=False) + "\n")
    pending.replace(args.output)
    return int("error" in result)


if __name__ == "__main__":
    raise SystemExit(main())

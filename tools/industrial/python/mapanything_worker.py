"""Run unmodified MapAnything inference with locally pinned DINOv2 code."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import torch

from mapanything_assets import unpack_sources, verify_assets
from runtime_environment import watch_parent


def infer(request, assets, output):
    verify_assets(assets)
    if torch.version.cuda is not None:
        raise ValueError("Use the isolated MapAnything CPU runtime")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with TemporaryDirectory(prefix="mapanything-code-") as folder:
        source, encoder = unpack_sources(assets, Path(folder))
        sys.path.insert(0, str(source))
        from mapanything.models import MapAnything
        from mapanything.utils.image import preprocess_inputs

        inputs = [
            {"img": np.load(request.parent / row["image"], allow_pickle=False),
             "intrinsics": np.asarray(row["intrinsics"], dtype=np.float32),
             "camera_poses": np.asarray(row["camera_to_world"], dtype=np.float32)}
            for row in json.loads(request.read_text(encoding="utf-8"))["views"]
        ]
        processed = preprocess_inputs(inputs)
        hub_load = torch.hub.load

        def local_dinov2(repository, model, **options):
            # UniCeption names the GitHub repository. Resolve that request to the verified checkout.
            if repository != "facebookresearch/dinov2" or options.get("pretrained") is not False:
                raise ValueError("MapAnything requested an unpinned encoder or separate encoder weights")
            return hub_load(str(encoder), model, source="local", **options)

        started = time.perf_counter()
        with patch.object(torch.hub, "load", local_dinov2):
            model = MapAnything.from_pretrained(str(assets), local_files_only=True, strict=True).eval()
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        with torch.inference_mode():
            predictions = model.infer(processed, use_amp=False)
        inference_seconds = time.perf_counter() - started
        if len(predictions) != len(processed):
            raise ValueError("The pinned model did not return every observation")

        for index, (prediction, source_view) in enumerate(zip(predictions, processed)):
            def array(key):
                return prediction[key][0].detach().float().cpu().numpy()

            np.savez_compressed(output / f"prediction-{index:02}.npz",
                                depth_z_m=array("depth_z")[..., 0], points_m=array("pts3d"),
                                mask=array("mask")[..., 0] > 0, colors=array("img_no_norm"),
                                input_intrinsics=source_view["intrinsics"][0].cpu().numpy(),
                                predicted_intrinsics=array("intrinsics"), predicted_camera_to_world=array("camera_poses"))

    packages = {name: version(name) for name in ("torch", "torchvision", "torchaudio", "mapanything", "uniception",
                                                 "huggingface-hub", "safetensors", "opencv-python-headless", "numpy")}
    (output / "mapanything-runtime.json").write_text(json.dumps({
        "device": "cpu", "precision": "float32", "threads": torch.get_num_threads(), "packages": packages,
        "load_seconds": load_seconds, "inference_seconds": inference_seconds,
        "preprocessing": {"resize_mode": "fixed_mapping", "resolution_set": 518, "normalization": "dinov2"},
        "inference": {"memory_efficient_inference": True, "minibatch_size": None, "use_amp": False,
                      "apply_mask": True, "mask_edges": True, "apply_confidence_mask": False,
                      "use_multiview_confidence": False},
    }, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    watch_parent()
    infer(options.request.resolve(strict=True), options.assets.resolve(strict=True), options.output.resolve(strict=True))


if __name__ == "__main__":
    main()

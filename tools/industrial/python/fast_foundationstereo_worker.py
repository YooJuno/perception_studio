"""Call the pinned FastFoundationStereo.forward without changing upstream sources."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fast_foundationstereo_assets import CHECKPOINT, MAX_DISPARITY, SOURCE_ROOT, VALID_ITERS, verify_assets
from runtime_environment import watch_parent


def load_model(directory):
    verify_assets(directory)
    if version("torch").split("+")[0] != "2.6.0":
        raise ValueError("Install the pinned Fast-FoundationStereo PyTorch runtime")
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    import torch
    sys.path.insert(0, str(directory / "source.zip" / SOURCE_ROOT))
    from core.foundation_stereo import FastFoundationStereo
    from core.utils.utils import InputPadder
    from Utils import set_seed

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    set_seed(0)
    # NVIDIA publishes this checkpoint as a serialized model. Only the exact
    # SHA-256 verified release above is accepted for deserialization.
    model = torch.load(directory / CHECKPOINT, map_location="cpu", weights_only=False)
    if not isinstance(model, FastFoundationStereo):
        raise ValueError("Expected NVIDIA's official FastFoundationStereo model")
    model.args.valid_iters = VALID_ITERS
    model.args.max_disp = MAX_DISPARITY
    model.args.mixed_precision = False
    return model.float().eval(), InputPadder


def infer(directory, source, destination):
    import numpy as np

    model, input_padder = load_model(directory)
    import torch
    with np.load(source, allow_pickle=False) as pair:
        left, right = pair["left"], pair["right"]
    if (left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3 or min(left.shape[:2]) < 32 or
            max(left.shape[:2]) > 2048 or left.shape[0] * left.shape[1] > 1_600_000 or
            left.dtype != np.uint8 or right.dtype != np.uint8):
        raise ValueError("Expected equal rectified 8-bit RGB inputs between 32 pixels and 1.6 megapixels")
    first, second = [torch.from_numpy(image.copy()).float()[None].permute(0, 3, 1, 2) for image in (left, right)]
    padder = input_padder(first.shape, divis_by=32, force_square=False)
    first, second = padder.pad(first, second)
    started = time.perf_counter()
    with torch.inference_mode():
        disparity = model.forward(first, second, iters=VALID_ITERS, test_mode=True, optimize_build_volume="pytorch1")
        disparity = padder.unpad(disparity.float()).numpy().reshape(left.shape[:2])
    elapsed = 1000. * (time.perf_counter() - started)
    if not np.isfinite(disparity).all():
        raise ValueError("The original stereo model produced non-finite disparities")
    np.savez(destination, disparity=np.maximum(disparity, 0.), inference_ms=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    watch_parent()
    if args.check:
        load_model(args.cache)
    elif args.input and args.output:
        infer(args.cache, args.input, args.output)
    else:
        parser.error("Choose --check or specify --input and --output")


if __name__ == "__main__":
    main()

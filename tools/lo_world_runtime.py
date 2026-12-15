"""Prepare LO-World's original source and a separate CPU inference environment."""

import importlib
from pathlib import Path
import sys
import types

if __package__:
    from .drivema_review import get
    from .nuscenes_download import install_lock
    from .processing_queue import digest
    from .research_source import pinned_checkout
    from .research_torch import cpu_environment as prepare_torch
else:
    from drivema_review import get
    from nuscenes_download import install_lock
    from processing_queue import digest
    from research_source import pinned_checkout
    from research_torch import cpu_environment as prepare_torch


REVISION = "1221014aa69ce526d9e0684d7c1863b5a77a9a79"
MODEL_REVISION = "b247490cca2ab797c83934f933069830af16197f"
CHECKPOINT_SHA = "b6a6fc3bd1a7dd18d9b5f0402315c9cc40706d959c8c1aed7cc52265e4733183"
ENVIRONMENT = ("mmengine==0.10.7", "numpy==2.0.2", "scipy==1.13.1", "numba==0.61.2", "opencv-python-headless>=4.10,<4.12",
               "timm==1.0.22", "einops==0.8.0", "Pillow", "yapf<0.40.2", "terminaltables", "pycocotools",
               "huggingface-hub==1.20.1", "diffusers==0.38.0", "pyquaternion", "prettytable")
OPENMMLAB = ("mmcv-lite==2.1.0", "mmdet==3.3.0", "mmdet3d==1.4.0", "nuscenes-devkit==1.2.0")


def original(cache, checkout=None):
    # Sparse checkout in non-cone mode is unnecessary: keep the small tools tree.
    return pinned_checkout(cache, "https://github.com/lzzzzzm/LO-World.git", REVISION,
                           ("projects", "configs", "tools"), checkout)


def checkpoint(cache, supplied=None):
    path = supplied or cache / "bev_world_6f.pth"
    if supplied is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with install_lock(path.parent / ".model.lock"):
            if not path.is_file() or digest(path) != CHECKPOINT_SHA:
                partial = path.with_suffix(".part")
                print("Downloading the original LO-World 6-frame checkpoint", flush=True)
                get(f"https://huggingface.co/JimmyLiaoo/LO-World/resolve/{MODEL_REVISION}/{path.name}?download=true",
                    partial, 241_000_000)
                if digest(partial) != CHECKPOINT_SHA:
                    raise ValueError("The official LO-World checkpoint checksum differs")
                partial.replace(path)
    elif not path.is_file() or digest(path) != CHECKPOINT_SHA:
        raise ValueError("Use the original LO-World bev_world_6f.pth checkpoint")
    return path


def cpu_environment(cache):
    return prepare_torch(cache, REVISION, ENVIRONMENT, "import torch, mmengine, mmcv, mmdet3d, diffusers, numba, timm",
                         no_deps=OPENMMLAB)


def load_model(source, weights, threads):
    import torch
    from mmcv.utils import ext_loader
    from mmengine.config import Config

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("The original model called a compiled operator in the CPU inference path")

    load_extension = ext_loader.load_ext

    def cpu_extension(name, functions):
        try:
            return load_extension(name, functions)
        except ModuleNotFoundError as error:
            if error.name != "mmcv." + name:
                raise
            # MMCV already includes the PyTorch deformable-attention implementation.
            # Hold unavailable compiled symbols at import time, and fail if any is called.
            return types.SimpleNamespace(**dict.fromkeys(functions, unavailable))

    class InferenceOnlyLoss(torch.nn.Module):
        def forward(self, *_args, **_kwargs):
            raise RuntimeError("Training loss cannot run in the CPU inference runtime")

    sys.path.insert(0, str(source))
    for package in ("projects", "projects.datasets", "projects.datasets.transforms"):
        module = types.ModuleType(package)
        module.__path__ = [str(source.joinpath(*package.split(".")))]
        sys.modules[package] = module
    ext_loader.load_ext = cpu_extension
    try:
        importlib.import_module("projects.models")
        importlib.import_module("projects.losses")
        from mmdet3d.registry import MODELS
        torch.set_num_threads(threads)
        config = Config.fromfile(source / "configs/world_model/bev_world_6f.py", import_custom_modules=False)
        config.model.vae_pretrained = None
        config.model.world_pretrained = None
        config.model.vae.occ_focal_loss = InferenceOnlyLoss()
        model = MODELS.build(config.model).eval()
    finally:
        ext_loader.load_ext = load_extension
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    return model, len(state)

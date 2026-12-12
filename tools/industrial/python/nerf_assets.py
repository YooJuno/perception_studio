"""Pinned NeRF-pytorch reproduction and an isolated CPU training environment."""

import os
from pathlib import Path
import subprocess
import sys

from artifact_download import download_verified
from mask_model_assets import artifact_sources, matches
from runtime_environment import prepare_runtime

MODEL_ID = "nerf-pytorch-cpu"
REPOSITORY = "https://github.com/yenchenlin/nerf-pytorch"
REVISION = "63a5a630c9abd62b0f21c08703d0ac2ea7d4b9dd"
ASSETS = {"source.zip": (f"https://codeload.github.com/yenchenlin/nerf-pytorch/zip/{REVISION}",
                         "f2836cddc6b2a49fafca073240278df056680f3ffdd9f7bab5f66de992e120d8")}
SIZES = {"source.zip": 362_355}


def provenance():
    return {"repository": REPOSITORY, "revision": REVISION, "artifacts": artifact_sources(ASSETS),
            "implementation": "third-party PyTorch reproduction of NeRF; parameters trained per dataset export",
            "license": f"{REPOSITORY}/blob/{REVISION}/LICENSE"}


def verify_assets(directory):
    for name, (_, expected) in ASSETS.items():
        if not matches(directory / name, expected):
            raise ValueError("Download or verify the NeRF-pytorch CPU training runtime")


def download_assets(directory, budget):
    download_verified(directory, budget, ASSETS, SIZES)


def install_runtime(directory, budget):
    python = directory / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    log_path = directory / "runtime-install.log"
    def run(command, message):
        budget.checkpoint(); budget.emit(phase="preparing", message=message)
        with log_path.open("ab") as log, subprocess.Popen(command, stdout=log, stderr=log) as process:
            try:
                while True:
                    try:
                        code = process.wait(timeout=5); budget.checkpoint(); return code
                    except subprocess.TimeoutExpired:
                        budget.checkpoint(); budget.emit(phase="preparing", message=message)
            finally:
                if process.poll() is None: process.kill()
    probe = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
             "from nerf_worker import load_source; load_source(Path(sys.argv[2]))")
    check = [python, "-I", "-c", probe, Path(__file__).parent, directory]
    if python.is_file() and run(check, "Checking NeRF-pytorch CPU runtime") == 0: return
    pip = prepare_runtime(directory / "runtime", lambda command: run(command, "Preparing NeRF CPU runtime"))
    pip += ["--disable-pip-version-check", "install"]
    index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if run(pip + index + ["torch==2.6.0"], "Installing NeRF PyTorch CPU"):
        raise RuntimeError(f"Could not install NeRF PyTorch. See {log_path}")
    packages = ["numpy==2.2.6", "opencv-python-headless==4.11.0.86", "matplotlib==3.10.1", "imageio==2.37.0", "tqdm==4.67.1"]
    if run(pip + packages, "Installing NeRF source dependencies") or run(check, "Checking NeRF model and volume renderer"):
        raise RuntimeError(f"Could not load the pinned NeRF source. See {log_path}")

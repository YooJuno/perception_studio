"""Pinned original SuperPoint/LightGlue code, weights and CPU environment."""

import os
from pathlib import Path
import subprocess
import sys

from mask_model_assets import artifact_sources, matches
from runtime_environment import prepare_runtime
from artifact_download import download_verified

MODEL_ID = "lightglue-superpoint"
REVISION = "5a650c444718caffc2669dc0094cde908f42dd73"
REPOSITORY = "https://github.com/cvg/LightGlue"
ASSETS = {
    "source.zip": (f"https://codeload.github.com/cvg/LightGlue/zip/{REVISION}",
                   "c3f6b0b5b445aeade511bf1470255404a0094fefbdae9e2c599c03c8e3830a8b"),
    "superpoint_v1.pth": (f"{REPOSITORY}/releases/download/v0.1_arxiv/superpoint_v1.pth",
                          "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e"),
    "superpoint_lightglue.pth": (f"{REPOSITORY}/releases/download/v0.1_arxiv/superpoint_lightglue.pth",
                               "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a"),
}
SIZES = {"source.zip": 6_089_672, "superpoint_v1.pth": 5_206_086, "superpoint_lightglue.pth": 47_500_279}


def download_assets(directory, budget):
    download_verified(directory, budget, ASSETS, SIZES)


def provenance():
    return {"repository": REPOSITORY, "revision": REVISION, "models": ["SuperPoint", "LightGlue"],
            "weight_release": "v0.1_arxiv", "artifacts": artifact_sources(ASSETS),
            "license": f"{REPOSITORY}/blob/{REVISION}/LICENSE"}


def verify_assets(directory):
    for name, (_, expected) in ASSETS.items():
        if not matches(directory / name, expected):
            raise ValueError(f"Download or verify SuperPoint/LightGlue: {name} changed")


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

    probe = ("import sys; from pathlib import Path; "
             "sys.path.insert(0, sys.argv[1]); from matching_worker import load_models; "
             "load_models(Path(sys.argv[2]))")
    check = [python, "-I", "-c", probe, Path(__file__).parent, directory]
    if python.is_file() and run(check, "Checking learned feature runtime") == 0:
        return
    pip = prepare_runtime(directory / "runtime", lambda command: run(command, "Preparing learned feature runtime"))
    pip += ["--disable-pip-version-check", "install"]
    index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if run(pip + index + ["torch==2.6.0", "torchvision==0.21.0"], "Installing learned feature CPU runtime"):
        raise RuntimeError(f"Could not install learned feature PyTorch. See {log_path}")
    if run(pip + ["numpy==2.2.6", "opencv-python-headless==4.11.0.86", "kornia==0.7.3"], "Installing feature matching dependencies"):
        raise RuntimeError(f"Could not install learned feature dependencies. See {log_path}")
    if run(check, "Checking original SuperPoint/LightGlue weights"):
        raise RuntimeError(f"Could not load the learned feature models. See {log_path}")

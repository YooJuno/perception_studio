"""Install NVIDIA's original CVPR 2026 stereo model in an isolated CPU runtime."""

import os
from pathlib import Path
import subprocess
import sys

from artifact_download import download_verified
from mask_model_assets import artifact_sources, matches
from runtime_environment import prepare_runtime


MODEL_ID = "fast-foundationstereo"
REPOSITORY = "https://github.com/NVlabs/Fast-FoundationStereo"
PROJECT = "https://nvlabs.github.io/Fast-FoundationStereo/"
REVISION = "476f4249561f7c79ca707326954f9255643412a6"
SOURCE_ROOT = f"Fast-FoundationStereo-{REVISION}"
CHECKPOINT = "model_best_bp2_serialize.pth"
VALID_ITERS = 8
MAX_DISPARITY = 192
ASSETS = {
    "source.zip": (f"https://codeload.github.com/NVlabs/Fast-FoundationStereo/zip/{REVISION}",
                   "45db7d8fe95bdb27fc60c189b391f64d88ac16aa43ea8a19ba217f883e0064ed"),
    "cfg.yaml": ("https://drive.usercontent.google.com/download?id=1GDBRYL-ZaLpXEtWfGFRJvkBc_2sywjgj&export=download&confirm=t",
                 "d45afe99b176454d5aff416edf16c8da6a99579f8f374b927f37907442a7d6bc"),
    CHECKPOINT: ("https://drive.usercontent.google.com/download?id=1W1V1H64l9bAi97boEQQ2ueNzzGmSMz-E&export=download&confirm=t",
                 "af0658f289ec840b292645f8d5538978f06e8cabaa1fd31e84acc91af268e990"),
}
SIZES = {"source.zip": 37_862_838, "cfg.yaml": 182, CHECKPOINT: 71_098_210}


def provenance():
    return {"repository": REPOSITORY, "project": PROJECT, "revision": REVISION, "paper": "https://arxiv.org/abs/2512.11130",
            "checkpoint": "23-36-37", "artifacts": artifact_sources(ASSETS),
            "license": f"{REPOSITORY}/blob/{REVISION}/LICENSE.txt"}


def runtime_python(directory):
    return directory / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def verify_assets(directory):
    for name, (_, digest) in ASSETS.items():
        if not matches(directory / name, digest):
            raise ValueError(f"Download or verify Fast-FoundationStereo 23-36-37: {name} is missing or changed")


def download_assets(directory, budget):
    download_verified(directory, budget, ASSETS, SIZES)


def install_runtime(directory, budget):
    python = runtime_python(directory)
    log_path = directory / "runtime-install.log"

    def run(command, message):
        budget.checkpoint()
        with log_path.open("ab") as log, subprocess.Popen(command, stdout=log, stderr=log) as process:
            try:
                while True:
                    budget.emit(phase="preparing", message=message)
                    try:
                        return process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        budget.checkpoint()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    check = [python, "-I", Path(__file__).with_name("fast_foundationstereo_worker.py"), directory, "--check"]
    if python.is_file() and run(check, "Checking NVIDIA's model and runtime") == 0:
        return
    pip = prepare_runtime(directory / "runtime", lambda cmd: run(cmd, "Preparing isolated Fast-FoundationStereo runtime"))
    pip += ["--disable-pip-version-check", "install"]
    index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    dependencies = ["numpy==2.2.6", "timm==1.0.22", "einops==0.8.1", "omegaconf==2.3.0", "scipy==1.15.3",
                    "scikit-image==0.25.2", "opencv-python-headless==4.11.0.86", "imageio==2.37.0", "PyYAML==6.0.2"]
    if (run(pip + index + ["torch==2.6.0", "torchvision==0.21.0"], "Installing Fast-FoundationStereo PyTorch CPU") or
            run(pip + dependencies, "Installing NVIDIA source dependencies") or
            run(check, "Checking NVIDIA's 23-36-37 checkpoint")):
        raise RuntimeError(f"Could not install Fast-FoundationStereo. See {log_path}")

"""Install the official MapAnything Apache checkpoint and its pinned sources."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from artifact_download import download_verified
from mask_model_assets import artifact_sources, matches
from runtime_environment import prepare_runtime

MODEL_ID = "mapanything-apache"
REPOSITORY = "https://github.com/facebookresearch/map-anything"
REVISION = "9d1db2dd728bd8a10e74b15d2eb646e1bf933791"
CHECKPOINT = "https://huggingface.co/facebook/map-anything-apache"
CHECKPOINT_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
DINO_REPOSITORY = "https://github.com/facebookresearch/dinov2"
DINO_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
UNICEPTION_WHEEL = "uniception-0.1.7-py3-none-any.whl"

ASSETS = {
    "source.zip": (f"https://codeload.github.com/facebookresearch/map-anything/zip/{REVISION}",
                   "07be8e33bb1da44b83a3200d6fdc738a0d997e48548036d513b8af1a27c36935"),
    "dinov2.zip": (f"https://codeload.github.com/facebookresearch/dinov2/zip/{DINO_REVISION}",
                   "04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48"),
    "config.json": (f"{CHECKPOINT}/resolve/{CHECKPOINT_REVISION}/config.json",
                    "65701d09d99ed37a21d295f0d138978b3d584ab3bccdbcb4a2853da212b676c5"),
    "model.safetensors": (f"{CHECKPOINT}/resolve/{CHECKPOINT_REVISION}/model.safetensors",
                          "fa06c0fdccefc5048e072c85935d5789b1e36b307f3859033c17f9dcb9fd5201"),
    UNICEPTION_WHEEL: ("https://files.pythonhosted.org/packages/2b/05/d5794951c6ecff3ece5e67ebe49917935dccfc3d7fd709afb481dc354dbe/"
                       + UNICEPTION_WHEEL,
                       "947bf25e33c64f50f72d815f8f71d85b531e6fa2259369b1d7558c1693029e61"),
}
SIZES = {"source.zip": 7_504_943, "dinov2.zip": 3_001_681, "config.json": 5_776,
         "model.safetensors": 4_914_062_480, UNICEPTION_WHEEL: 211_708}

TORCH_PACKAGES = ["torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0"]
RUNTIME_PACKAGES = ["numpy==2.2.6", "huggingface-hub==0.36.0", "hydra-core==1.3.2", "safetensors==0.6.2"]


def provenance():
    return {
        "method": "MapAnything",
        "publication": "3DV 2026",
        "repository": REPOSITORY,
        "tag": "v1.1.3",
        "revision": REVISION,
        "checkpoint_repository": CHECKPOINT,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "artifacts": artifact_sources(ASSETS),
        "encoder_repository": DINO_REPOSITORY,
        "encoder_revision": DINO_REVISION,
        "license": f"{REPOSITORY}/blob/{REVISION}/LICENSE",
        "checkpoint_license": "Apache-2.0",
    }


def verify_assets(directory):
    for name, (_, expected) in ASSETS.items():
        if not matches(Path(directory) / name, expected):
            raise ValueError(f"Download or verify MapAnything. The {name} artifact is missing or changed.")


def download_assets(directory, budget):
    download_verified(directory, budget, ASSETS, SIZES)


def unpack_sources(directory, work):
    with ZipFile(directory / "source.zip") as archive:
        archive.extractall(work)
    with ZipFile(directory / "dinov2.zip") as archive:
        archive.extractall(work)
    return work / f"map-anything-{REVISION}", work / f"dinov2-{DINO_REVISION}"


def runtime_python(directory):
    return directory / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install_runtime(directory, budget):
    directory = Path(directory).resolve()
    python = runtime_python(directory)
    log_path = directory / "runtime-install.log"

    def run(command, message):
        budget.checkpoint()
        budget.emit(phase="preparing", message=message)
        with log_path.open("ab") as log, subprocess.Popen(command, stdout=log, stderr=log) as process:
            try:
                while True:
                    try:
                        code = process.wait(timeout=5)
                        budget.checkpoint()
                        return code
                    except subprocess.TimeoutExpired:
                        budget.checkpoint()
                        budget.emit(phase="preparing", message=message)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    probe = [python, "-I", "-c",
             "from mapanything.models import MapAnything; from mapanything.utils.image import preprocess_inputs; "
             "import importlib.metadata as metadata, torch; "
             "assert metadata.version('mapanything') == '1.1.3' and metadata.version('uniception') == '0.1.7'; "
             "assert torch.__version__.split('+')[0] == '2.6.0' and torch.version.cuda is None"]
    if python.is_file() and run(probe, "Checking MapAnything CPU runtime") == 0:
        return
    pip = prepare_runtime(directory / "runtime", lambda command: run(command, "Preparing MapAnything runtime"))
    pip += ["--disable-pip-version-check", "install"]
    index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if run(pip + index + TORCH_PACKAGES, "Installing MapAnything CPU PyTorch"):
        raise RuntimeError(f"Could not install MapAnything CPU PyTorch. See {log_path}")
    with TemporaryDirectory(prefix="mapanything-source-", dir=directory) as work:
        source, _ = unpack_sources(directory, Path(work))
        if run(pip + TORCH_PACKAGES + RUNTIME_PACKAGES + [directory / UNICEPTION_WHEEL, source],
               "Installing MapAnything 1.1.3 and pinned model dependencies") or run(probe, "Checking MapAnything model"):
            raise RuntimeError(f"Could not load the pinned MapAnything model. See {log_path}")

"""Verified Meta SAM 2.1 source, checkpoint and Python runtime."""

import os
import subprocess
import sys
from runtime_environment import prepare_runtime
from artifact_download import download_verified

from mask_model_assets import artifact_sources, matches

MODEL_ID = "sam2.1-meta-tiny"
REPOSITORY = "https://github.com/facebookresearch/sam2"
SOURCE_REVISION = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
MODEL_REPOSITORY = "https://huggingface.co/facebook/sam2.1-hiera-tiny"
MODEL_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"
SOURCE = "sam2-source.zip"
CHECKPOINT = "sam2.1_hiera_tiny.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
ASSETS = {
    SOURCE: (f"https://codeload.github.com/facebookresearch/sam2/zip/{SOURCE_REVISION}",
             "fe93082a71a885a427894b1eab76341768781b6b58a298a0717e03862097d137"),
    CHECKPOINT: (f"{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/{CHECKPOINT}?download=true",
                 "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"),
}
SIZES = {SOURCE: 55_952_852, CHECKPOINT: 156_008_466}
TORCH = "2.6.0"
TORCHVISION = "0.21.0"


def provenance():
    return {"research_repository": REPOSITORY, "implementation_repository": REPOSITORY,
            "implementation_revision": SOURCE_REVISION, "artifact_repository": MODEL_REPOSITORY,
            "artifact_revision": MODEL_REVISION, "config": CONFIG, "format": "PyTorch",
            "artifacts": artifact_sources(ASSETS)}


def attach_source(directory):
    # Import the official package and Hydra configuration directly from the verified ZIP.
    sys.path.insert(0, str(source_path(directory)))


def source_path(directory):
    return directory / SOURCE / f"sam2-{SOURCE_REVISION}"


def verify_assets(directory):
    for name, (_, digest) in ASSETS.items():
        if not matches(directory / name, digest):
            raise ValueError(f"Reinstall Meta SAM 2.1: {name} differs from its pinned release")


def download_assets(output, budget):
    download_verified(output, budget, ASSETS, SIZES)


def install_runtime(output, budget):
    executable = output / "runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    log_path = output / "runtime-install.log"

    def run(command, message):
        budget.checkpoint()
        budget.emit(phase="preparing", message=message)
        with log_path.open("ab") as log, subprocess.Popen(command, stdout=log, stderr=log) as process:
            try:
                while True:
                    try:
                        status = process.wait(timeout=5)
                        budget.checkpoint()
                        return status == 0
                    except subprocess.TimeoutExpired:
                        budget.checkpoint()
                        budget.emit(phase="preparing", message=message)
            finally:
                if process.poll() is None:
                    process.kill()

    probe = (
        "import sys, cv2, torch, torchvision, iopath; "
        f"assert torch.__version__.split('+')[0] == '{TORCH}'; "
        f"assert torchvision.__version__.split('+')[0] == '{TORCHVISION}'; "
        "sys.path.insert(0, sys.argv[1]); "
        "from sam2.build_sam import build_sam2; from sam2.sam2_image_predictor import SAM2ImagePredictor; "
        "torch.set_num_threads(2); build_sam2(sys.argv[2], sys.argv[3], device='cpu')"
    )
    check = [executable, "-I", "-c", probe, source_path(output), CONFIG, output / CHECKPOINT]
    if executable.is_file() and run(check, "Checking Meta SAM 2.1 runtime"):
        return
    pip = prepare_runtime(output / "runtime", lambda command:
        0 if run(command, "Preparing the SAM 2.1 Python runtime") else 1)
    pip += ["--disable-pip-version-check", "install"]
    torch_index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if not run(pip + torch_index + [f"torch=={TORCH}", f"torchvision=={TORCHVISION}"], "Installing PyTorch CPU"):
        raise RuntimeError(f"Could not install PyTorch CPU for Meta SAM 2.1. See {log_path}")
    dependencies = ["hydra-core==1.3.2", "iopath==0.1.10", "numpy==2.2.6", "opencv-python-headless==4.11.0.86"]
    if not run(pip + dependencies, "Installing SAM 2.1 Python dependencies") or not run(check, "Checking Meta SAM 2.1 runtime"):
        raise RuntimeError(f"Could not initialize Meta SAM 2.1. See {log_path}")

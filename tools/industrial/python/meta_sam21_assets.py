"""Verified Meta SAM 2.1 source, checkpoint and Python runtime."""

import hashlib
import os
import ssl
import subprocess
import sys
from urllib.request import Request, urlopen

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
    import certifi

    context = ssl.create_default_context(cafile=certifi.where())
    for name, (url, expected_digest) in ASSETS.items():
        destination = output / name
        budget.checkpoint()
        if matches(destination, expected_digest):
            continue
        size = SIZES[name]
        budget.check(size)
        received = 0
        digest = hashlib.sha256()
        partial = destination.with_suffix(destination.suffix + ".part")
        try:
            request = Request(url, headers={"Accept-Encoding": "identity", "User-Agent": "PerceptionStudio/1"})
            with urlopen(request, context=context, timeout=30) as response, partial.open("wb") as file:
                length = response.headers.get("Content-Length")
                if response.status != 200 or (length and int(length) != size):
                    raise ValueError(f"Unexpected response for {name}")
                while received < size:
                    budget.checkpoint()
                    chunk = response.read(min(1_048_576, size - received))
                    if not chunk:
                        break
                    received += len(chunk)
                    file.write(chunk)
                    digest.update(chunk)
                    budget.emit(phase="downloading", current_file=name, pending_received=received,
                                message=f"Downloading {name}")
            if received != size or digest.hexdigest() != expected_digest:
                raise ValueError(f"{name} does not match the official artifact")
            budget.checkpoint()
            partial.replace(destination)
        finally:
            if received:
                budget.record(url, 0, size, received, {"kind": "model_artifact", "file": name})
            partial.unlink(missing_ok=True)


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
    if not run([sys.executable, "-m", "venv", output / "runtime"], "Preparing the SAM 2.1 Python runtime"):
        raise RuntimeError(f"Could not create the Meta SAM 2.1 environment. See {log_path}")
    pip = [executable, "-I", "-m", "pip", "--disable-pip-version-check", "install"]
    torch_index = [] if sys.platform == "darwin" else ["--index-url", "https://download.pytorch.org/whl/cpu"]
    if not run(pip + torch_index + [f"torch=={TORCH}", f"torchvision=={TORCHVISION}"], "Installing PyTorch CPU"):
        raise RuntimeError(f"Could not install PyTorch CPU for Meta SAM 2.1. See {log_path}")
    dependencies = ["hydra-core==1.3.2", "iopath==0.1.10", "numpy==2.2.6", "opencv-python-headless==4.11.0.86"]
    if not run(pip + dependencies, "Installing SAM 2.1 Python dependencies") or not run(check, "Checking Meta SAM 2.1 runtime"):
        raise RuntimeError(f"Could not initialize Meta SAM 2.1. See {log_path}")

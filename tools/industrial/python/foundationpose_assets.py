"""Pinned runtime and model files for the FoundationPose research comparison."""

import os
import subprocess
import sys

from mask_model_assets import artifact_sources, matches

VERSION = "0.1.8"
REVISION = "7f3c15896eeed50a3f024260543525c6f1d036f4"
REPOSITORY = "https://huggingface.co/SpatialHub/foundationpose"
RESEARCH = "https://github.com/NVlabs/FoundationPose"
IMPLEMENTATION = "https://github.com/spatialhub-ai/spatialhub"
LICENSE = f"{RESEARCH}/blob/main/LICENSE"
ASSETS = {
    name: (f"{REPOSITORY}/resolve/{REVISION}/{name}", digest)
    for name, digest in (
        ("refine_net.onnx", "94e2468592f1b326cb09d7e3bee45aea15364827d292ee7348c666c383844bcb"),
        ("score_net.onnx", "504527300497e23eecffb28a1c55afef9b3022def068a7a646475556a1a74189"),
    )
}


def provenance():
    return {"research_repository": RESEARCH, "implementation_repository": IMPLEMENTATION,
            "implementation_package": "spatialhub", "implementation_version": VERSION,
            "artifact_repository": REPOSITORY, "artifact_revision": REVISION,
            "format": "ONNX", "artifacts": artifact_sources(ASSETS)}


def verify_assets(directory):
    for name, (_, digest) in ASSETS.items():
        if not matches(directory / name, digest):
            raise ValueError(f"Reinstall FoundationPose: {name} differs from its pinned artifact")


def install_runtime(output, budget):
    runtime = output / "runtime"
    executable = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    worker = output / "runtime-install.log"

    def run(command, message):
        budget.checkpoint()
        budget.emit(phase="preparing", message=message)
        with worker.open("ab") as log, subprocess.Popen(command, stdout=log, stderr=log) as proc:
            try:
                while True:
                    try:
                        code = proc.wait(timeout=5)
                        budget.checkpoint()
                        return code
                    except subprocess.TimeoutExpired:
                        budget.checkpoint()
                        budget.emit(phase="preparing", message=message)
            finally:
                if proc.poll() is None:
                    proc.kill()

    probe = (
        "import importlib.metadata as m, sys, moderngl; "
        "from spatialhub.models.foundationpose import FoundationPose; "
        f"assert m.version('spatialhub') == '{VERSION}'; "
        "opts = {'backend': 'egl'} if sys.platform.startswith('linux') else {}; "
        "moderngl.create_standalone_context(require=330, **opts).release()"
    )
    if executable.is_file() and run([executable, "-c", probe], "Checking FoundationPose runtime") == 0:
        return
    if run([sys.executable, "-m", "venv", runtime], "Preparing FoundationPose runtime"):
        raise RuntimeError(f"Could not create the FoundationPose runtime. See {worker}")
    if run([executable, "-m", "pip", "--disable-pip-version-check", "install", f"spatialhub[cpu,render]=={VERSION}"],
           "Installing FoundationPose CPU runtime from PyPI"):
        raise RuntimeError(f"Could not install the FoundationPose runtime. See {worker}")
    if run([executable, "-c", probe], "Checking FoundationPose runtime"):
        raise RuntimeError(f"FoundationPose could not initialize OpenGL or its Python runtime. See {worker}")

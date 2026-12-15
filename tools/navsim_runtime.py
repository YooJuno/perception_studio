"""Install the authors' NAVSIM dependencies outside Studio and check supported runtimes."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv

TOOLS = Path(__file__).resolve().parent
REQUIREMENTS = TOOLS / "requirements/navsim-cpu.txt"
NUPLAN = "ce3c323af01c0d7ec5672f7832ef53f9c679aab0"
UV = "0.9.26"
BIN = "Scripts" if os.name == "nt" else "bin"
EXE = ".exe" if os.name == "nt" else ""


def interpreter(root):
    paths = [root / BIN / ("python" + EXE)]
    if os.name == "nt":
        paths.append(root / "python.exe")
    return next((p for p in paths if p.is_file()), paths[0])


def command(*args, capture=False, env=None):
    process = subprocess.Popen([str(a) for a in args], env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE if capture else None, text=True)
    try:
        output, _ = process.communicate()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    if process.returncode:
        raise RuntimeError(f"{Path(args[0]).name} exited with status {process.returncode}")
    return output.strip() if capture else None


def probe(python, cuda=False):
    if not python.is_file():
        raise ValueError("Select a Python 3.9 environment or prepare the built-in CPU runtime.")
    script = """import sys, os, json
sys.path.insert(0, sys.argv[1])
os.environ['NUPLAN_MAPS_ROOT'] = sys.argv[2]
import torch, pytorch_lightning, nuplan, torchvision
from navsim.planning.script.run_training import build_datasets
from navsim.visualization.bev import add_configured_bev_on_ax
import importlib.metadata as md
print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, lightning=pytorch_lightning.__version__,
                      nuplan=md.version('nuplan-devkit'), cuda=torch.cuda.is_available())))
"""
    raw = command(python, "-IB", "-c", script, TOOLS.parent / "modules/navsim", TOOLS, capture=True)
    versions = json.loads(raw.splitlines()[-1])
    if not (versions["python"].startswith("3.9.") and versions["torch"].split("+")[0] == "2.0.1"
            and versions["lightning"] == "2.2.1" and versions["nuplan"] == "1.2.0"):
        raise ValueError("Choose Python 3.9 with torch 2.0.1, Lightning 2.2.1 and nuPlan 1.2.0.")
    if cuda and not versions["cuda"]:
        raise ValueError("CUDA unavailable in this environment. Choose CPU or select a CUDA environment.")
    return versions


def check_nuplan(repo):
    if (command("git", "-C", repo, "rev-parse", "HEAD", capture=True) != NUPLAN or
            command("git", "-C", repo, "status", "--porcelain", "--untracked-files=no", capture=True)):
        raise ValueError("The installed nuPlan source differs from the pinned revision.")


def install(cache):
    # Native macOS and Linux arm64 wheels omit the +cpu suffix used on Linux x86-64.
    setup, runtime, repo = cache / "setup", cache / "runtime", cache / "nuplan"
    uv = setup / BIN / ("uv" + EXE)
    if not interpreter(setup).is_file():
        venv.create(setup, with_pip=True)
    if not uv.is_file() or command(uv, "--version", capture=True).split()[1] != UV:
        command(interpreter(setup), "-Im", "pip", "install", "--disable-pip-version-check",
                "--no-cache-dir", "--only-binary=:all:", "uv==" + UV)
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(cache / "python"), UV_NATIVE_TLS="true",
               UV_NO_CACHE="1", UV_NO_PROGRESS="1", RUST_LOG="error")
    python = interpreter(runtime)
    if not python.is_file():
        command(uv, "venv", "--managed-python", "--python", "3.9.25", runtime, env=env)
    if not repo.exists():
        with TemporaryDirectory(dir=cache) as stage:
            source = Path(stage) / "nuplan"
            command("git", "clone", "--filter=blob:none", "--no-checkout",
                    "https://github.com/motional/nuplan-devkit", source)
            command("git", "-C", source, "checkout", "--detach", NUPLAN)
            check_nuplan(source)
            source.rename(repo)
    check_nuplan(repo)
    requirements = [line for line in REQUIREMENTS.read_text().splitlines() if not line.startswith("nuplan-devkit ")]
    options = [uv, "pip", "install", "--python", python, "--no-deps"]
    if sys.platform == "darwin" or platform.machine().lower() in ("arm64", "aarch64"):
        requirements = [line.removesuffix("+cpu") for line in requirements]
    else:
        cpu_wheels = [line for line in requirements if line.endswith("+cpu")]
        requirements = [line for line in requirements if line not in cpu_wheels]
        command(*options, "--index-url", "https://download.pytorch.org/whl/cpu", *cpu_wheels, env=env)
    with TemporaryDirectory(dir=cache) as stage:
        path = Path(stage) / "requirements.txt"
        path.write_text("\n".join(requirements + ["wheel==0.45.1"]) + "\n")
        command(*options, "-r", path, env=env)
    # The devkit's documentation tree conflicts with wheel builds on case-insensitive volumes.
    command(*options, "--no-build-isolation", "-e", repo, env=env)
    return python

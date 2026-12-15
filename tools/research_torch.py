"""Install a CPU PyTorch environment for one research adapter."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile
import venv

if __package__:
    from .nuscenes_download import install_lock
    from .processing_queue import read_json, write_json
else:
    from nuscenes_download import install_lock
    from processing_queue import read_json, write_json


def cpu_environment(cache, revision, requirements, preflight, *, no_deps=()):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "runtime.json"
    with install_lock(cache / ".runtime.lock"):
        if manifest.is_file():
            entry = read_json(manifest)
            relative = Path(entry["python"])
            if (not relative.is_absolute() and ".." not in relative.parts and entry["revision"] == revision
                    and (cache / relative).is_file()):
                return cache / relative
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise ValueError("This research runtime needs Python 3.10–3.12")
        folder = Path(tempfile.mkdtemp(prefix="cpu-", dir=cache))
        try:
            venv.EnvBuilder(with_pip=True).create(folder)
            python = folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            cli = [str(python), "-m", "pip", "install", "--no-input", "--no-cache-dir"]
            try:
                reuse = version("torch").split("+")[0] == "2.6.0" and version("torchvision").split("+")[0] == "0.21.0"
            except PackageNotFoundError:
                reuse = False
            if reuse:
                target = subprocess.check_output([python, "-c", "import site; print(site.getsitepackages()[0])"], text=True).strip()
                (Path(target) / "studio-pytorch.pth").write_text("\n".join(site.getsitepackages()) + "\n", encoding="utf-8")
            else:
                index = ["--index-url", "https://download.pytorch.org/whl/cpu"] if sys.platform != "darwin" else []
                subprocess.run([*cli, *index, "torch==2.6.0", "torchvision==0.21.0"], check=True)
            print("Preparing the separate CPU research runtime", flush=True)
            subprocess.run([*cli, *requirements], check=True)
            if no_deps:
                subprocess.run([*cli, "--no-deps", *no_deps], check=True)
            subprocess.run([python, "-c", preflight], check=True)
            write_json(manifest, {"schema_version": 1, "revision": revision, "python": python.relative_to(cache).as_posix()})
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return python

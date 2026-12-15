"""Install the original Waymax code and its isolated runtime."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import venv

if __package__:
    from .nuscenes_download import install_lock
    from .processing_queue import digest, read_json, write_json
else:
    from nuscenes_download import install_lock
    from processing_queue import digest, read_json, write_json

REVISION = "a64dfec9be8576b60d9cecc94f406d9812d4a7d0"
FIXTURE = "waymax/dataloader/testdata/tfrecord_with_routes"
FIXTURE_SHA256 = "aba63d14b00d133803db04f49a3263447beafd8ca3010ea535ca7dfff0635ba5"
REPOSITORY = "https://github.com/waymo-research/waymax.git"
DEPENDENCIES = ("jax==0.5.3", "jaxlib==0.5.3", "tensorflow==2.19.1", "chex==0.1.89", "flax==0.10.4", "numpy==2.1.3")


def runtime_manifest(cache):
    ready = cache / "runtime.json"
    if not ready.is_file():
        return None
    try:
        metadata = read_json(ready)
        if (metadata.get("type"), metadata.get("schema_version"), metadata.get("revision")) != ("WaymaxRuntime", 1, REVISION):
            return None
        python, source = (Path(metadata[name]) for name in ("python", "upstream"))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    if any(path.is_absolute() or ".." in path.parts for path in (python, source)):
        return None
    if not (cache / python).is_file() or not (cache / source / FIXTURE).is_file():
        return None
    return metadata


def run(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with install_lock(cache / ".waymax-install.lock"):
        if (metadata := runtime_manifest(cache)) is not None:
            return metadata
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise ValueError("Use Python 3.10, 3.11 or 3.12 for the isolated Waymax runtime")
        root = Path(tempfile.mkdtemp(prefix="original-", dir=cache))
        try:
            source = root / "waymax"
            print("Downloading the original Waymax source", flush=True)
            run("git", "init", "-q", source)
            run("git", "fetch", "-q", "--depth=1", REPOSITORY, REVISION, cwd=source)
            run("git", "checkout", "-q", "--detach", "FETCH_HEAD", cwd=source)
            if digest(source / FIXTURE) != FIXTURE_SHA256:
                raise ValueError("The official Waymax example failed verification")
            environment = root / "python"
            print("Installing the isolated Python runtime", flush=True)
            venv.EnvBuilder(with_pip=True).create(environment)
            binary = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            run(binary, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", source, *DEPENDENCIES)
            run(binary, "-c", "import jax, tensorflow; from waymax import env; print('Waymax ready · ' + jax.default_backend())")
            metadata = {"type": "WaymaxRuntime", "schema_version": 1, "revision": REVISION,
                        "python": binary.relative_to(cache).as_posix(), "upstream": source.relative_to(cache).as_posix()}
            write_json(cache / "runtime.json", metadata)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()

    def cancel(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        prepare(args.cache.resolve())
    except KeyboardInterrupt:
        parser.exit(130, "Waymax setup stopped.\n")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Waymax setup: {error}\n")


if __name__ == "__main__":
    main()

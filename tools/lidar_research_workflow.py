"""Prepare or run the pinned authors' LiDAR methods from Studio Mapping."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "industrial/python"))
sys.path.insert(0, str(TOOLS.parent / "modules/vision/python"))

from artifact_download import download_verified
from fetch_examples import Budget
from runtime_environment import prepare_runtime

if __package__:
    from .nuscenes_download import install_lock
else:
    from nuscenes_download import install_lock

KISS_WHEEL = "kiss_matcher-1.0.2-cp312-cp312-manylinux_2_28_x86_64.whl"
MAP_WHEEL = "map_closures-2.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
ICP_WHEEL = "kiss_icp-1.3.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
PYPI = "https://files.pythonhosted.org/packages/"
WHEELS = {
    KISS_WHEEL: (PYPI + "95/fe/c543075b33f18be6b592dfc5e8624a498c75ac6d464819d34e2be962b8de/" + KISS_WHEEL,
                 "b64bdff7cf4825583538321d0fc972221c703113396405f7a85c02d4687c7b30", 1_608_409),
    MAP_WHEEL: (PYPI + "fc/0e/e07af4fa2ebe1b79907c7a187f7d0710712e9abfdbe76a348a1a087d31c4/" + MAP_WHEEL,
                "2bc4a6dd3ab2474c9df186217759a746249f02cfac51791f137638ff547d6b37", 57_014_891),
    ICP_WHEEL: (PYPI + "88/f0/d8c198f849ff524df939de9ff2e846f47be3d75428f3df8cf8ac2598681c/" + ICP_WHEEL,
                "762d319c26870af2ba190edf61e22390244305b27ba958fdb3b84a73a9916a5b", 461_672),
}
METHODS = {"kiss-matcher": (KISS_WHEEL,), "map-closures": (MAP_WHEEL, ICP_WHEEL)}
REPORT_TYPES = {"kiss-matcher": "KissMatcherAlignment", "map-closures": "MapClosuresResearch"}
MAP_DEPENDENCIES = [
    "numpy==2.2.6", "scipy==1.17.1", "pydantic==2.13.5", "pydantic-settings==2.14.2",
    "typer==0.25.1", "tqdm==4.70.1", "natsort==8.4.0", "pyquaternion==0.9.9",
    "opencv-python-headless==4.10.0.84", "matplotlib==3.11.2", "PyYAML==6.0.4", "certifi==2026.11.20",
]


def status(message):
    print(message, flush=True)


def verify_platform():
    if sys.implementation.cache_tag != "cpython-312" or sys.platform != "linux" or platform.machine() != "x86_64":
        raise ValueError("The original LiDAR release wheels require CPython 3.12 on Linux x86-64")


def wheel_sources(method):
    return {name: {"url": WHEELS[name][0], "sha256": WHEELS[name][1], "bytes": WHEELS[name][2]}
            for name in METHODS[method]}


def verify_wheels(method, directory):
    for name in METHODS[method]:
        path = directory / name
        if not path.is_file() or path.stat().st_size != WHEELS[name][2]:
            raise ValueError(f"The official release wheel is missing or changed: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != WHEELS[name][1]:
                raise ValueError(f"The official release wheel differs from its published SHA-256: {name}")


def run_process(command, *, capture=False):
    with subprocess.Popen([str(value) for value in command], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE if capture else None, text=capture) as process:
        try:
            output, _ = process.communicate()
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            raise
        if process.returncode:
            raise RuntimeError(f"{Path(command[0]).name} exited with status {process.returncode}")
        return output


def method_python(method, directory):
    if method == "map-closures":
        return directory / "runtime/bin/python"
    return Path(sys.executable)


def check_runtime(method, directory):
    python = method_python(method, directory)
    probe = ("import json, platform, sys, cv2, numpy\nfrom importlib.metadata import version\n"
             "from pathlib import Path\nsys.path.insert(0, sys.argv[1])\n"
             "metadata = {'python': platform.python_version(), 'numpy': numpy.__version__, 'opencv': cv2.__version__}\n")
    if method == "map-closures":
        probe += ("from mapclosures_research import original_runtime\n"
                  "with original_runtime(Path(sys.argv[2]), Path(sys.argv[3])):\n"
                  "    metadata.update({name: version(name) for name in "
                  "('map-closures', 'kiss-icp', 'scipy', 'pydantic', 'pydantic-settings', 'tqdm', 'matplotlib', 'PyYAML', 'certifi')})\n")
    else:
        probe += ("from kiss_matcher_alignment import original_runtime\n"
                  "with original_runtime(Path(sys.argv[2])) as runtime:\n"
                  "    metadata['kiss-matcher'] = runtime.__version__\n")
    probe += "print(json.dumps(metadata))"
    output = run_process([python, "-I", "-c", probe, TOOLS, *(directory / wheel for wheel in METHODS[method])], capture=True)
    return json.loads(output.splitlines()[-1])


def install_map_runtime(directory):
    def run(command):
        try:
            run_process(command)
            return 0
        except RuntimeError:
            return 1

    pip = prepare_runtime(directory / "runtime", run)
    run_process(pip + ["--disable-pip-version-check", "install", "--only-binary", ":all:",
                       *MAP_DEPENDENCIES, directory / MAP_WHEEL, directory / ICP_WHEEL])


def prepare(method, cache):
    verify_platform()
    directory = cache.resolve() / method
    directory.mkdir(parents=True, exist_ok=True)
    with install_lock(directory / ".prepare.lock"):
        metadata = directory / "SOURCE.json"
        metadata.unlink(missing_ok=True)
        status("Verifying the official LiDAR release files")
        assets = wheel_sources(method)
        announced = -1

        def progress(event):
            nonlocal announced
            chunk = event["bytes_done"] // (8 * 1024 * 1024)
            if chunk != announced:
                announced = chunk
                status(f"{event['message']} · {event['bytes_done'] / 1024**2:.1f} MiB")

        budget = Budget(directory / "download-ledger.json", sum(row["bytes"] for row in assets.values()),
                        dataset_id=method, progress=progress)
        download_verified(directory, budget, {name: (row["url"], row["sha256"]) for name, row in assets.items()},
                          {name: row["bytes"] for name, row in assets.items()})
        if method == "map-closures":
            status("Preparing the isolated MapClosures and KISS-ICP runtime")
            if method_python(method, directory).is_file():
                try:
                    runtime = check_runtime(method, directory)
                except (OSError, RuntimeError, ValueError):
                    install_map_runtime(directory)
                    runtime = check_runtime(method, directory)
            else:
                install_map_runtime(directory)
                runtime = check_runtime(method, directory)
        else:
            status("Checking the original KISS-Matcher extension")
            runtime = check_runtime(method, directory)
        source = {"schema_version": 1, "method": method, "complete": True, "artifacts": assets, "runtime": runtime}
        with TemporaryDirectory(prefix=".source-", dir=directory) as stage:
            pending = Path(stage) / metadata.name
            pending.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
            pending.replace(metadata)
    return metadata


def run(method, cache, recording, scene, anchor, query, output):
    verify_platform()
    if not scene.strip():
        raise ValueError("Choose one scene in the prepared recording")
    if method == "kiss-matcher" and (not anchor or not query or anchor == query):
        raise ValueError("Choose two different prepared frame tokens for KISS-Matcher")
    if method == "map-closures" and (anchor is not None or query is not None):
        raise ValueError("MapClosures processes the selected scene; omit frame tokens")
    directory = cache.resolve() / method
    metadata = directory / "SOURCE.json"
    if not metadata.is_file():
        raise ValueError(f"Install {method} from Studio Mapping before running it")
    source = json.loads(metadata.read_text(encoding="utf-8"))
    if (source.get("schema_version"), source.get("complete"), source.get("method"), source.get("artifacts")) != (
            1, True, method, wheel_sources(method)):
        raise ValueError(f"Install or verify the official {method} release")
    verify_wheels(method, directory)

    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    recording = recording.resolve(strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    python = method_python(method, directory)
    with TemporaryDirectory(prefix=".lidar-research-", dir=output.parent) as stage:
        result = Path(stage) / "result"
        if method == "kiss-matcher":
            status("Registering two scans with the original KISS-Matcher")
            command = [TOOLS / "kiss_matcher_alignment.py", recording, "--anchor-frame", anchor,
                       "--query-frame", query, "--anchor-scene", scene, "--query-scene", scene,
                       "--wheel", directory / KISS_WHEEL, "--output", result / "report.json"]
        else:
            status("Building local maps and retrieving closures with the original MapClosures")
            command = [TOOLS / "mapclosures_research.py", recording, "--scene", scene,
                       "--wheel", directory / MAP_WHEEL, "--odometry-wheel", directory / ICP_WHEEL,
                       "--output", result]
        log = run_process([python, "-E", "-s", "-u", *command], capture=True)
        report = result / "report.json"
        if not report.is_file():
            raise ValueError("The upstream workflow returned without a report")
        document = json.loads(report.read_text(encoding="utf-8"))
        if (document.get("type"), document.get("schema_version"), document.get("dataset_only")) != (
                REPORT_TYPES[method], 1, True):
            raise ValueError("The upstream workflow returned an unexpected report type")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Choose a new output directory: {output}")
        result.rename(output)
    if log.strip():
        status("Verified the original pipeline report and saved its output")
    return output / "report.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    run_parser = commands.add_parser("run")
    for command in (prepare_parser, run_parser):
        command.add_argument("--method", choices=METHODS, required=True)
        command.add_argument("--cache", type=Path, required=True)
    run_parser.add_argument("--recording", type=Path, required=True)
    run_parser.add_argument("--scene", required=True)
    run_parser.add_argument("--anchor-frame")
    run_parser.add_argument("--query-frame")
    run_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def cancel(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.command == "prepare":
            print(json.dumps({"source": str(prepare(args.method, args.cache))}), flush=True)
        else:
            report = run(args.method, args.cache, args.recording, args.scene, args.anchor_frame, args.query_frame, args.output)
            print(json.dumps({"report": str(report)}), flush=True)
    except KeyboardInterrupt:
        parser.exit(130, "LiDAR research workflow cancelled.\n")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"LiDAR research workflow: {error}\n")


if __name__ == "__main__":
    main()

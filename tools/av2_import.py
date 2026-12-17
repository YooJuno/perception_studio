"""Prepare an original Argoverse 2 Sensor recording in a dedicated runtime."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory

from industrial.python.runtime_environment import prepare_runtime, watch_parent
from nuscenes_download import install_lock


SDK = "0.3.6"


def runtime(directory, *, maps=False):
    directory.parent.mkdir(parents=True,exist_ok=True)
    binary = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    with install_lock(directory.parent / ".install.lock",wait=True):
        if (directory/binary).is_file():
            if maps:
                install_map_dependencies(directory,directory/binary)
            return directory / binary
        with TemporaryDirectory(prefix=".av2-runtime-",dir=directory.parent) as temporary:
            staged = Path(temporary) / "environment"
            print("Preparing the Argoverse 2 SDK…",flush=True)
            installer = prepare_runtime(staged,lambda command: subprocess.run(command).returncode)
            pip = [*installer,"--disable-pip-version-check","install","--no-input","--only-binary=:all:"]
            subprocess.run([*pip,"--no-deps",f"av2=={SDK}"],check=True)
            # The replay uses the original geometry, file I/O and synchronization modules.
            subprocess.run([*pip,"numpy==2.2.6","pandas==2.3.3","scipy==1.15.3","pyarrow==20.0.0",
                            "opencv-python-headless==4.12.0.88","universal-pathlib==0.3.11","PyYAML",
                            "certifi"],check=True)
            subprocess.run([staged/binary,"-c","from av2.utils.io import read_feather; "
                            "from av2.geometry.camera.pinhole_camera import PinholeCamera; "
                            "from av2.utils.synchronization_database import SynchronizationDB"],check=True)
            if maps:
                install_map_dependencies(staged,staged/binary)
            staged.rename(directory)
    return directory / binary


def install_map_dependencies(directory, python):
    marker = directory / "map-runtime"
    if marker.is_file():
        return
    print("Preparing the original Argoverse 2 map runtime…",flush=True)
    pip = [python,"-m","pip"]
    if subprocess.run([*pip,"--version"],capture_output=True).returncode:
        pip = [sys.executable,"-m","pip","--python",python]
    subprocess.run([*pip,"--disable-pip-version-check","install","--no-input","--only-binary=:all:",
                    "Pillow==11.3.0","matplotlib==3.10.3"],check=True)
    subprocess.run([python,"-c","from av2.map.map_api import ArgoverseStaticMap"],check=True)
    marker.touch()


def load_selected(home, scene, output, limit):
    from av2_recording import prepare
    from av2_sensor_download import download_log

    folder = home / "argoverse2"
    root,times,upstream = download_log(folder,scene,limit)
    report = prepare(root,times,folder/"recordings",upstream)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise ValueError("The AV2 job report already exists")
    with TemporaryDirectory(prefix=".av2-report-",dir=output.parent) as temporary:
        stage = Path(temporary)
        (stage/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        stage.rename(output)
    print(str(output/"report.json"),flush=True)


def cancelled(signum, _):
    raise SystemExit(128+signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("--scene",required=True,help="Example name or AV2 Sensor validation log UUID")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--worker",action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,cancelled)
    try:
        if args.limit is not None and args.limit < 1:
            raise ValueError("The AV2 frame limit must be positive")
        if args.worker:
            watch_parent()
            load_selected(args.home,args.scene,args.output,args.limit)
        else:
            python = runtime(args.home/"argoverse2"/"runtime"/f"sdk-{SDK}")
            process = subprocess.run([python,"-u",Path(__file__).resolve(),*sys.argv[1:],"--worker"])
            return process.returncode
    except (ImportError,OSError,ValueError,KeyError,subprocess.CalledProcessError) as problem:
        parser.exit(1,f"Argoverse 2 Sensor: {problem}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

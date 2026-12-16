"""Run selected LiDAR odometry methods and compare them with recorded poses."""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory

from industrial.python.runtime_environment import prepare_runtime
from mapping_evaluation import evo_commands
from nuscenes_download import cancel, install_lock
from processing_queue import digest
from recorded_odometry import METHODS, compare_prepared


def evo_runtime(root):
    try:
        evo_commands(None)
        return None
    except ValueError:
        pass
    root.mkdir(parents=True,exist_ok=True)
    scripts = "Scripts" if os.name == "nt" else "bin"
    target = root/"evo-1.38.3"
    with install_lock(root/".lock",wait=True):
        if (target/"installed").is_file():
            evo_commands(target/scripts)
            return target/scripts
        print("Preparing the original evo evaluator…",flush=True)
        pip = prepare_runtime(target,lambda command: subprocess.run(command).returncode)
        subprocess.run([*pip,"--disable-pip-version-check","install","--no-input","--only-binary=:all:",
                        "evo==1.38.3"],check=True)
        evo_commands(target/scripts)
        (target/"installed").touch()
    return target/scripts


def run(manifest, output, runner, scene, distance, methods, runtime):
    if len(set(methods)) != len(methods):
        raise ValueError("Select distinct LiDAR odometry methods")
    if not math.isfinite(distance) or distance <= 0.:
        raise ValueError("RPE distance must be positive and finite")
    source_hash = digest(manifest)
    output.parent.mkdir(parents=True,exist_ok=True)
    evo = evo_runtime(runtime)
    with TemporaryDirectory(prefix=".odometry-compare-",dir=output.parent) as temporary:
        stage = Path(temporary)
        report = compare_prepared(manifest,stage,output,runner,"Odometry comparison",methods,
                                  scene=scene,distance_m=distance,evo_bin=evo)
        if digest(manifest) != source_hash:
            raise ValueError("The recording changed during the comparison")
        report["recording_sha256"] = source_hash
        (stage/"evaluation"/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError("The odometry report folder already exists")
        stage.rename(output)
    return output/"evaluation"/"summary.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--scene",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--runner",type=Path,required=True)
    parser.add_argument("--runtime",type=Path,required=True)
    parser.add_argument("--rpe-distance-m",type=float,default=5.)
    parser.add_argument("--method",action="append",choices=(*METHODS,"KISS-ICP"),required=True)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,cancel)
    try:
        print(run(args.manifest,args.output,args.runner,args.scene,args.rpe_distance_m,args.method,args.runtime))
    except (OSError,ValueError,KeyError,RuntimeError,subprocess.CalledProcessError) as problem:
        parser.exit(1,f"LiDAR odometry comparison: {problem}\n")

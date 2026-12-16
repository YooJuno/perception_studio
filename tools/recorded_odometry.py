"""Run the existing LiDAR mapper and score its trajectories on common scans."""

import json
from subprocess import run
from time import monotonic

if __package__:
    from .mapping_evaluation import evaluate
else:
    from mapping_evaluation import evaluate


METHODS = ("ICP", "GICP", "NDT")


def compare_prepared(manifest, staging, output, runner, display, methods=METHODS, *,
                     scene=None, distance_m=5., evo_bin=None):
    maps = staging / "maps"
    trajectories, seconds, failures = {}, {}, {}
    for number, method in enumerate(methods,1):
        print(f"{display} {number}/{len(methods)} {method}",flush=True)
        start = monotonic()
        command = [runner,"lidar","--map-session",manifest,"--output",maps,"--method",method]
        if scene is not None:
            command.extend(("--scene",scene))
        result = run(command,capture_output=True,text=True)
        seconds[method] = monotonic()-start
        paths = list(maps.glob(f"Mapping-{method}-*/trajectory.csv"))
        if result.returncode != 0 or len(paths) != 1:
            failures[method] = result.stderr.strip() or f"{method} did not export a trajectory"
        else:
            trajectories[method] = paths[0]
    if not trajectories:
        raise ValueError("No LiDAR trajectory was exported. " + " | ".join(failures.values()))
    print(f"{display} scoring",flush=True)
    summary = evaluate(manifest,staging / "evaluation",
                       [f"{method}={path}" for method,path in trajectories.items()],
                       scene=scene,distance=distance_m,evo_bin=evo_bin)
    report = json.loads(summary.read_bytes())
    for method, model in report["models"].items():
        model["trajectory_csv"] = str(output / trajectories[method].relative_to(staging))
    summary.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report | {"mapping_seconds":seconds,"failures":failures}

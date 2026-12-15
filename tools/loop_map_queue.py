"""Refresh 3D map comparisons from saved pose graphs and their source scans."""

import argparse
import json
from pathlib import Path
import signal
import subprocess

if __package__:
    from .processing_queue import digest, process_step, queue_run, read_json, run_process, stable_hash
else:
    from processing_queue import digest, process_step, queue_run, read_json, run_process, stable_hash

STAGE = "loop_maps"
COMPARISON = Path("maps-1/comparison.json")


def graph_directory(path):
    path = Path(path).resolve(strict=True)
    if path.is_file() and path.name == "summary.json":
        path = path.parent
    if not path.is_dir() or not (path / "summary.json").is_file():
        raise ValueError("Choose a pose graph summary.json")
    return path


class LoopMapProcessor:
    def __init__(self, graphs, voxel, runner):
        if not .2 <= voxel <= 2.:
            raise ValueError("Use a voxel size between 0.20 and 2 m")
        self.graphs = list(dict.fromkeys(graph_directory(graph) for graph in graphs))
        if not self.graphs:
            raise ValueError("Select at least one pose graph")
        self.voxel = voxel
        self.runner = Path(runner).resolve(strict=True)

    def request(self):
        return {"graphs": [str(graph) for graph in self.graphs], "voxel_m": self.voxel}

    def jobs(self):
        return [{"graph": str(graph), "stage": STAGE, "name": "3D map comparison", "status": "pending"}
                for graph in self.graphs]

    def snapshot(self, graph):
        summary = graph / "summary.json"
        graph_hash = digest(summary)
        report = read_json(summary)
        if report.get("review") and report.get("review_sha256"):
            approval = Path(report["review"])
            if approval.is_file() and digest(approval) != report["review_sha256"]:
                raise ValueError(f"{graph}: loop approvals changed. Optimize poses again before updating the map.")
        listed = subprocess.run([str(self.runner), "lidar", "--loop-map-inputs", str(graph)],
                                capture_output=True, text=True, timeout=90)
        if listed.returncode:
            raise ValueError(listed.stderr.strip() or f"Could not resolve source scans for {graph}")
        scans = json.loads(listed.stdout)
        files = {cloud: digest(Path(cloud)) for cloud in {item["cloud"] for item in scans}}
        if digest(summary) != graph_hash:
            raise ValueError(f"{graph}: the pose graph changed while checking the source scans")
        libraries = {library.name: digest(library) for library in self.runner.parent.glob("*lidar_viewer_native*")
                     if library.is_file()}
        return {"pose_graph_sha256": graph_hash, "scans_sha256": stable_hash({"scans": scans, "files": files}),
                "scan_count": len(scans),
                "native_sha256": stable_hash({"executable": digest(self.runner), "libraries": libraries}),
                "adapter_sha256": digest(Path(__file__))}

    def run_graph(self, graph, work):
        run_process([str(self.runner), "lidar", "--rebuild-loop-maps", str(graph),
                     "--voxel", str(self.voxel), "--output", str(work)], work / "mapper.log",
                    message="Rebuilding the initial and optimized 3D maps")
        report = read_json(work / COMPARISON)
        if report["type"] != "LoopMapComparison" or report["pose_graph_snapshot"] != read_json(graph / "summary.json"):
            raise ValueError("The comparison was built from a different pose graph")

    def process(self, root, state, save):
        for job in state["jobs"]:
            if job["stage"] != STAGE:
                continue
            graph = Path(job["graph"])
            state["status"] = "checking"
            save()
            print(f"{graph.name} · Checking pose graph and source scans", flush=True)
            inputs = self.snapshot(graph)
            definition = {"stage": STAGE, "graph": str(graph), "inputs": inputs, "voxel_m": self.voxel}

            def verify(message):
                if self.snapshot(graph) != inputs:
                    raise ValueError(message)

            process_step(root, state, save, job, definition, verify, lambda work: self.run_graph(graph, work))

    def verify(self, state):
        for job in state["jobs"]:
            if job["stage"] == STAGE and self.snapshot(Path(job["graph"])) != job["inputs"]:
                job["status"] = "outdated"
                raise ValueError(f"{job['graph']}: source scans or poses changed during the queue run")


def run_map_queue(root, processor):
    root = root.resolve()
    request = {**processor.request(), "controller_sha256": digest(Path(__file__))}
    with queue_run(root, request, "LoopMapQueue") as (state, save):
        state["jobs"] = processor.jobs()
        save()
        processor.process(root, state, save)
        processor.verify(state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, action="append", required=True, help="Pose graph folder or summary.json")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--voxel", type=float, default=.4)
    args = parser.parse_args()

    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        run_map_queue(args.queue, LoopMapProcessor(args.graph, args.voxel, args.runner))
    except KeyboardInterrupt:
        parser.exit(130, "Map update cancelled. Completed versions are saved.\n")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"3D map update: {error}\n")


if __name__ == "__main__":
    main()

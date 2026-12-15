"""Run the pinned InLiER module on Studio odometry, then check against independent scan poses."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from statistics import median
from tempfile import TemporaryDirectory

if __package__:
    from .inlier_submaps import PROFILES, windows
    from .lidar_research_workflow import TOOLS, install_lock, prepare_runtime, run_process, status
    from .mapping_evaluation import read_estimate, reference_poses
    from .research_results import records
else:
    from inlier_submaps import PROFILES, windows
    from lidar_research_workflow import TOOLS, install_lock, prepare_runtime, run_process, status
    from mapping_evaluation import read_estimate, reference_poses
    from research_results import records


SOURCE = TOOLS.parent / "modules/inlier"
REVISION = "d053dc96c69114257303a8b2231647bc4e0ebb36"
VERSION = "1.2.1"
BIN = "Scripts" if os.name == "nt" else "bin"


def probe(runtime):
    python = runtime / BIN / ("python.exe" if os.name == "nt" else "python")
    cli = runtime / BIN / ("inlier.exe" if os.name == "nt" else "inlier")
    if not python.is_file() or not cli.is_file():
        raise ValueError("Reinstall InLiER to restore its command line tools.")
    script = """from importlib.metadata import version
import json, small_gicp, numpy, yaml, tqdm, matplotlib, scipy
from inlier import _inlier_pybind
print(json.dumps({key: version(key) for key in ('inlier','numpy','small_gicp','PyYAML','tqdm','matplotlib','scipy')}))"""
    packages = json.loads(run_process([python, "-I", "-c", script], capture=True).splitlines()[-1])
    if packages["inlier"] != VERSION:
        raise ValueError("The installed InLiER version has changed. Reinstall it from Studio.")
    return cli, packages


def prepare(cache):
    if not (SOURCE / "pyproject.toml").is_file():
        raise ValueError("The Studio checkout needs the modules/inlier Git submodule.")
    if not shutil.which("git"):
        raise ValueError("Git is required to build the bundled InLiER source.")
    revision = run_process(["git", "-C", SOURCE, "rev-parse", "HEAD"], capture=True).strip()
    if revision != REVISION or run_process(["git", "-C", SOURCE, "status", "--porcelain"], capture=True).strip():
        raise ValueError("Restore the original modules/inlier revision before installing.")
    directory = cache.resolve() / "inlier"
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "SOURCE.json"
    runtime = directory / "runtime"
    with install_lock(directory / ".prepare.lock"):
        metadata.unlink(missing_ok=True)
        status("Preparing an isolated InLiER environment")
        def command(args):
            return subprocess.call(args, stdin=subprocess.DEVNULL)
        pip = prepare_runtime(runtime, command)
        install = [*pip, "--disable-pip-version-check", "install"]
        run_process([*install, "--only-binary=:all:", "cmake==3.29.6", "scikit-build-core", "pybind11",
                     "numpy>=1.23", "PyYAML", "small_gicp==1.0.1", "tqdm", "matplotlib", "scipy"])
        status("Building the original InLiER v1.2.1 extension")
        with TemporaryDirectory(prefix="inlier-build-") as build:
            env = os.environ.copy()
            env["PATH"] = str(runtime / BIN) + os.pathsep + env.get("PATH", "")
            env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "4")
            subprocess.run([*install, "--no-build-isolation", "--no-deps", "--force-reinstall",
                            "-Ccmake.define.CMAKE_DISABLE_FIND_PACKAGE_nanoflann=TRUE",
                            f"-Cbuild-dir={build}", SOURCE], check=True, env=env, stdin=subprocess.DEVNULL)
        _, versions = probe(runtime)
        with TemporaryDirectory(dir=directory) as temp:
            check = Path(temp) / metadata.name
            check.write_text(json.dumps({"revision": revision, "runtime": versions}, indent=2) + "\n")
            check.replace(metadata)
    return metadata


def verification_pairs(folder, stamps):
    """The original per-pair export contains every attempted geometric verification."""
    files = list(folder.rglob("per_pair_verify_*.csv"))
    if len(files) != 1:
        raise ValueError("Expected one InLiER verification table.")
    pairs = {}
    with files[0].open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        if not {"query_idx", "db_idx", "success"}.issubset(rows.fieldnames or []):
            raise ValueError("Missing InLiER verification columns.")
        for row in rows:
            q, a = int(row["query_idx"]), int(row["db_idx"])
            if not 0 <= a < q < len(stamps) or row["success"] not in ("0", "1"):
                raise ValueError("Invalid verification scan pair.")
            group = pairs.setdefault(stamps[q], {})
            if stamps[a] in group:
                raise ValueError("Duplicate verification scan pair.")
            group[stamps[a]] = row["success"] == "1"
    return pairs


def coverage(stamps, truth, candidates, exclusion_s, radius, verified=None, *, diagnostics=None):
    """Count queries with any eligible earlier measured position inside the reference radius."""
    from itertools import product
    from bisect import bisect_right
    from collections import defaultdict
    grid = defaultdict(list)
    offsets = list(product((-1, 0, 1), repeat=3))
    positions = {t: tuple(p[:3]) for t, p in truth.items()}
    def cell(p):
        return tuple(math.floor(x / radius) for x in p)
    returned = set()
    confirmed = defaultdict(list)
    emitted = defaultdict(set)
    misses = dict(not_verified=0, failed_verification=0, below_threshold=0, pose_disagreement=0)
    accepted = set(stamps)
    gap = round(exclusion_s * 1e9)
    for row in candidates:
        q, a = row["query"]["timestamp_ns"], row["anchor"]["timestamp_ns"]
        if a not in accepted or q not in accepted or q - a <= gap:
            raise ValueError("InLiER returned an excluded scan pair")
        returned.add(q)
        if verified is not None and not verified.get(q, {}).get(a):
            raise ValueError("Accepted pair missing from the successful verification rows.")
        emitted[q].add(a)
        if row["reference_check"]["status"] == "consistent":
            confirmed[q].append(a)
    counts = dict(accepted_scans=len(stamps), outside_window=0, reference_missing=0,
                  revisit_queries=0, consistent_queries=0, nonrevisit_queries=0,
                  nonrevisit_with_candidate=0, queries_with_candidate=len(returned))
    # Proximity alone would classify a parked car or a traffic light as a revisit.
    # Skip 64-scan blocks whose bounding box lies inside the departure radius.
    blocks = []
    for start in range(0, len(stamps), 64):
        pts = [positions[t] for t in stamps[start:start+64] if t in positions]
        blocks.append([(min(axis), max(axis)) for axis in zip(*pts)] if pts else [])
    def departed(a, b, current):
        first = bisect_right(stamps, a)
        end = bisect_right(stamps, b)
        for i in range(first//64, (end+63)//64):
            bounds = blocks[i]
            if not bounds or sum(max(abs(x-lo), abs(x-hi))**2 for x, (lo, hi) in zip(current, bounds)) <= (2*radius)**2:
                continue
            if any(t in positions and math.dist(current, positions[t]) > 2*radius
                   for t in stamps[max(i*64, first):min(i*64+64, end)]):
                return True
        return False
    counts.update(nearby_only=0, reference_scans=sum(t in positions for t in stamps))
    left = 0
    for stamp in stamps:
        while left < len(stamps) and stamp - stamps[left] > gap:
            point = positions.get(stamps[left])
            if point is not None:
                grid[cell(point)].append((stamps[left], point))
            left += 1
        if not left:
            counts["outside_window"] += 1
            continue
        if stamp not in positions or not grid:
            counts["reference_missing"] += 1
            continue
        current = positions[stamp]
        key = cell(current)
        nearby = (grid.get(tuple(x+d for x, d in zip(key, delta)), ()) for delta in offsets)
        first = min((next((t for t, p in entries if math.dist(current, p) <= radius), stamp)
                     for entries in nearby), default=stamp)
        if first != stamp:
            if departed(first, stamp, current):
                counts["revisit_queries"] += 1
                matches = [a for a in confirmed[stamp] if a in positions and
                           math.dist(current, positions[a]) <= radius and departed(a, stamp, current)]
                counts["consistent_queries"] += int(bool(matches))
                if verified is None:
                    continue
                # Keep one representative per revisit. Prefer the furthest processing
                # stage reached, then the nearest eligible anchor at that stage.
                stage, anchors = "matched", matches
                if not matches:
                    attempts = {a: ok for a, ok in verified.get(stamp, {}).items()
                                if a in positions and stamp - a > gap and math.dist(current, positions[a]) <= radius
                                and departed(a, stamp, current)}
                    if emitted.get(stamp, set()).intersection(attempts):
                        stage, anchors = "pose_disagreement", emitted[stamp].intersection(attempts)
                    elif any(attempts.values()):
                        stage, anchors = "below_threshold", [a for a, ok in attempts.items() if ok]
                    elif attempts:
                        stage, anchors = "failed_verification", attempts.keys()
                    else:
                        stage = "not_verified"
                        if diagnostics is not None:
                            anchors = [a for delta in offsets for a, p in grid.get(
                                tuple(x+d for x, d in zip(key, delta)), ())
                                if math.dist(current, p) <= radius and departed(a, stamp, current)]
                    misses[stage] += 1
                if diagnostics is not None:
                    best = min(anchors, key=lambda t: (math.dist(current, positions[t]), t))
                    diagnostics.append((best, stamp, stage))
            else:
                counts["nearby_only"] += 1
        else:
            counts["nonrevisit_queries"] += 1
            counts["nonrevisit_with_candidate"] += int(stamp in returned)
    for row in candidates:
        q, a = row["query"]["timestamp_ns"], row["anchor"]["timestamp_ns"]
        if q not in positions or a not in positions:
            context = "missing_reference"
        elif math.dist(positions[q], positions[a]) > radius:
            context = "outside_radius"
        elif departed(a, q, positions[q]):
            context = "returned"
        else:
            context = "nearby_only"
        row["reference_check"]["visit"] = context
    if verified is not None:
        counts["misses"] = misses
    return counts


def overlap_report(cli, folder, recording, scene, accepted, truth, trajectory, diagnostics):
    """Use InLiER's original loader on the staged scans after the search is complete."""
    status(f"Measuring surface overlap on {len(diagnostics)} reference revisits")
    estimates, _ = read_estimate(trajectory, accepted, by_frame=False)
    frames = {r["timestamp_ns"]: (n, r["frame"]) for n, r in
              enumerate(records(recording / "frames.jsonl"), 1) if r["scene"] == scene}
    indices = {s: i for i, s in enumerate(accepted)}
    durations = [b - a for a, b in zip(accepted, accepted[1:])]
    limit = 5 * median(durations)
    segment = [0]
    for dt in durations:
        segment.append(segment[-1] + int(dt > limit))

    def endpoint(stamp):
        n, token = frames[stamp]
        return dict(index=indices[stamp], session_frame=n, timestamp_ns=stamp, frame_id=token,
                    truth=list(truth[stamp]), estimate=estimates[stamp].tolist())

    pairs = [dict(anchor=endpoint(a), query=endpoint(q), stage=stage,
                  crosses_gap=segment[indices[a]] != segment[indices[q]]) for a, q, stage in diagnostics]
    inputs, scores = folder / "reference-pairs.json", folder / "overlap.json"
    inputs.write_text(json.dumps(pairs, allow_nan=False), encoding="utf-8")
    run_process([cli.with_name("python.exe" if os.name == "nt" else "python"), "-IB",
                 TOOLS / "inlier_overlap.py", folder / "query", inputs, scores])
    return json.loads(scores.read_text(encoding="utf-8"))


def search(args, cli, recording, trajectory, output, count, accepted, truth):
    status(f"Searching for revisits with InLiER · {count} scan(s) per keyframe")
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "search"
        started = time.monotonic()
        run_process([sys.executable, "-Es", TOOLS / "loop_closures.py", recording, "--scene", args.scene,
                     "--trajectory", trajectory, "--threshold", args.threshold, "--inlier", cli,
                     "--profile", args.profile, "--submap-scans", count, "--exclusion-seconds", args.exclusion_seconds, "--output", folder])
        seconds = time.monotonic() - started
        verified = verification_pairs(folder / "inlier", accepted)
        closures = output / "closures.jsonl"
        shutil.copyfile(folder / "closures.jsonl", closures)
        status("Checking candidate transforms against recorded reference poses")
        run_process([sys.executable, "-Es", TOOLS / "loop_validation.py", closures, "--output", output / "report.json"])
        report = json.loads((output / "report.json").read_text())
        diagnostics = [] if count == args.submap_scans else None
        counts = coverage(accepted, truth, report["candidates"], args.exclusion_seconds,
                          report["limits"]["reference_distance_m"], verified, diagnostics=diagnostics)
        if diagnostics:
            report["revisit_diagnostics"] = overlap_report(cli, folder, recording, args.scene, accepted, truth,
                                                           trajectory, diagnostics)
    ranges = windows(accepted, count, args.exclusion_seconds)
    return report, {"coverage": counts, "submap_scans": count, "search_seconds": seconds,
                    "full_windows": sum(len(r) == count for r in ranges)}


def run(args):
    recording = args.recording.resolve(strict=True)
    if recording.is_file():
        if recording.name != "frames.jsonl":
            raise ValueError("Select a prepared recording with frames.jsonl.")
        recording = recording.parent
    frames = [r for r in records(recording / "frames.jsonl") if r["scene"] == args.scene]
    stamps = [frame["timestamp_ns"] for frame in frames]
    if (len(stamps) < 2 or any(type(t) is not int for t in stamps) or sorted(set(stamps)) != stamps or
            not frames[0].get("timestamp_domain") or len({frame["timestamp_domain"] for frame in frames}) != 1):
        raise ValueError("Choose one scene with ordered scan times on a single clock.")
    if not 0 < args.threshold <= 1 or not 0 < args.exclusion_seconds < (stamps[-1]-stamps[0])/1e9:
        raise ValueError("Use a score in (0, 1] and an exclusion time shorter than the recording.")
    directory = args.cache.resolve() / "inlier"
    if not (directory / "SOURCE.json").is_file():
        raise ValueError("Install InLiER from Studio before starting a search.")
    metadata = json.loads((directory / "SOURCE.json").read_text())
    cli, versions = probe(directory / "runtime")
    if metadata != {"revision": REVISION, "runtime": versions}:
        raise ValueError("Reinstall InLiER to match the pinned version.")
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".revisit-") as tmp:
        stage = Path(tmp)
        result = stage / "result"
        result.mkdir()
        status("Estimating scan poses with Studio GICP")
        run_process([args.runner.resolve(strict=True), "lidar", "--map-session", recording, "--scene", args.scene,
                     "--method", "GICP", "--output", stage / "maps"])
        trajectories = list((stage / "maps").glob("*/trajectory.csv"))
        if len(trajectories) != 1:
            raise ValueError("Studio could not export a GICP trajectory.")
        trajectory = result / "trajectory.csv"
        shutil.copyfile(trajectories[0], trajectory)
        poses, _ = read_estimate(trajectory, stamps, by_frame=False)
        accepted = [stamp for stamp in stamps if stamp in poses]
        if len(accepted) < 2 or (accepted[-1]-accepted[0])/1e9 <= args.exclusion_seconds:
            raise ValueError("Too few registered scans. Shorten the exclusion time or use a longer drive.")
        os.environ["MPLBACKEND"] = "Agg"
        truth = reference_poses(frames)
        count = args.submap_scans
        baseline = None
        if count > 1:
            single = result / "single"
            single.mkdir()
            _, baseline = search(args, cli, recording, trajectory, single, 1, accepted, truth)
        report, data = search(args, cli, recording, trajectory, result, count, accepted, truth)
        intervals = [b-a for a,b in zip(accepted, accepted[1:])]
        gap_limit = 5 * median(intervals)
        report["search"] = {"gaps": sum(dt > gap_limit for dt in intervals),
                            "longest_interval_s": max(intervals)/1e9,
                            "departure_m": 2 * report["limits"]["reference_distance_m"],
                            "profile": args.profile, "overrides": PROFILES[args.profile],
                            "method": "InLiER", **metadata, "odometry": "GICP", "scene": args.scene,
                            "recording": str(recording / "frames.jsonl"),
                            "scans": len(stamps), "exclusion_s": args.exclusion_seconds, "threshold": args.threshold,
                            **data}
        if baseline:
            report["search"]["single_scan"] = baseline
        (result / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        result.rename(output)
    return output / "report.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--scene")
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exclusion-seconds", type=float, default=30.)
    parser.add_argument("--threshold", type=float, default=.35)
    parser.add_argument("--profile", choices=PROFILES, default="default")
    parser.add_argument("--submap-scans", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    def cancel(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancel)
    try:
        if args.action == "prepare":
            status(str(prepare(args.cache)))
        else:
            if not all((args.recording, args.scene, args.runner, args.output)):
                parser.error("Choose a prepared scene, Studio executable and output directory.")
            status(str(run(args)))
    except KeyboardInterrupt:
        parser.exit(130, "InLiER cancelled.\n")
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"InLiER: {error}\n")


if __name__ == "__main__":
    main()

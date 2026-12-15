"""Compare LiDAR axes and motion-based headings against official nuScenes poses."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

if __package__:
    from .perception_data import nusc_frames, nusc
    from .nuscenes_download import tls_context, install_lock
    from .surround_depth import load_scan
    from .surround_heading import compare_headings, heading_error, heading_step, longitudinal_motion
    from .tracking_evaluation import scoring_python, TRACK_EVAL
else:
    from perception_data import nusc_frames, nusc
    from nuscenes_download import tls_context, install_lock
    from surround_depth import load_scan
    from surround_heading import compare_headings, heading_error, heading_step, longitudinal_motion
    from tracking_evaluation import scoring_python, TRACK_EVAL

REVISION = "ef64608ceb0012f2a0b3d532fddc80243e807cfa"
FILES = {
    "LICENSE": "ca6f10832a25c1cd07fa62872458ca336a6ea83ee2f2236216086bd7a5bbf264",
    "utils/angle.py": "62c3f0fdc76298d772d574b7a4357fded9265d1e0af048d87b5c8ca1a528017a",
    "Mapping/rectangle_fitting/simulator.py": "d115bb43d191d047b19fc77e0ffc07032005661e0d2c39e3b266857b5a4477a0",
    "Mapping/rectangle_fitting/rectangle_fitting.py": "7484d6648323ba15cb9c401cebb0d8845e4b423b5cdeb0c3fe0a7858c326c1c8",
}


def upstream(folder, cache):
    cache.mkdir(exist_ok=True, parents=True)
    with install_lock(cache / ".lock"):
        for name, digest in FILES.items():
            path = cache / name
            data = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(data).hexdigest() != digest:
                with urlopen(
                    f"https://raw.githubusercontent.com/AtsushiSakai/PythonRobotics/{REVISION}/{name}",
                    context=tls_context(),
                    timeout=45,
                ) as response:
                    data = response.read(200000)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("Unexpected PythonRobotics source checksum")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)


def axis_error(angle, truth):
    return abs((angle - truth + 90) % 180 - 90)


def proposals(frame, row, index):
    scan = load_scan(frame)
    transform = np.asarray(frame["world_from_lidar"])
    world = scan @ transform[:2, :3].T + transform[:2, 3]
    objects = [
        t
        for t in row["depth_kf"]
        if t["kind"] == "car" and t["views"] and np.linalg.norm(np.subtract(t["xy"], row["ego"][:2])) <= 30
    ]
    candidates = []
    for obj in objects:
        view = max(obj["views"], key=lambda v: v.get("returns", 0))
        if "depth_m" not in view:
            continue
        cam = frame["cameras"][view["camera"]]
        center = np.asarray(obj["xy"])
        local = world - center
        nearby = np.flatnonzero((local * local).sum(axis=1) < 2.8**2)
        pose = np.asarray(cam["T_camera_source"])
        xyz = scan[nearby] @ pose[:3, :3].T + pose[:3, 3]
        ok = (xyz[:, 2] > 0.5) & (xyz[:, 2] > view["depth_m"] - 0.9) & (xyz[:, 2] < view["depth_m"] + 3.5)
        uv = xyz[ok] @ np.asarray(cam["K"]).T
        uv = uv[:, :2] / uv[:, 2:]
        box = np.asarray(view["box"])
        inside = ((uv >= box[:2]) & (uv < box[2:])).all(1)
        pts = local[nearby[ok][inside]]
        if len(pts) < 20:
            continue
        _, sides, angle = cv2.minAreaRect(pts.astype(np.float32))
        width, length = sorted(sides)
        if length < 2.4 or width > 2.7 or length < width * 1.3:
            continue
        candidates.append(
            dict(
                index=index,
                scene=row["scene"],
                sample=row["sample"],
                id=obj["id"],
                camera=view["camera"],
                xy=obj["xy"],
                velocity=obj["velocity"],
                points=np.round(pts, 3).tolist(),
                area=(angle + (90 if sides[1] > sides[0] else 0)) % 180,
            )
        )
    return candidates, len(objects)


def match(candidates, gt):
    if not candidates or not gt:
        return []
    distance = cdist([o["xy"] for o in candidates], [g["xy"] for g in gt])
    return [
        (i, j)
        for i, j in zip(*linear_sum_assignment(np.where(distance <= 2, distance, 1.0e6)))
        if distance[i, j] <= 2
    ]


def summarize(samples):
    scores = {}
    for name in ("area", "lshape"):
        e = np.array([s[name + "_error"] for s in samples])
        scores[name] = dict(
            median=float(np.median(e)), p90=float(np.percentile(e, 90)), within10=int((e <= 10).sum())
        )
    return scores


def run(home, source, output):
    root = home / "datasets/nuscenes-mini/raw"
    data = source.read_bytes()
    report = json.loads(data)
    rows = report["frames"]
    if report["type"] != "SurroundTracking" or len(rows) != 404:
        raise ValueError("Run sensor tracking on nuScenes Mini first")
    frames = {f["sample_token"]: f for f in nusc_frames(root, "v1.0-mini", None, None)}
    candidates = []
    count = 0
    for index, row in enumerate(rows):
        group, n = proposals(frames[row["sample"]], row, index)
        count += n
        candidates.append(group)
    out = [c for group in candidates for c in group]
    if not out:
        raise ValueError("No car with enough LiDAR support")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        folder = Path(work)
        upstream(folder, home / "surround-axes" / "PythonRobotics" / REVISION)
        python = scoring_python(home / "tracking-evaluations" / ("trackeval-" + TRACK_EVAL))
        (folder / "points.json").write_text(json.dumps([c["points"] for c in out], allow_nan=False))
        subprocess.run(
            [str(python), "-IBu", str(Path(__file__).with_name("surround_axes_fit.py")), str(folder)],
            check=True,
        )
        values = json.loads((folder / "angles.json").read_text())
        for proposal, angle in zip(out, values, strict=True):
            proposal["lshape"] = angle
        history = {}
        active_scene = None
        for row, group in zip(rows, candidates, strict=True):
            if active_scene != row["scene"]:
                active_scene = row["scene"]
                history.clear()
            current = {}
            for proposal in group:
                ident = proposal["id"]
                motion, heading, state = heading_step(
                    proposal["lshape"], proposal["velocity"], row["timestamp_ns"], history.get(ident)
                )
                if state is not None:
                    current[ident] = state
                proposal["motion"] = motion
                proposal["heading"] = heading
                proposal["longitudinal_mps"] = longitudinal_motion(heading, proposal["velocity"])[0] if heading is not None else None
            history = current
        # Reference poses and IDs are used only for scoring the completed estimates.
        headings = {}
        for a in nusc._records(root / "v1.0-mini/sample_annotation.json"):
            r = nusc._rotation_matrix(a["rotation"])
            headings[a["sample_token"], a["instance_token"]] = float(np.degrees(np.arctan2(r[3], r[0])) % 360)
        samples = []
        for row, group in zip(rows, candidates, strict=True):
            gt = [
                g
                for g in row["gt"]
                if g["kind"] == "car" and np.linalg.norm(np.subtract(g["xy"], row["ego"][:2])) <= 30
            ]
            for i, j in match(group, gt):
                sample = group[i]
                truth = headings[row["sample"], gt[j]["id"]]
                sample["reference_heading"] = truth
                sample["reference"] = truth % 180
                sample["ego_deg"] = float(np.degrees(row["ego"][2]))
                for k in ("area", "lshape"):
                    sample[k + "_error"] = axis_error(sample[k], truth)
                for k in ("motion", "heading"):
                    sample[k + "_error"] = heading_error(sample[k], truth) if sample[k] is not None else None
                sample["returns"] = len(sample["points"])
                sample["points"] = sample["points"][:: max(1, (sample["returns"] + 159) // 160)]
                samples.append(sample)
        if not samples:
            raise ValueError("No matched car axes")
        result = dict(
            type="SurroundAxes",
            schema_version=1,
            source_sha256=hashlib.sha256(data).hexdigest(),
            revision=REVISION,
            observed=count,
            supported=len(out),
            metrics=summarize(samples),
            heading_metrics=compare_headings(samples),
            frames=samples,
        )
        stage = folder / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.home, args.source, args.output)

"""Held-out parking trajectories. No camera detections or gear signals in this experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .nuscenes_download import download, install_lock
    from .surround_filter import Track
else:
    from nuscenes_download import download, install_lock
    from surround_filter import Track

BASE = "https://zenodo.org/api/records/10084683/files/"
FILES = {
    "agents": (17975, "8e45565b7a03a22c226b527a51cab08da0375bdffc439d8c35d4037dc9d8ad1e"),
    "frames": (9191621, "3a3b695d78ea4b1fa3e06f90340218707a23b6fa756461cedfff80efc4edf2ce"),
    "instances": (63826170, "98b3d24da6348154234503ae1e986d64ff9abbc620f00ae4baaafd3eee0bcfd2"),
}


def acquire(root, kind):
    size, digest = FILES[kind]
    path = root / f"DJI_0001_{kind}.json"

    def checked(p):
        return (
            p.is_file() and p.stat().st_size == size and hashlib.sha256(p.read_bytes()).hexdigest() == digest
        )

    if not checked(path):
        temp = path.with_suffix(".part")
        if not checked(temp):
            download(temp, BASE + path.name + "/content", label="DLP " + kind, max_bytes=size)
        if not checked(temp):
            temp.unlink(missing_ok=True)
            raise ValueError("Invalid Dragon Lake Parking recording")
        temp.replace(path)
    return json.loads(path.read_bytes())


def trails(frames, agents, instances):
    for agent_id, agent in agents.items():
        if agent["type"] not in ("Car", "Medium Vehicle", "Pedestrian"):
            continue
        values = []
        key = agent["first_instance"]
        last = None
        while key:
            row = instances[key]
            stamp = frames[row["frame_token"]]["timestamp"]
            if row["agent_token"] != agent_id or (last is not None and stamp <= last):
                raise ValueError("Broken parking trajectory")
            values.append([stamp, *row["coords"], row["heading"]])
            last = stamp
            key = row["next"]
        yield agent_id, "person" if agent["type"] == "Pedestrian" else "car", np.array(values)


def forecast(history, kind, turning):
    def observation(xy):
        return dict(kind=kind, xy=xy, views=[{}], sigma=0.10)

    filt = Track(1, observation(history[0]), 0.0, turning)
    for i, xy in enumerate(history[1:], 1):
        filt.predict(i * 0.2)
        filt.update(observation(xy))
    points = []
    for j in range(1, 11):
        filt.predict((len(history) - 1 + j) * 0.2)
        points.append(filt.result()["xy"])
    return np.asarray(points)


def classify(kind, truth):
    if kind == "person":
        return "Pedestrian"
    delta = truth[5, 1:3] - truth[0, 1:3]
    yaw = truth[[0, 5], 3]
    along = np.column_stack((np.cos(yaw), np.sin(yaw))) @ delta
    if np.max(along) < -0.5:
        return "Reverse estimate"
    if np.min(along) > 0.5:
        return "Forward estimate"
    return "Slow or turning"


def windows(source):
    for agent, kind, track in source:
        for start in range(0, len(track) - 100, 25):
            raw = track[start : start + 101]
            if not np.allclose(np.diff(raw[:, 0]), 0.04, rtol=0, atol=1.0e-5):
                continue
            section = raw[::5]
            xy = section[:, 1:3] - section[10, 1:3]
            history = xy[:11]
            kf = forecast(history, kind, False)
            ekf = forecast(history, kind, True)
            # Heading only sets the display axes and defines a post-hoc evaluation group.
            yaw = section[10, 3]
            rotation = np.array([[np.sin(yaw), np.cos(yaw)], [-np.cos(yaw), np.sin(yaw)]])
            sample = dict(
                agent=agent[:12], group=classify(kind, section[10:]), timestamp=float(section[10, 0])
            )
            for name, path in (("past", history), ("reference", xy[11:]), ("kf", kf), ("ekf", ekf)):
                sample[name] = np.round(path @ rotation, 4).tolist()
            yield sample


def summarize(samples):
    results = {}
    for group in dict.fromkeys(r["group"] for r in samples):
        selected = [row for row in samples if row["group"] == group]
        gt = np.array([r["reference"] for r in selected])
        scores = dict(count=len(selected), agents=len({r["agent"] for r in selected}))
        for k in ["hold", "kf", "ekf"]:
            pred = 0 if k == "hold" else np.array([r[k] for r in selected])
            error = np.linalg.norm(gt - pred, axis=2)
            scores[k] = [
                dict(
                    ade=float(error[:, :n].mean()),
                    fde=float(error[:, n - 1].mean()),
                    p95=float(np.percentile(error[:, n - 1], 95)),
                )
                for n in (5, 10)
            ]
        results[group] = scores
    return results


def run(root, output):
    root.mkdir(parents=True, exist_ok=True)
    with install_lock(root / ".download.lock"):
        assets = {k: acquire(root, k) for k in FILES}
    samples = list(windows(trails(**assets)))
    if not samples:
        raise ValueError("No continuous four-second tracks")
    result = dict(
        type="ParkingGaps",
        schema_version=1,
        recording="DLP DJI_0001",
        files=FILES,
        duration_s=max(f["timestamp"] for f in assets["frames"].values()),
        frames=samples,
        metrics=summarize(samples),
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)

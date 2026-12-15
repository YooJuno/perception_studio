"""Measure actual LiDAR returns in the camera-visible Occ3D grid, with causal ego compensation."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from .occupancy_forecast import LabelSequence, MINI_VALIDATION, SHAPE, VOXEL, ORIGIN, FREE, UNKNOWN
    from .occupancy_review import top_labels, COLORS, render_cameras
    from .perception_data import rigid_transform
    from .processing_queue import digest, write_json
    from .research_results import OCC_CLASSES, records
else:
    from occupancy_forecast import LabelSequence, MINI_VALIDATION, SHAPE, VOXEL, ORIGIN, FREE, UNKNOWN
    from occupancy_review import top_labels, COLORS, render_cameras
    from perception_data import rigid_transform
    from processing_queue import digest, write_json
    from research_results import OCC_CLASSES, records

WINDOW = 5
SAMPLES = 81
CURRENT, GAIN, CONFLICT = (91, 202, 233), (122, 220, 155), (255, 126, 95)


def read_scan(path):
    if not path.stat().st_size or path.stat().st_size % 20:
        raise ValueError("Expected nuScenes LiDAR with five float32 fields per return.")
    points = np.fromfile(path, dtype="<f4").reshape(-1, 5)[:, :3]
    if not np.isfinite(points).all():
        raise ValueError("Invalid LiDAR coordinates.")
    return points


def hit_grid(points, ego_from_sensor):
    xyz = points @ ego_from_sensor[:3, :3].T + ego_from_sensor[:3, 3]
    local = (xyz - ORIGIN) / VOXEL
    inside = np.all((local >= 0) & (local < SHAPE), axis=1)
    indices = np.floor(local[inside]).astype(np.int32)
    grid = np.zeros(SHAPE, dtype=bool)
    grid[tuple(indices.T)] = True
    return grid


def aligned_hits(history, world_from_ego):
    if not history:
        raise ValueError("No current LiDAR scan.")
    combined = np.zeros(SHAPE, dtype=bool)
    for index, (points, pose) in enumerate(reversed(history)):
        hit = hit_grid(points, np.linalg.solve(world_from_ego, pose))
        if index == 0:
            single = hit
        combined |= hit
    return single, combined


def counts(labels, current, combined):
    # Rows 0..16 are occupied classes, 17 is observed free, 18 (unknown) is excluded.
    return np.stack([np.bincount(values, minlength=UNKNOWN + 1)[:UNKNOWN]
                     for values in (labels.ravel(), labels[current], labels[combined])], axis=1)


def metrics(hist):
    total, current, combined = map(int, hist[:FREE].sum(axis=0))
    return {"occupied": total, "current": current, "combined": combined,
            "current_free": int(hist[FREE, 1]), "combined_free": int(hist[FREE, 2]),
            "visible": int(hist[:, 0].sum()), "by_class": hist[:FREE].tolist()}


def comparison(labels, current, combined):
    import cv2
    panels = []
    for grid in (current, combined):
        image = np.full((*SHAPE[:2], 3), (23, 29, 38), dtype=np.uint8)
        image[(labels < FREE).any(2)] = (55, 68, 82)
        image[(current & (labels < FREE)).any(2)] = CURRENT
        image[(grid & ~current & (labels < FREE)).any(2)] = GAIN
        image[(grid & (labels == FREE)).any(2)] = CONFLICT
        panels.append(image[::-1, ::-1])
    panels.append(top_labels(np.minimum(labels, FREE), labels != UNKNOWN))
    canvas = np.full((450, 1260, 3), (23, 29, 38), dtype=np.uint8)
    for i, title in enumerate(("Current returns", "Accumulated returns", "Occ3D labels")):
        x = i * 420 + 10
        cv2.putText(canvas, title, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, .68, (238, 244, 250), 1, cv2.LINE_AA)
        canvas[40:440, x:x+400] = cv2.resize(panels[i], (400, 400), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(canvas, (x+200, 240), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 10, 1)
    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def save_image(folder, name, image):
    import cv2
    target = folder / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        ok, data = cv2.imencode(target.suffix, image)
        if not ok:
            raise ValueError("Cannot encode occupancy preview.")
        path.write_bytes(data.tobytes())
        path.replace(target)


def evaluate(recording, labels, output):
    sequence = LabelSequence(labels, recording / "frames.jsonl", MINI_VALIDATION)
    frames = {row["sample_token"]: row for row in records(recording / "frames.jsonl")}
    if [len(sequence.scenes[name]) for name in MINI_VALIDATION] != [40, 41]:
        raise ValueError("Expected both complete nuScenes Mini validation scenes.")
    rows = []
    hist = np.zeros((UNKNOWN, 3), dtype=np.int64)
    for scene in MINI_VALIDATION:
        history = deque(maxlen=WINDOW)
        for entry in sequence.scenes[scene]:
            token = entry["sample"]
            frame = frames[token]
            raw = Path(frame["lidar"])
            points = read_scan(raw)
            history.append((points, rigid_transform(frame["world_from_lidar"])))
            current, combined = aligned_hits(history, entry["pose"])
            truth = sequence.label(scene, token)
            result = counts(truth, current, combined)
            hist += result
            camera_hashes = {c["image"]: digest(Path(c["image"])) for c in frame["cameras"]}
            camera = render_cameras(frame, camera_hashes, points=points)
            grid_name, camera_name = f"images/{token}-grid.png", f"images/{token}-cameras.jpg"
            save_image(output, grid_name, comparison(truth, current, combined))
            save_image(output, camera_name, camera)
            rows.append({"sample_token": token, "scene": scene, "timestamp_ns": entry["time_ns"],
                         "history": len(history), "hits": metrics(result), "lidar_sha256": digest(raw),
                         "camera_sha256": {c["camera_id"]: camera_hashes[c["image"]] for c in frame["cameras"]},
                         "comparison": grid_name, "cameras": camera_name})
            complete = len(rows) == SAMPLES
            write_json(output / "review.json", {
                "type": "LidarCoverageReview", "schema_version": 1,
                "model": "LiDAR coverage · nuScenes Mini", "window": WINDOW, "samples": len(rows),
                "expected_samples": SAMPLES, "status": "complete" if complete else "running",
                "complete_split": complete, "hits": metrics(hist), "frames": rows,
                "recording_sha256": digest(recording / "frames.jsonl"),
                "labels_sha256": digest(labels / "provenance.json"),
                "classes": [{"name": name, "color_rgb": color.tolist()} for name, color in zip(OCC_CLASSES, COLORS)],
                "colors": {"current": CURRENT, "gain": GAIN, "conflict": CONFLICT}})
            print(f"Occupancy | Checking LiDAR and cameras · {len(rows)} / {SAMPLES}", flush=True)
    return metrics(hist)

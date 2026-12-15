"""Measure actual LiDAR returns in the camera-visible Occ3D grid, with causal ego compensation."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

if __package__:
    from . import occupancy_alignment as alignment
    from .occupancy_forecast import LabelSequence, MINI_VALIDATION, SHAPE, VOXEL, ORIGIN, FREE, UNKNOWN
    from .occupancy_review import top_labels, COLORS, render_cameras
    from .perception_data import rigid_transform
    from .processing_queue import digest, write_json
    from .research_results import OCC_CLASSES, records
else:
    import occupancy_alignment as alignment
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
    panels = []
    for grid in (current, combined):
        image = np.full((*SHAPE[:2], 3), (23, 29, 38), dtype=np.uint8)
        image[(labels < FREE).any(2)] = (55, 68, 82)
        image[(current & (labels < FREE)).any(2)] = CURRENT
        image[(grid & ~current & (labels < FREE)).any(2)] = GAIN
        image[(grid & (labels == FREE)).any(2)] = CONFLICT
        panels.append(image[::-1, ::-1])
    panels.append(top_labels(np.minimum(labels, FREE), labels != UNKNOWN))
    return triptych(panels, ("Current returns", "Accumulated returns", "Occ3D labels"))


def triptych(panels, titles, marker=True):
    import cv2
    canvas = np.full((450, 1260, 3), (23, 29, 38), dtype=np.uint8)
    for i, title in enumerate(titles):
        x = i * 420 + 10
        cv2.putText(canvas, title, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, .68, (238, 244, 250), 1, cv2.LINE_AA)
        canvas[40:440, x:x+400] = cv2.resize(panels[i], (400, 400), interpolation=cv2.INTER_NEAREST)
        if marker:
            cv2.drawMarker(canvas, (x+200, 240), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 10, 1)
    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def alignment_detail(labels, before, after, resolved, introduced):
    import cv2
    panels = []
    for grid in (before, after):
        image = np.full((*SHAPE[:2], 3), (23, 29, 38), dtype=np.uint8)
        image[(labels < FREE).any(2)] = (55, 68, 82)
        image[(grid & (labels < FREE)).any(2)] = CURRENT
        image[(grid & (labels == FREE)).any(2)] = CONFLICT
        panels.append(image[::-1, ::-1])
    panels.append(top_labels(np.minimum(labels, FREE), labels != UNKNOWN))
    # Use the same 16 m crop in all panels. Full frame if nothing changed.
    delta = (resolved | introduced).sum(2).astype(np.float32)
    if not delta.any():
        delta = ((before ^ after) & (labels < FREE)).sum(2).astype(np.float32)
    crop = None
    if delta.any():
        density = cv2.boxFilter(delta, -1, (40, 40), normalize=False, borderType=cv2.BORDER_CONSTANT)
        x, y = np.unravel_index(density.argmax(), density.shape)
        x, y = int(np.clip(x, 20, 180)), int(np.clip(y, 20, 180))
        crop = [x - 20, y - 20, 40]
        panels = [p[180-x:220-x, 180-y:220-y] for p in panels]
    return triptych(panels, ("Ego only", "Ego + object poses", "Occ3D labels"), marker=crop is None), crop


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


def evaluate(recording, labels, output, dataset, detection_root=None):
    if detection_root is None:
        boxes = alignment.reference_boxes(dataset, recording)
        source = {"source": "nuScenes reference boxes"}
    else:
        if __package__:
            from . import occupancy_detected
        else:
            import occupancy_detected
        boxes, details = occupancy_detected.load(dataset, recording, detection_root, MINI_VALIDATION)
        source = {"source": "Studio detected tracks", "detector": details}
    model = "LiDAR coverage · nuScenes Mini" if detection_root is None else "LiDAR coverage · detected tracks"
    sequence = LabelSequence(labels, recording / "frames.jsonl", MINI_VALIDATION)
    frames = {row["sample_token"]: row for row in records(recording / "frames.jsonl")}
    if [len(sequence.scenes[name]) for name in MINI_VALIDATION] != [40, 41]:
        raise ValueError("Expected both complete nuScenes Mini validation scenes.")
    rows = []
    hist = np.zeros((UNKNOWN, 3), dtype=np.int64)
    aligned_hist = np.zeros_like(hist)
    resolved_count = introduced_count = 0
    for scene in MINI_VALIDATION:
        owners = deque(maxlen=WINDOW)
        history = deque(maxlen=WINDOW)
        for entry in sequence.scenes[scene]:
            token = entry["sample"]
            frame = frames[token]
            raw = Path(frame["lidar"])
            points = read_scan(raw)
            history.append((points, rigid_transform(frame["world_from_lidar"])))
            current, combined = aligned_hits(history, entry["pose"])
            tracked = alignment.collect(points, history[-1][1], boxes.get(token, ()))
            owners.append(tracked)
            corrected = current.copy()
            for (scan, pose), origin in zip(history, owners):
                if origin is tracked:
                    continue
                adjusted = alignment.align(scan, pose, origin, tracked)
                corrected |= hit_grid(adjusted, np.linalg.solve(entry["pose"], pose))
            truth = sequence.label(scene, token)
            resolved, introduced = alignment.changes(truth, FREE, combined, corrected)
            resolved_count += int(resolved.sum())
            introduced_count += int(introduced.sum())
            aligned_result = counts(truth, current, corrected)
            aligned_hist += aligned_result
            detail, crop = alignment_detail(truth, combined, corrected, resolved, introduced)
            detail_name = f"images/{token}-aligned.png"
            save_image(output, detail_name, detail)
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
                         "alignment": {"hits": metrics(aligned_result), "resolved": int(resolved.sum()),
                                       "introduced": int(introduced.sum()), "crop": crop},
                         "detail": detail_name, "comparison": grid_name, "cameras": camera_name})
            complete = len(rows) == SAMPLES
            write_json(output / "review.json", {
                "type": "LidarCoverageReview", "schema_version": 1,
                "model": model, "window": WINDOW, "samples": len(rows),
                "expected_samples": SAMPLES, "status": "complete" if complete else "running",
                "complete_split": complete, "hits": metrics(hist), "frames": rows,
                "alignment": {**source, "hits": metrics(aligned_hist),
                              "resolved": resolved_count, "introduced": introduced_count},
                "recording_sha256": digest(recording / "frames.jsonl"),
                "labels_sha256": digest(labels / "provenance.json"),
                "classes": [{"name": name, "color_rgb": color.tolist()} for name, color in zip(OCC_CLASSES, COLORS)],
                "colors": {"current": CURRENT, "gain": GAIN, "conflict": CONFLICT}})
            print(f"Occupancy | Checking LiDAR and cameras · {len(rows)} / {SAMPLES}", flush=True)
    return metrics(hist)

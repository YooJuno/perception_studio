"""SegFormer road semantics and measured LiDAR occupancy for one six-camera keyframe."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import numpy as np

if __package__:
    from .perception_data import nusc_frames
    from .surround_lidarseg import annotations, cached_mask, compare, evaluate, metrics, model, point_predictions, projection
    from .surround_near_field import ego_points, preview
else:
    from perception_data import nusc_frames
    from surround_lidarseg import annotations, cached_mask, compare, evaluate, metrics, model, point_predictions, projection
    from surround_near_field import ego_points, preview


def paint(frame, masks, *, points=None, xyz=None):
    if points is None:
        points = np.fromfile(frame["lidar"], dtype="<f4").reshape(-1, 5)[:, :3]
    if xyz is None:
        xyz = ego_points(points, frame)
    votes = np.zeros(len(points), dtype=np.uint8)
    for camera, mask in zip(frame["cameras"], masks, strict=True):
        indices, xy, _ = projection(points, camera)
        labels = mask[xy[:, 1], xy[:, 0]]
        votes[indices] |= np.where(labels == 0, 1, 2).astype(np.uint8)
    # Cells are unknown unless observed. An obstacle always overrides road evidence.
    cells = np.floor((30 - xyz[:, [1, 0]]) * 10).astype(int)
    inside = ((cells >= 0) & (cells < 600)).all(axis=1)
    road = inside & (votes == 1) & (np.abs(xyz[:, 2]) < 0.22)
    obstacle = inside & (xyz[:, 2] >= 0.22) & (xyz[:, 2] <= 2.3)
    grid = np.zeros((600, 600), np.uint8)
    for index, region in enumerate((road, obstacle), 1):
        selected = cells[region]
        grid[selected[:, 1], selected[:, 0]] = index
    return grid


def run(home, output, token):
    import studio_models

    frames = nusc_frames(home / "datasets/nuscenes-mini/raw", "v1.0-mini", None, None)
    number, frame = next(
        ((i, f) for i, f in enumerate(frames, 1) if token in (f["sample_token"], f"frame-{i}")), (None, None)
    )
    if frame is None:
        raise ValueError("Frame is missing from nuScenes Mini")
    segment, cache, weights = model(home)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        result = Path(folder) / "result"
        result.mkdir()
        masks, views = [], []
        for i, camera in enumerate(frame["cameras"]):
            data = Path(camera["image"]).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), 1)
            mask, ms = cached_mask(cache, segment, image, data)
            masks.append(mask)
            views.append(dict(name=camera["camera_id"], ms=ms))
            overlay = image.copy()
            overlay[mask == 0] = [180, 190, 27]
            overlay[mask == 1] = [205, 120, 73]
            overlay[mask >= 11] = [50, 140, 255]
            combined = cv2.addWeighted(overlay, 0.46, image, 0.54, 0.0)
            (result / f"mask-{i}.png").write_bytes(cv2.imencode(".png", mask)[1].tobytes())
            (result / f"view-{i}.jpg").write_bytes(cv2.imencode(".jpg", combined)[1].tobytes())
        root = home / "surround-semantics"
        points = np.fromfile(frame["lidar"], dtype="<f4").reshape(-1, 5)[:, :3]
        xyz = ego_points(points, frame)
        truth = None
        diagnostics = {}
        if (root / "lidarseg-mini.tar.bz2").is_file():
            truth = annotations(root)[frame["frame"]]
            errors = []
            counts = compare(points, frame["cameras"], masks, truth, errors=errors, diagnostics=diagnostics)
            for i, (matrix, (xy, expected, predicted)) in enumerate(zip(counts, errors, strict=True)):
                views[i]["scores"] = metrics(matrix)
                image = cv2.imdecode(np.fromfile(frame["cameras"][i]["image"], dtype=np.uint8), 1)
                for k in range(3):
                    overlay = image.copy()
                    for selected, color in ((predicted == k, (0, 190, 255)), (expected == k, (220, 60, 245))):
                        for x, y in xy[selected]:
                            cv2.circle(overlay, (x, y), 4, color, -1)
                    (result / f"errors-{i}-{k}.jpg").write_bytes(cv2.imencode(".jpg", overlay)[1].tobytes())
        grid = paint(frame, masks, points=points, xyz=xyz)
        # Use the same closest-pixel and optical-axis selection with or without labels.
        if truth is None:
            classes, selected, _ = point_predictions(points, frame["cameras"], masks)
            diagnostics["road"] = (selected >= 0) & (classes == 0)
        capture = preview(xyz, diagnostics["road"], truth)
        (result / "near-field.json").write_text(json.dumps(capture, allow_nan=False, separators=(",", ":")))
        (result / "cells.png").write_bytes(cv2.imencode(".png", grid)[1].tobytes())
        plot = np.array([[30, 22, 14], [180, 215, 29], [57, 151, 247]], np.uint8)[grid]
        cv2.arrowedLine(plot, (300, 308), (300, 290), (255, 255, 255), 3, tipLength=0.35)
        (result / "map.png").write_bytes(cv2.imencode(".png", plot)[1].tobytes())
        report = dict(
            type="SurroundSemantics",
            schema_version=1,
            sample=frame["sample_token"],
            frame=number,
            scene=frame["scene"],
            cameras=views,
            revision=studio_models.HF_REVISION,
            weights=weights,
            resolution_m=0.1,
            near_field=True,
            counts=np.bincount(grid.ravel(), minlength=3).tolist(),
        )
        (result / "report.json").write_text(json.dumps(report))
        result.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample")
    mode.add_argument("--evaluate", choices=("scenes", "all"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.home, args.output, args.evaluate)
    else:
        run(args.home, args.output, args.sample)

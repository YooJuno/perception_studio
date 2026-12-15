"""SegFormer road semantics and measured LiDAR occupancy for one six-camera keyframe."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import cv2
import numpy as np

if __package__:
    from .perception_data import nusc_frames
else:
    from perception_data import nusc_frames


def paint(frame, masks):
    points = np.fromfile(frame["lidar"], dtype="<f4").reshape(-1, 5)[:, :3]
    mount = np.linalg.solve(frame["world_from_ego"], frame["world_from_lidar"])
    xyz = points @ mount[:3, :3].T + mount[:3, 3]
    votes = np.zeros(len(points), dtype=np.uint8)
    for camera, mask in zip(frame["cameras"], masks, strict=True):
        pose = np.asarray(camera["T_camera_source"])
        local = points @ pose[:3, :3].T + pose[:3, 3]
        indices = np.flatnonzero(local[:, 2] > 0.5)
        uv = local[indices] @ np.asarray(camera["K"]).T
        xy = np.rint(uv[:, :2] / uv[:, 2:]).astype(int)
        valid = ((xy >= 0) & (xy < camera["image_size"])).all(1)
        labels = mask[xy[valid, 1], xy[valid, 0]]
        votes[indices[valid]] |= np.where(labels == 0, 1, 2).astype(np.uint8)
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
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/vision/python"))
    import studio_models

    frames = nusc_frames(home / "datasets/nuscenes-mini/raw", "v1.0-mini", None, None)
    number, frame = next(
        ((i, f) for i, f in enumerate(frames, 1) if token in (f["sample_token"], f"frame-{i}")), (None, None)
    )
    if frame is None:
        raise ValueError("Frame is missing from nuScenes Mini")
    studio_models.install_model("segformer_b0_cityscapes")
    segment = studio_models.SegFormerSegmentation()
    with TemporaryDirectory(dir=output.parent) as folder:
        result = Path(folder) / "result"
        result.mkdir()
        masks, views = [], []
        for i, camera in enumerate(frame["cameras"]):
            image = cv2.imdecode(np.fromfile(camera["image"], dtype=np.uint8), 1)
            mask, meta = segment.predict(image)
            masks.append(mask)
            views.append(dict(name=camera["camera_id"], ms=meta["processing_ms"]))
            overlay = image.copy()
            overlay[mask == 0] = [180, 190, 27]
            overlay[mask == 1] = [205, 120, 73]
            overlay[mask >= 11] = [50, 140, 255]
            combined = cv2.addWeighted(overlay, 0.46, image, 0.54, 0.0)
            (result / f"mask-{i}.png").write_bytes(cv2.imencode(".png", mask)[1].tobytes())
            (result / f"view-{i}.jpg").write_bytes(cv2.imencode(".jpg", combined)[1].tobytes())
        grid = paint(frame, masks)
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
            weights=meta["weights_sha256"],
            resolution_m=0.1,
            counts=np.bincount(grid.ravel(), minlength=3).tolist(),
        )
        (result / "report.json").write_text(json.dumps(report))
        result.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("home", type=Path)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.home, args.output, args.sample)

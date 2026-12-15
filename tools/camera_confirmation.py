"""Confirm nuScenes LiDAR detections with independently detected camera boxes."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from . import fusion_comparison as fusion
    from .perception_data import write_recording
else:
    import fusion_comparison as fusion
    from perception_data import write_recording

CORNERS = np.array(list(product((-.5, .5), repeat=3)))
MIN_IOU = .30


def image_box(box, camera):
    x, y, z, w = box["orientation_xyzw"]
    rotation = np.array(fusion.nusc._rotation_matrix(fusion.nusc._quaternion([w, x, y, z], "box"))).reshape(3, 3)
    corners = (CORNERS * box["size"]) @ rotation.T + box["center"]
    transform = np.asarray(camera["T_camera_source"])
    xyz = corners @ transform[:3, :3].T + transform[:3, 3]
    if not np.isfinite(xyz).all() or np.min(xyz[:, 2]) <= .1:
        return None
    uv = xyz @ np.asarray(camera["K"]).T
    pixels = (uv[:, :2] / uv[:, 2:]).clip(0, camera["image_size"])
    lo, hi = pixels.min(0), pixels.max(0)
    return None if (hi - lo < 2).any() else np.r_[lo, hi]


def overlap(a, b):
    b = np.asarray(b)
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(common / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - common))


def associate(boxes, camera, detections):
    """One-to-one matches per view, independent of the dataset ground truth."""
    pairs = []
    for i, box in enumerate(boxes):
        projected = image_box(box, camera)
        if projected is None:
            continue
        for j, obj in enumerate(detections):
            category = "pedestrian" if obj["class_name"] == "person" else obj["class_name"]
            if category != box["class_name"]:
                continue
            iou = overlap(projected, obj["bbox_xyxy"])
            if iou >= MIN_IOU:
                pairs.append((iou, i, j))
    taken, matches = set(), {}
    for iou, i, j in sorted(pairs, reverse=True):
        if j in taken or i in matches:
            continue
        taken.add(j)
        matches[i] = dict(camera=camera["camera_id"], iou=iou, score=detections[j]["confidence"],
                          bounds=detections[j]["bbox_xyxy"])
    return matches


def confirm(frames, report, detect):
    evidence = {}
    for index, frame in enumerate(frames, 1):
        row = report["frames"][frame["frame"]]
        boxes = row["lidar"]["boxes"]
        views = {}
        for camera in frame["cameras"]:
            matches = associate(boxes, camera, detect(frame, camera))
            for i, match in matches.items():
                views.setdefault(i, []).append(match)
        # Retain the original 3D geometry and confidence. Recompute label matches on this subset.
        kept = [{k: v for k, v in boxes[i].items() if k != "false_positive"} for i in sorted(views)]
        evidence[frame["frame"]] = {boxes[i]["id"]: hits for i, hits in views.items()}
        row["fusion"] = fusion.compare(frame, kept, row["dataset"], report["score_threshold"])
        print(f"Camera confirmation {index}/{len(frames)}", flush=True)
    report["sources"]["fusion"] = report["sources"]["lidar"] + " + YOLOX-s"
    report["summary"] = fusion.summarize_report(report["frames"], ("lidar", "fusion"))
    return evidence


def preview_index(frames, report, evidence):
    # Prefer varied front-camera detections. Never use evaluation labels to select a view.
    def score(index):
        token = frames[index]["frame"]
        boxes = report["frames"][token]["fusion"]["boxes"]
        counts = Counter(box["class_name"] for box in boxes
                         if any(m["camera"] == "CAM_FRONT" for m in evidence[token][box["id"]]))
        return min(counts["pedestrian"], 5) + min(counts["car"], 3), len(counts)
    return max(range(len(frames)), key=score)


def publish(output, frames, report, evidence, weights):
    if output.exists():
        raise FileExistsError("Choose a new destination for camera confirmation")
    report.setdefault("provenance", {})["camera_confirmation"] = dict(camera="YOLOX-s", sha256=weights,
        minimum_iou=MIN_IOU, score="unchanged LiDAR confidence", matches="camera_matches.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        fusion.write_json(stage / "camera_matches.json", evidence)
        fusion.write_json(stage / "report.json", report)
        write_recording(stage, frames)
        (stage / "preview-frame.txt").write_text(str(preview_index(frames, report, evidence)))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    args = parser.parse_args()
    args.release = args.scene = None
    frames, plan = fusion.comparison_input(args)
    report, modes = fusion.read_existing_comparison(args.report, frames, plan["release"])
    if tuple(modes) != ("lidar",):
        raise ValueError("Open a single LiDAR-only result first")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/vision/python"))
    import studio_models
    studio_models.install_model("yolox_s")
    model = studio_models.YoloXDetector()

    def detect(frame, camera):
        image = cv2.imread(camera["image"])
        if image is None or list(image.shape[1::-1]) != list(camera["image_size"]):
            raise ValueError("Missing or resized camera image")
        return model.predict(image)[0]

    evidence = confirm(frames, report, detect)
    publish(args.output, frames, report, evidence, studio_models.MODEL_REGISTRY["yolox_s"]["artifacts"][0]["sha256"])


if __name__ == "__main__":
    main()

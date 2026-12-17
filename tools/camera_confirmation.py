"""Use independent camera detections to confirm or recover recorded LiDAR boxes."""
import argparse
from collections import Counter
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

if __package__:
    from . import fusion_comparison as fusion
    from .av2_detection_review import RANGES_M as AV2_RANGES_M, read_inputs as read_av2_inputs
    from .camera_cuboid_projection import image_box
    from .perception_data import write_recording
else:
    import fusion_comparison as fusion
    from av2_detection_review import RANGES_M as AV2_RANGES_M, read_inputs as read_av2_inputs
    from camera_cuboid_projection import image_box
    from perception_data import write_recording

MIN_IOU = .30
LIDAR_BASELINE_SCORE = .35
LIDAR_RECOVERY_SCORE = .15
CAMERA_RECOVERY_SCORE = .50


def overlap(a, b):
    b = np.asarray(b)
    common = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(common / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - common))


def associate(boxes, camera, detections, projected=None, *, prefer_above=None):
    """One-to-one matches per view, independent of the dataset ground truth."""
    pairs = []
    footprints = [image_box(box, camera) for box in boxes] if projected is None else projected
    for i, footprint in enumerate(footprints):
        if footprint is None:
            continue
        box = boxes[i]
        for j, obj in enumerate(detections):
            category = "pedestrian" if obj["class_name"] == "person" else obj["class_name"]
            if category != box["class_name"]:
                continue
            iou = overlap(footprint, obj["bbox_xyxy"])
            if iou >= MIN_IOU:
                priority = prefer_above is not None and box["confidence"] >= prefer_above
                pairs.append((priority, iou, i, j))
    taken, matches = set(), {}
    for _, iou, i, j in sorted(pairs, reverse=True):
        if j in taken or i in matches:
            continue
        taken.add(j)
        matches[i] = dict(camera=camera["camera_id"], iou=iou, score=detections[j]["confidence"],
                          bounds=detections[j]["bbox_xyxy"])
    return matches


def confirm(frames, report, detect, *, recover=False):
    ranges = AV2_RANGES_M if report["dataset"] == "argoverse2" else fusion.CLASS_RANGE_M
    scope = report["summary"].get("scope")
    if recover and (report["dataset"] != "nuscenes" or not 0 <= report["score_threshold"] <= LIDAR_RECOVERY_SCORE):
        raise ValueError("Open a nuScenes LiDAR-only comparison with candidates down to score 0.15")
    evidence = {}
    inferred_views = 0
    recovered = 0
    for index, frame in enumerate(frames, 1):
        row = report["frames"][frame["frame"]]
        boxes = row["lidar"]["boxes"]
        if recover:
            boxes = [box for box in boxes if box["confidence"] >= LIDAR_RECOVERY_SCORE]
            row["lidar"] = fusion.compare(frame, boxes, row["dataset"], LIDAR_BASELINE_SCORE, ranges)
        views = {}
        for camera in frame["cameras"]:
            projected = [image_box(box, camera) for box in boxes]
            if all(footprint is None for footprint in projected):
                continue
            detections = detect(frame, camera)
            if recover:
                detections = [obj for obj in detections if obj["confidence"] >= CAMERA_RECOVERY_SCORE]
            matches = associate(boxes, camera, detections, projected,
                                prefer_above=LIDAR_BASELINE_SCORE if recover else None)
            inferred_views += 1
            for i, match in matches.items():
                views.setdefault(i, []).append(match)
        kept = []
        for i, box in enumerate(boxes):
            hits = views.get(i)
            baseline = recover and box["confidence"] >= LIDAR_BASELINE_SCORE
            if not hits and not baseline:
                continue
            candidate = dict(box, camera_evidence=hits) if hits else box
            if recover and not baseline:
                candidate["camera_recovered"] = True
                recovered += 1
            kept.append(candidate)
        evidence[frame["frame"]] = {boxes[i]["id"]: hits for i, hits in views.items()}
        row["fusion"] = fusion.compare(frame, kept, row["dataset"], report["score_threshold"], ranges)
        if index == 1 or index % 10 == 0 or index == len(frames):
            task = "Camera + LiDAR recovery" if recover else "Camera confirmation"
            print(f"{task} {index}/{len(frames)}", flush=True)
    report["sources"]["fusion"] = report["sources"]["lidar"] + " + YOLOX-s" + (" recovery" if recover else "")
    modes = tuple(name for name in fusion.DETECTOR_SOURCES if name in report["sources"])
    report["summary"] = fusion.summarize_report(report["frames"], modes, ranges)
    if scope:
        report["summary"]["scope"] = scope
    provenance = report.setdefault("provenance", {})
    if recover:
        provenance.pop("official_evaluation", None)
        provenance["camera_lidar_recovery"] = {
            "inferred_views": inferred_views, "added_boxes": recovered,
            "lidar_baseline_score": LIDAR_BASELINE_SCORE, "minimum_lidar_score": LIDAR_RECOVERY_SCORE,
            "minimum_camera_score": CAMERA_RECOVERY_SCORE}
    else:
        provenance["camera_confirmation"] = {"inferred_views": inferred_views}
    return evidence


def preview_index(frames, report, evidence):
    # Prefer varied front-camera detections. Never use evaluation labels to select a view.
    def score(index):
        token = frames[index]["frame"]
        front = "ring_front_center" if frames[index].get("dataset") == "argoverse2" else "CAM_FRONT"
        boxes = report["frames"][token]["fusion"]["boxes"]
        visible = [box for box in boxes if any(m["camera"] == front for m in evidence[token].get(box["id"], ()))]
        counts = Counter(box["class_name"] for box in visible)
        recovered = sum(box.get("camera_recovered", False) for box in visible)
        return recovered, min(counts["pedestrian"], 5) + min(counts["car"], 3), len(counts)
    return max(range(len(frames)), key=score)


def publish(output, frames, report, evidence, weights, *, recover=False):
    if output.exists():
        raise FileExistsError("Choose a new destination for camera confirmation")
    job = "camera_lidar_recovery" if recover else "camera_confirmation"
    report["provenance"][job].update(camera="YOLOX-s", sha256=weights,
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


def load_comparison(args):
    source = args.recording.resolve(strict=True)
    manifest = source / "frames.jsonl" if source.is_dir() else source
    receipt = manifest.parent / "import.json"
    if receipt.is_file() and fusion.read_json(receipt).get("type") == "Argoverse2Import":
        _, frames, checksum = read_av2_inputs(manifest)
        report, modes = fusion.read_existing_comparison(args.report, frames, "sensor-val", dataset="argoverse2")
        if (modes not in (("lidar",), ("lidar", "candidate")) or
                report.get("provenance", {}).get("prepared_sha256") != checksum):
            raise ValueError("Open a LiDAR model comparison built from this AV2 recording.")
        for frame in frames:
            for key in ("lidar", "cloud"):
                frame[key] = str(fusion.sensor_path(manifest, frame[key]))
            for camera in frame["cameras"]:
                camera["image"] = str(fusion.sensor_path(manifest, camera["image"]))
        report["show_detector_names"] = True
        return frames, report
    args.release = args.scene = None
    frames, plan = fusion.comparison_input(args)
    report, modes = fusion.read_existing_comparison(args.report, frames, plan["release"])
    if modes != ("lidar",):
        raise ValueError("Open a single LiDAR-only result first")
    return frames, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--recover-low-score", action="store_true")
    args = parser.parse_args()
    frames, report = load_comparison(args)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules/vision/python"))
    import studio_models
    studio_models.install_model("yolox_s")
    model = studio_models.YoloXDetector()

    def detect(frame, camera):
        image = cv2.imread(camera["image"])
        if image is None or list(image.shape[1::-1]) != list(camera["image_size"]):
            raise ValueError("Missing or resized camera image")
        return model.predict(image)[0]

    evidence = confirm(frames, report, detect, recover=args.recover_low_score)
    weights = studio_models.MODEL_REGISTRY["yolox_s"]["artifacts"][0]["sha256"]
    publish(args.output, frames, report, evidence, weights, recover=args.recover_low_score)


if __name__ == "__main__":
    def cancel(_number, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, cancel)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Camera confirmation cancelled.")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        sys.exit(f"Camera confirmation: {error}")

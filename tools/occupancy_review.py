"""Review audited original Occupancy predictions, including an evaluation still running."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

if __package__:
    from .cvt_occ_inference import replace_json, read_json, sha256
    from .occ3d_inputs import ground_truth_scene, safe_asset
    from .research_results import OCC_CLASSES, occupancy_labels, occupancy_metrics, records
else:
    from cvt_occ_inference import replace_json, read_json, sha256
    from occ3d_inputs import ground_truth_scene, safe_asset
    from research_results import OCC_CLASSES, occupancy_labels, occupancy_metrics, records


COLORS = np.array([[(71 * i + 55) % 200 + 45, (31 * i + 15) % 180 + 55,
                    (101 * i + 82) % 180 + 65] for i in range(18)], dtype=np.uint8)
BACKGROUND = np.array([23, 29, 38], dtype=np.uint8)
ERROR_COLORS = {"correct": [57, 151, 119], "extra": [239, 106, 94],
                "missed": [81, 169, 244], "wrong_class": [242, 188, 74]}


def observed_errors(prediction, labels, mask):
    """Counts use every observed voxel; unknown space never becomes a free-space label."""
    occupancy_labels(prediction)
    occupancy_labels(labels)
    if mask.shape != labels.shape or np.any((mask != 0) & (mask != 1)):
        raise ValueError("Use the original binary camera visibility mask")
    visible = mask.astype(bool)
    occupied = labels != 17
    predicted = prediction != 17
    return {"correct": visible & occupied & (prediction == labels),
            "extra": visible & ~occupied & predicted,
            "missed": visible & occupied & ~predicted,
            "wrong_class": visible & occupied & predicted & (prediction != labels)}


def top_labels(labels, mask):
    # XYZ grid -> screen with ego forward (+X) up and left (+Y) left.
    visible = mask.astype(bool) & (labels != 17)
    z = np.where(visible, np.arange(labels.shape[2])[None, None, :], -1).max(2)
    selected = labels[np.arange(labels.shape[0])[:, None], np.arange(labels.shape[1])[None, :], np.maximum(z, 0)]
    image = COLORS[selected].copy()
    image[z < 0] = BACKGROUND
    return image[::-1, ::-1]


def render_comparison(prediction, labels, mask):
    import cv2
    errors = observed_errors(prediction, labels, mask)
    error_image = np.broadcast_to(BACKGROUND, (*labels.shape[:2], 3)).copy()
    # A column may contain multiple voxel errors; prioritize errors over correct cells.
    for key in ("correct", "extra", "missed", "wrong_class"):
        error_image[errors[key].any(2)] = ERROR_COLORS[key]
    panels = [top_labels(prediction, mask), top_labels(labels, mask), error_image[::-1, ::-1]]
    canvas = np.full((470, 1260, 3), BACKGROUND, dtype=np.uint8)
    for index, (title, image) in enumerate(zip(("Model prediction", "Dataset labels", "Voxel errors"), panels)):
        x = index * 420 + 10
        cv2.putText(canvas, title, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (238, 244, 250), 1, cv2.LINE_AA)
        canvas[40:440, x:x + 400] = cv2.resize(image, (400, 400), interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(canvas, (x + 200, 240), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 12, 1)
    cv2.putText(canvas, "Camera-visible voxels only | Top view: forward up, left to the left | 80 x 80 m",
                (10, 460), cv2.FONT_HERSHEY_SIMPLEX, .5, (190, 207, 224), 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)


def project(points, camera, width, height):
    # T_camera_source already accounts for each camera's capture-time ego pose.
    transform = np.asarray(camera["T_camera_source"], dtype=float)
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    xyz = xyz[xyz[:, 2] > .1]
    pixels = xyz @ np.asarray(camera["K"]).T
    xy = pixels[:, :2] / pixels[:, 2:] * np.array([width, height]) / camera["image_size"]
    visible = np.all((xy >= 0) & (xy < [width, height]), axis=1)
    return xy[visible].astype(int), xyz[visible, 2]


def render_cameras(frame, expected_hashes, points=None):
    import cv2
    order = ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
    cameras = {camera["camera_id"]: camera for camera in frame["cameras"]}
    canvas = np.full((540, 1260, 3), BACKGROUND[::-1], dtype=np.uint8)
    for index, name in enumerate(order):
        camera = cameras[name]
        path = Path(camera["image"])
        if sha256(path) != expected_hashes[str(path)]:
            raise ValueError("The review camera differs from the model's audited original image")
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot decode an original input camera")
        x, y = (index % 3) * 420, (index // 3) * 270
        cv2.putText(canvas, name, (x + 10, y + 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (232, 239, 246), 1, cv2.LINE_AA)
        tile = cv2.resize(image, (420, 236), interpolation=cv2.INTER_AREA)
        if points is not None:
            if list(image.shape[1::-1]) != camera["image_size"]:
                raise ValueError("Camera resolution differs from the calibration.")
            xy, depth = project(points, camera, 420, 236)
            nearest = np.full(tile.shape[:2], np.inf)
            np.minimum.at(nearest, (xy[:, 1], xy[:, 0]), depth)
            active = np.isfinite(nearest)
            if active.any():
                intensity = np.clip(220 - nearest[active] * 4, 32, 220).astype(np.uint8)
                tile[active] = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO).reshape(-1, 3)
        canvas[y + 30:y + 266, x:x + 420] = tile
    return canvas


def export(args):
    import cv2
    report = read_json(args.run / "evaluation.json")
    provenance = read_json(args.run / "provenance.json")
    prepared = read_json(args.prepared / "provenance.json")
    if (report.get("type") != "CVTOccMiniEvaluation" or provenance.get("type") != "CVTOccOriginalRun"
            or provenance["identity"]["prepared_sha256"] != sha256(args.prepared / "provenance.json")
            or provenance["identity"]["labels_sha256"] != sha256(args.labels / "provenance.json")):
        raise ValueError("Choose the original run and the same audited inputs/labels")
    frames = {frame["sample_token"]: frame for frame in records(args.recording / "frames.jsonl")}
    label_provenance = read_json(args.labels / "provenance.json")
    args.output.mkdir(parents=True, exist_ok=True)
    current_path = args.output / "review.json"
    current = read_json(current_path) if current_path.exists() else {}
    identity = {"run_sha256": sha256(args.run / "provenance.json"), "recording_sha256": sha256(args.recording / "frames.jsonl")}
    if current and current.get("identity") != identity:
        raise ValueError("Choose a new review folder for a different model run or recording")
    cached = {row["sample_token"]: row for row in current.get("frames", [])}
    rows = []
    for result in report["frames"]:
        token = result["sample_token"]
        frame = frames[token]
        label_name = f"gts/{frame['scene']}/{token}/labels.npz"
        safe_asset(label_name)
        if sha256(args.labels / label_name) != label_provenance["artifacts"][label_name]:
            raise ValueError("An audited occupancy label changed after evaluation")
        prediction_path = args.run / "predictions" / (token + ".npy")
        if sha256(prediction_path) != result["prediction_sha256"]:
            raise ValueError("An original prediction changed after evaluation")
        row = cached.get(token)
        if row and row["prediction_sha256"] == result["prediction_sha256"]:
            for path in row["artifacts"]:
                safe_asset(path)
                (args.output / path).resolve().relative_to(args.output.resolve())
            if all(sha256(args.output / path) == checksum for path, checksum in row["artifacts"].items()):
                rows.append(row)
                continue
        # Reuse the strict time/pose and original-label integrity checks used for native 3D labels.
        ground_truth_scene(args.recording, args.labels, token)
        if frame["timestamp_ns"] != result["timestamp_ns"]:
            raise ValueError("Prediction and original recording timestamps differ")
        prediction = np.load(prediction_path, allow_pickle=False)
        labels_path = args.labels / label_name
        with np.load(labels_path, allow_pickle=False) as source:
            labels, mask = source["semantics"], source["mask_camera"]
        metrics = occupancy_metrics(prediction, labels, mask)
        observed = mask.astype(bool)
        counts = np.bincount(prediction[observed].astype(np.int32) * 18 + labels[observed], minlength=324).reshape(18, 18)
        if not np.array_equal(counts, np.asarray(result["count_matrix"])):
            raise ValueError("Independent full-grid review does not match the original model evaluator")
        images = {"comparison": render_comparison(prediction, labels, mask),
                  "cameras": render_cameras(frame, prepared["dataset"]["camera_sha256"])}
        artifacts = {}
        for name, image in images.items():
            relative = f"images/{token}-{name}.png"
            destination = args.output / relative
            destination.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(prefix=".occ-image-", dir=args.output) as temporary:
                staged = Path(temporary) / "image.png"
                if not cv2.imwrite(str(staged), image):
                    raise ValueError("Cannot save an occupancy review image")
                staged.replace(destination)
            artifacts[relative] = sha256(destination)
        errors = observed_errors(prediction, labels, mask)
        rows.append({"sample_token": token, "scene": frame["scene"], "frame_id": frame["frame"],
                     "timestamp_ns": frame["timestamp_ns"], "miou": metrics["miou"],
                     "class_iou": metrics["semantic_iou"], "camera_visible_voxels": metrics["visible_voxels"],
                     "errors": {key: int(value.sum()) for key, value in errors.items()},
                     "prediction_sha256": result["prediction_sha256"], "artifacts": artifacts,
                     "comparison": f"images/{token}-comparison.png", "cameras": f"images/{token}-cameras.png"})
        print(f"Reviewed {len(rows)}/{report['samples']} {token}", flush=True)
    document = {"type": "OccupancyReview", "schema_version": 1, "identity": identity,
                "model": "BEVFormer-Occ (CVT-Occ baseline)", "status": report["status"],
                "samples": report["samples"], "expected_samples": report["expected_samples"],
                "complete_split": report["complete_split"], "miou": report["miou_nonfree"],
                "class_iou": report["class_iou"], "forward_ms": report["forward_ms"],
                "labels_source": read_json(args.labels / "provenance.json")["source"],
                "classes": [{"name": name, "color_rgb": color.tolist()} for name, color in zip(OCC_CLASSES, COLORS)],
                "error_colors": ERROR_COLORS, "frames": rows}
    replace_json(current_path, document)
    return report["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "prepared", "labels", "recording", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--watch", action="store_true", help="Publish new completed frames while the original evaluation runs")
    args = parser.parse_args()
    try:
        previous = None
        while True:
            modified = (args.run / "evaluation.json").stat().st_mtime_ns
            if modified != previous:
                status = export(args)
                previous = modified
                if not args.watch or status != "running":
                    break
            time.sleep(2)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Occupancy review: {error}\n")


if __name__ == "__main__":
    main()

"""Compare poses on the same 14 BOP objects using annotated masks or pixel-selected proposals."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import subprocess
from foundationpose_inputs import digest


# The same captures and visible instances used for the mask-method comparison.
CASES = (
    ("itodd", "000001", "default", 206, 1, 15),
    ("itodd", "000001", "default", 562, 0, 11),
    ("lmo", "000002", "default", 300, 7, 12),
    ("lmo", "000002", "default", 900, 6, 11),
    ("tless", "000001", "default", 126, 0, 2),
    ("tless", "000001", "default", 378, 3, 30),
    ("xyzibd", "000030", "photoneo", 12, 2, 5),
    ("xyzibd", "000030", "photoneo", 37, 0, 5),
    ("xyzibd", "000030", "realsense", 12, 0, 5),
    ("xyzibd", "000030", "realsense", 37, 0, 5),
    ("xyzibd", "000030", "xyz", 12, 8, 5),
    ("xyzibd", "000030", "xyz", 37, 0, 5),
    ("ycbv", "000048", "default", 151, 4, 20),
    ("ycbv", "000048", "default", 451, 3, 19),
)


def target_pixel(root, selected, instance, image):
    sensor = selected["sensor"]
    suffix = "" if sensor == "default" else f"_{sensor}"
    path = root / selected["split"] / selected["scene"] / f"scene_gt_info{suffix}.json"
    info = json.loads(path.read_text())[str(image)][instance]
    x, y, width, height = info["bbox_obj"]
    if width <= 0 or height <= 0:
        raise ValueError("Target has no projected CAD bounds")
    return x + (width - 1) // 2, y + (height - 1) // 2


def evaluate(app, root, output, case, views, segmentation=None, point_prompt=False, backend="onnx-cpu"):
    name, scene, sensor, image, instance, object_id = case
    metadata = dict(name=name, scene=scene, sensor=sensor, image=image, instance=instance, object_id=object_id)
    try:
        view = next(v for v in views[name] if v["scene"] == scene and v["sensor"] == sensor and image in v["image_ids"])
        command = [app, "--bop", root / name, "--view", str(view["view"]), "--image", str(image), "--instance",
                   str(instance), "--foundationpose", "--foundationpose-backend", backend]
        if segmentation:
            x, y = target_pixel(root / name, view, instance, image)
            mode = "--prompt-pixel" if point_prompt else "--target-pixel"
            command += ["--segmentation", segmentation, "--model", str(object_id), mode, f"{x},{y}"]
        result = json.loads(subprocess.check_output(command, text=True, stderr=subprocess.PIPE, timeout=280))
        if any(result["dataset"][key] != value for key, value in metadata.items()):
            raise ValueError("Selected case does not match the fixed benchmark")
        path = output / f"{name}-{scene}-{sensor}-{image}-{instance}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        row = {**metadata, "report": path.name, "pcl": metrics(result["pose_comparison"]["pcl"]),
               "foundationpose": metrics(result)}
        if not segmentation:
            row["mask_iou"] = 1.0
            row["mask_policy"] = "the same visible annotation for both pose estimators"
        if "inference" in result:
            row["inputs"] = result["inference"].get("inputs")
            row["provenance"] = result["inference"].get("provenance")
        if segmentation:
            row.update(target_pixel=result["target_pixel"], candidate=result["dataset"].get("candidate"),
                       mask_iou=result["mask_iou"], segmentation_ms=result["segmentation"]["elapsed_ms"])
        return row
    except (StopIteration, KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", "")
        if isinstance(detail, bytes):
            detail = detail.decode(errors="replace")
        return {**metadata, "error": (detail or "").strip() or str(error) or "Capture unavailable"}


def metrics(report):
    values = {"within_20mm_15deg": report["within_20mm_15deg"], "wall_ms": report["wall_ms"]}
    if "reference" in report:
        reference = report["reference"]
        values["position_mm"] = 1000 * reference.get("symmetry_translation_error_m", reference["translation_error_m"])
        values["rotation_deg"] = reference.get("symmetry_rotation_error_deg", reference["rotation_error_deg"])
    else:
        values["error"] = report["object"].get("error", report["object"]["status"])
    if "inference" in report:
        values["register_ms"] = report["inference"]["register_ms"]
    return values


def summarize(results, method):
    entries = [row[method] for row in results if method in row]
    measured = [row for row in entries if "position_mm" in row]
    return {
        "total": len(results),
        "measured": len(measured),
        "failed": len(results) - len(measured),
        "within_20mm_15deg": sum(row["within_20mm_15deg"] for row in entries),
        "median_position_mm": median([row["position_mm"] for row in measured]) if measured else None,
        "median_rotation_deg": median([row["rotation_deg"] for row in measured]) if measured else None,
        "median_wall_ms": median([row["wall_ms"] for row in measured]) if measured else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2))
    parser.add_argument("--segmentation", choices=("depth", "efficient-sam", "sam2.1-tiny", "sam2.1-meta-tiny"))
    parser.add_argument("--point-prompt", action="store_true")
    parser.add_argument("--backend", choices=("onnx-cpu", "nvidia-cuda"), default="onnx-cpu")
    args = parser.parse_args()
    if args.point_prompt and args.segmentation not in ("sam2.1-tiny", "sam2.1-meta-tiny"):
        parser.error("--point-prompt requires a SAM 2.1 segmentation backend")
    app = args.app.resolve()
    app_digest = digest(app)
    repository = Path(__file__).resolve().parents[3]
    source_hashes = {str(path.relative_to(repository)): digest(path) for path in (
        *sorted((repository / "src").glob("industrial*.*")),
        *sorted((repository / "tools/industrial/python").glob("*.py")),
        repository / "include/perception/industrial.hpp")}
    args.output.mkdir(parents=True, exist_ok=True)
    views = {}
    for name in dict.fromkeys(case[0] for case in CASES):
        try:
            views[name] = json.loads(subprocess.check_output([app, "--bop", args.dataset_root / name],
                                                          stderr=subprocess.PIPE, timeout=60))
        except (OSError, ValueError, subprocess.SubprocessError):
            views[name] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = [pool.submit(evaluate, app, args.dataset_root, args.output, case, views, args.segmentation,
                            args.point_prompt, args.backend) for case in CASES]
        results = []
        for future in rows:
            result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    summary = {"backend": args.backend, "app_sha256": app_digest, "source_sha256": source_hashes, "concurrent_jobs": args.jobs,
               "pcl": summarize(results, "pcl"),
               "foundationpose": summarize(results, "foundationpose")}
    try:
        revision = subprocess.check_output(["git", "-C", repository, "rev-parse", "HEAD"], text=True).strip()
        changes = subprocess.check_output(["git", "-C", repository, "diff", "HEAD", "--"])
        summary["code"] = {"revision": revision, "working_tree_diff_sha256": hashlib.sha256(changes).hexdigest()}
    except (OSError, subprocess.SubprocessError):
        summary["code"] = {"revision": "unavailable", "reason": "not a git checkout"}
    # BOP has no sensor column. Keep each sensor in its own file with explicit metadata
    # so XYZ-IBD predictions can be replayed against the matching camera in the app.
    for name, sensor in dict.fromkeys((row["name"], row["sensor"]) for row in results):
        path = args.output / f"{name}-{sensor}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("scene_id", "im_id", "obj_id", "score", "R", "t", "time"))
            for row in results:
                if (row["name"], row["sensor"]) != (name, sensor) or "report" not in row:
                    continue
                report = json.loads((args.output / row["report"]).read_text())
                pose = report.get("object", {}).get("T_camera_object")
                if pose is None or "inference" not in report:
                    continue
                inference = report["inference"]
                rotation = " ".join(str(pose[i][j]) for i in range(3) for j in range(3))
                translation = " ".join(str(pose[i][3] * 1000) for i in range(3))
                writer.writerow((int(row["scene"]), row["image"], row["object_id"],
                                 inference["depth_inlier_score"], rotation, translation, inference["register_ms"] / 1000))
        Path(str(path) + ".meta.json").write_text(json.dumps({"dataset": name, "sensor": sensor,
            "pose_frame": "selected_sensor_camera", "backend": args.backend}, indent=2) + "\n")
    if args.segmentation:
        ious = [row["mask_iou"] for row in results if "mask_iou" in row]
        summary.update(segmentation=args.segmentation, selection="center of BOP projected CAD bounds as a target pixel",
                       masks_selected=sum(row.get("candidate") is not None for row in results),
                       mask_iou_median=median(ious) if ious else None, mask_iou_at_50_percent=sum(iou >= .5 for iou in ious))
        summary["mask_policy"] = "SAM point masks ranked by CAD size" if args.point_prompt else "existing mask covering pixel"
    (args.output / "summary.json").write_text(json.dumps({"summary": summary, "cases": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return int(any(summary[key]["failed"] for key in ("pcl", "foundationpose")))


if __name__ == "__main__":
    raise SystemExit(main())

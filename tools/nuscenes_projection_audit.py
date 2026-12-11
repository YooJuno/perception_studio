"""Audit prepared camera projections against the official nuScenes devkit."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

if __package__:
    from .perception_data import CAMERAS
    from .research_results import records
else:
    from perception_data import CAMERAS
    from research_results import records


MIN_DEPTH_M = 1.
PIXEL_TOLERANCE = .5
DEPTH_TOLERANCE_M = .005


def project_points(points, matrix, intrinsic, size):
    matrix = np.asarray(matrix, dtype=float)
    camera = points @ matrix[:3, :3].T + matrix[:3, 3]
    depth = camera[:, 2]
    pixels = camera @ np.asarray(intrinsic, dtype=float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = pixels[:, :2] / pixels[:, 2, None]
    visible = ((depth > MIN_DEPTH_M) & (xy[:, 0] > 1) & (xy[:, 0] < size[0] - 1) &
               (xy[:, 1] > 1) & (xy[:, 1] < size[1] - 1))
    return xy, depth, visible


def boundary(points, size):
    return ((points[:, 0] <= 1 + PIXEL_TOLERANCE) | (points[:, 0] >= size[0] - 1 - PIXEL_TOLERANCE) |
            (points[:, 1] <= 1 + PIXEL_TOLERANCE) | (points[:, 1] >= size[1] - 1 - PIXEL_TOLERANCE) |
            (points[:, 2] <= MIN_DEPTH_M + DEPTH_TOLERANCE_M))


def compare_reference(studio, reference, size):
    def close(a, b):
        return np.linalg.norm(a[:2] - b[:2]) <= PIXEL_TOLERANCE and abs(a[2] - b[2]) <= DEPTH_TOLERANCE_M

    excluded = 0
    if len(studio) != len(reference) or (len(studio) and (
            np.max(np.linalg.norm(studio[:, :2] - reference[:, :2], axis=1)) > PIXEL_TOLERANCE or
            np.max(np.abs(studio[:, 2] - reference[:, 2])) > DEPTH_TOLERANCE_M)):
        # Both projections retain scan order. Float rounding can move a sample across a clipping boundary.
        near_studio, near_reference = boundary(studio, size), boundary(reference, size)
        local_indices, reference_indices = [], []
        i = j = 0
        while i < len(studio) or j < len(reference):
            if i < len(studio) and j < len(reference) and close(studio[i], reference[j]):
                local_indices.append(i)
                reference_indices.append(j)
                i += 1
                j += 1
            elif i < len(studio) and near_studio[i]:
                i += 1
                excluded += 1
            elif j < len(reference) and near_reference[j]:
                j += 1
                excluded += 1
            else:
                raise ValueError(f"Devkit and Studio disagree on interior point {i}/{j}")
        studio, reference = studio[local_indices], reference[reference_indices]
    return {"reference_matched_points": len(studio), "reference_boundary_points": excluded,
            "max_sdk_pixel_error_px": float(np.linalg.norm(studio[:, :2] - reference[:, :2], axis=1).max(initial=0.)),
            "max_sdk_depth_error_m": float(np.abs(studio[:, 2] - reference[:, 2]).max(initial=0.))}


def summarize(views):
    skew = [abs(view["signed_skew_ms"]) for view in views]
    motion = [view["motion_p95_px"] for view in views if view["motion_p95_px"] is not None]
    return {"views": len(views), "abs_skew_p95_ms": float(np.percentile(skew, 95)),
            "max_abs_skew_ms": max(skew), "views_above_20ms": sum(value > 20. for value in skew),
            "views_above_50ms": sum(value > 50. for value in skew),
            "median_view_motion_p95_px": float(np.median(motion)) if motion else None,
            "max_view_motion_p95_px": max(motion, default=None),
            "reference_matched_points": sum(view["reference_matched_points"] for view in views),
            "reference_boundary_points": sum(view["reference_boundary_points"] for view in views),
            "max_sdk_pixel_error_px": max(view["max_sdk_pixel_error_px"] for view in views)}


def preview(destination, frame, camera, metrics, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    aligned, depth, aligned_visible = project_points(points, camera["T_camera_source"], camera["K"], camera["image_size"])
    same_time, _, same_time_visible = project_points(points, camera["T_camera_lidar_same_time"], camera["K"], camera["image_size"])
    keep = np.flatnonzero(aligned_visible & same_time_visible)
    keep = keep[::max(1, len(keep) // 2600)]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.75), facecolor="white")
    figure.subplots_adjust(left=.03, right=.97, bottom=.085, top=.76, wspace=.04)
    figure.text(.03, .913, f"{frame['scene']} · {camera['camera_id']}", fontsize=18, fontweight="bold", color="#192b42")
    figure.text(.03, .842, f"Camera vs. LiDAR {metrics['signed_skew_ms']:+.1f} ms  ·  "
                          f"LiDAR point shift P95 {metrics['motion_p95_px']:.1f} px", fontsize=10, color="#47576c")
    with Image.open(camera["image"]) as image:
        for axis, label, xy in zip(axes, ("Same-time assumption", "Exposure-time poses"), (same_time, aligned)):
            axis.imshow(image)
            axis.scatter(xy[keep, 0], xy[keep, 1], c=depth[keep], cmap="turbo_r", vmin=1, vmax=55,
                         s=2., alpha=.82, edgecolors="none")
            axis.set_xlim(0, image.width)
            axis.set_ylim(image.height, 0)
            axis.set_title(label, loc="left", fontsize=11)
            axis.axis("off")
    figure.savefig(destination, dpi=165)
    plt.close(figure)


def audit(dataset, recording, release, output, previews):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud

    sdk = NuScenes(version=release, dataroot=str(dataset), verbose=False)
    views = []
    preview_sources = {}
    camera_groups, scene_groups = defaultdict(list), defaultdict(list)
    frames = list(records(recording / "frames.jsonl"))
    if len({frame["frame"] for frame in frames}) != len(frames):
        raise ValueError("Prepared nuScenes recording contains repeated LiDAR captures")
    for frame in frames:
        sample = sdk.get("sample", frame["sample_token"])
        frame_token = frame["frame"]
        lidar = sdk.get("sample_data", frame_token)
        path = (dataset / lidar["filename"]).resolve()
        scene_name = sdk.get("scene", sample["scene_token"])["name"]
        if (sample["data"]["LIDAR_TOP"] != frame_token or frame["scene"] != scene_name
                or frame["timestamp_ns"] != lidar["timestamp"] * 1000
                or Path(frame["lidar"]).resolve() != path):
            raise ValueError(f"LiDAR capture does not match the devkit for {frame_token}")
        if len(frame["cameras"]) != len(CAMERAS) or {sensor["camera_id"] for sensor in frame["cameras"]} != set(CAMERAS):
            raise ValueError(f"Expected all six camera keyframes for {frame_token}")
        points = LidarPointCloud.from_file(str(path)).points[:3].T.astype(float)
        for camera in frame["cameras"]:
            sensor = camera["camera_id"]
            if "sample_data_token" not in camera or "T_camera_lidar_same_time" not in camera:
                raise ValueError("Re-index nuScenes with tools/perception_data.py to include camera timing metadata")
            token = camera["sample_data_token"]
            capture = sdk.get("sample_data", token)
            if (sample["data"][sensor] != token or camera["timestamp_ns"] != capture["timestamp"] * 1000 or
                    Path(camera["image"]).resolve() != (dataset / capture["filename"]).resolve()):
                raise ValueError(f"Camera capture does not match the devkit for {token}")
            size = camera["image_size"]
            xy, depth, mask = project_points(points, camera["T_camera_source"], camera["K"], size)
            reference_xy, reference_depth, image = sdk.explorer.map_pointcloud_to_image(frame_token, token, min_dist=MIN_DEPTH_M)
            with image:
                if list(image.size) != size:
                    raise ValueError(f"Reported image size differs from the devkit for {token}")
            comparison = compare_reference(np.column_stack((xy[mask], depth[mask])),
                                           np.column_stack((reference_xy[:2].T, reference_depth)), size)
            same_time_xy, _, same_time_mask = project_points(points, camera["T_camera_lidar_same_time"], camera["K"], size)
            same = mask & same_time_mask
            distance = np.linalg.norm(xy[same] - same_time_xy[same], axis=1)
            view = {"scene": frame["scene"], "frame": frame_token, "camera": sensor, "sample_data_token": token,
                    "signed_skew_ms": (camera["timestamp_ns"] - frame["timestamp_ns"]) / 1e6,
                    "common_visible_points": len(distance), "motion_p95_px": float(np.percentile(distance, 95)) if len(distance) else None,
                    **comparison}
            views.append(view)
            camera_groups[sensor].append(view)
            scene_groups[frame["scene"]].append(view)
            preview_sources[token] = (frame, camera)
    if not views or not sum(view["reference_matched_points"] for view in views):
        raise ValueError("No camera views with points to verify")
    report = {"dataset": release, "devkit_version": version("nuscenes-devkit"), "lidar_keyframes": len(frames),
              "summary": summarize(views), "by_scene": {key: summarize(rows) for key, rows in scene_groups.items()},
              "by_camera": {key: summarize(rows) for key, rows in camera_groups.items()}, "results": views}
    output.mkdir(parents=True)
    captured = set()
    for case in sorted(views, key=lambda entry: -(entry["motion_p95_px"] or 0)):
        if len(captured) >= previews:
            break
        if case["common_visible_points"] < 250 or case["scene"] in captured:
            continue
        frame, camera = preview_sources[case["sample_data_token"]]
        name = f"{case['scene']}-{case['camera']}.png"
        points = LidarPointCloud.from_file(frame["lidar"]).points[:3].T.astype(float)
        preview(output / name, frame, camera, case, points)
        case["preview"] = name
        captured.add(case["scene"])
    with (output / "projection-audit.json").open("x", encoding="utf-8") as result:
        json.dump(report, result, indent=2, allow_nan=False)
        result.write("\n")
    return {"lidar_keyframes": len(frames), "scenes": len(scene_groups), **report["summary"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--preview-count", type=int, choices=range(11), default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.dataset, args.recording, args.version, args.output, args.preview_count)))
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"nuScenes projection audit: {error}\n")


if __name__ == "__main__":
    main()

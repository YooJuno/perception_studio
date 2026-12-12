"""Accumulate measured returns in reviewed object coordinates."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .perception_data import ego_center_at_lidar_time, rotation_xyzw, vehicle_box_contains_ego_xy
    from .static_scene import points_inside_boxes
else:
    from perception_data import ego_center_at_lidar_time, rotation_xyzw, vehicle_box_contains_ego_xy
    from static_scene import points_inside_boxes

MAX_OBJECT_VOXELS = 500_000


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_pcd(path, points):
    points = np.asarray(points, dtype="<f4").reshape(-1, 4)
    header = ("VERSION .7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
              f"WIDTH {len(points)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(points)}\nDATA binary\n")
    with path.open("wb") as output:
        output.write(header.encode("ascii"))
        output.write(points.tobytes())


def voxel_points(points, voxel):
    """Return voxel sums and counts in a deterministic lexicographic order."""
    keys, indices, counts = np.unique(np.floor(points[:, :3] / voxel).astype(np.int64),
                                      axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(keys), 4), dtype=np.float64)
    np.add.at(sums, indices, points)
    return keys, sums, counts


def synchronized_ego_center(frame):
    domain = frame["timestamp_domain"]
    if (not domain or frame.get("ego_timestamp_domain", domain) != domain or
            type(frame["timestamp_ns"]) is not int or type(frame.get("ego_timestamp_ns")) is not int):
        return None
    try:
        return ego_center_at_lidar_time(frame)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None


def accumulate(frames, poses, revision_path, output, *, manifest, source_revision,
               scene, profile, approved_only, voxel, inset, ground_runner=None):
    if not np.isfinite([voxel, inset]).all() or not .01 <= voxel <= .5 or not 0 <= inset <= .5:
        raise ValueError("Use object voxels of 0.01–0.50 m and box inset of 0–0.50 m")
    document = json.loads(revision_path.read_text(encoding="utf-8"))
    if (document.get("type"), document.get("schema_version"), document.get("frame_id"),
            document.get("units")) != ("ReviewedTracklets", 1, "lidar_flu", "meters"):
        raise ValueError("Object accumulation needs a saved ReviewedTracklets revision")
    recorded = Path(document["recording"]).resolve()
    if recorded.is_dir():
        recorded /= "frames.jsonl"
    if recorded != manifest.resolve():
        raise ValueError("The track revision belongs to a different recording")

    folder = output / "objects"
    folder.mkdir()
    scheduled = defaultdict(list)
    ego_centers = {}
    tracks = []
    profiles = set()
    identities = set()
    for track in document["tracks"]:
        if scene is not None and track["scene"] != scene:
            continue
        profiles.add(track["profile"])
        if profile is not None and track["profile"] != profile:
            continue
        identity = track["scene"], track["profile"], track["track_id"]
        if not all(isinstance(part, str) and part for part in identity) or identity in identities:
            raise ValueError("Object identities must be unique scene/profile/track IDs")
        if not track["observations"]:
            raise ValueError("An object track must have observations")
        identities.add(identity)
        name = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
        target = folder / name
        target.mkdir()
        info = {"scene": identity[0], "profile": identity[1], "track_id": identity[2],
                "source_track_ids": track.get("source_track_ids", [identity[2]]),
                "source": track.get("source", "detector"),
                "class_names": sorted({row["class_name"] for row in track["observations"]}),
                "observations": [], "voxels": {}, "measured_points": 0}
        seen = set()
        previous_stamp = None
        for row in track["observations"]:
            key = identity[0], row["frame"]
            frame = frames.get(key)
            stamp = row["timestamp_ns"]
            if (frame is None or key in seen or isinstance(stamp, bool) or not isinstance(stamp, int)
                    or stamp != frame["timestamp_ns"] or row["timestamp_domain"] != frame["timestamp_domain"]
                    or (previous_stamp is not None and stamp <= previous_stamp)):
                raise ValueError("Object observations must match unique chronological scans and integer timestamps")
            seen.add(key)
            previous_stamp = stamp
            evidence, decision = row["evidence"], row.get("state", "unreviewed")
            if evidence not in {"observed", "predicted_gap", "interpolated"} or decision not in {
                    "accepted", "unreviewed", "rejected"}:
                raise ValueError("Invalid object evidence or review state")
            saved = {key: row[key] for key in ("frame", "timestamp_ns", "timestamp_domain", "class_name", "evidence")}
            saved.update(state=decision, source_track_id=row.get("source_track_id", identity[2]), points=0)
            if "anchors" in row:
                saved["anchors"] = row["anchors"]
            saved["status"] = ("rejected" if decision == "rejected" else
                               "unapproved" if approved_only and decision != "accepted" else
                               "unmeasured" if evidence != "observed" else "pending")
            info["observations"].append(saved)
            if saved["status"] != "pending":
                continue
            if key not in poses:
                raise ValueError("Object accumulation requires a scan-time pose for every contributing observation")
            box = row["box_lidar"]
            points_inside_boxes(np.empty((0, 3)), [box], 0.)
            size = np.asarray(box["size_m"], dtype=float)
            if (size <= 2 * inset).any():
                raise ValueError("The box inset leaves no interior for an object")
            saved["box_lidar"] = box
            saved["world_from_lidar"] = poses[key].tolist()
            if frame["dataset"] == "nuscenes" and info["source"] == "detector" and decision == "unreviewed":
                if key not in ego_centers:
                    ego_centers[key] = synchronized_ego_center(frame)
                if vehicle_box_contains_ego_xy(row["class_name"], ego_centers[key], np.asarray(box["center_m"], dtype=float),
                                               rotation_xyzw(box["orientation_xyzw"]), box["size_m"]):
                    saved["status"] = "ego_vehicle"
                    continue
            scheduled[key].append((info, saved, target, box))
        tracks.append(info)
    if not tracks or (profile is None and len(profiles) > 1):
        raise ValueError("Select one scene and tracker profile containing reviewed tracks")

    ground_directory = None
    ground_masks = {}
    ground_points_removed = 0
    if ground_runner is not None:
        if __package__:
            from . import object_cloud_ground as ground
        else:
            import object_cloud_ground as ground
        ground_runner = ground_runner.resolve(strict=True)
        runner_hash = digest(ground_runner)
        ground_scan_hashes = {key: digest(Path(frames[key]["lidar"])) for key in scheduled}
        ground_directory = ground.classify_ground(frames, ground_runner, output.parent)
        if digest(ground_runner) != runner_hash:
            raise ValueError("The ground removal executable changed during processing")

    for key, observations in scheduled.items():
        frame = frames[key]
        fields = {"nuscenes": 5, "kitti-raw": 4, "boreas-objects-v1": 4}.get(frame["dataset"])
        path = Path(frame["lidar"])
        if not fields or path.suffix.lower() != ".bin" or path.stat().st_size % (4 * fields):
            raise ValueError(f"Unsupported object scan format: {path}")
        points = np.fromfile(path, dtype="<f4").reshape(-1, fields)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite returns in object scan: {path}")
        ownership = np.zeros(len(points), dtype=np.uint32)
        # Whole boxes determine overlap, even when a tighter interior is selected.
        for _, _, _, box in observations:
            ownership += points_inside_boxes(points[:, :3], [box], 0.)
        source_hash = digest(path)
        if ground_directory is not None and source_hash != ground_scan_hashes[key]:
            raise ValueError(f"The source scan changed during ground removal: {path}")
        ground_mask = None
        for info, saved, target, box in observations:
            inside = points_inside_boxes(points[:, :3], [box], -inset)
            saved["overlap_points"] = int(np.count_nonzero(inside & (ownership > 1)))
            indices = np.flatnonzero(inside & (ownership == 1))
            local = points[indices, :4].astype(np.float64)
            local[:, :3] = (local[:, :3] - box["center_m"]) @ rotation_xyzw(box["orientation_xyzw"])
            if not np.isfinite(local).all() or (len(local) and np.abs(local[:, :3]).max() > 1e5):
                raise ValueError("Object points are outside the supported coordinate range")
            if (ground_directory is not None and info["source"] == "detector" and saved["state"] == "unreviewed"
                    and saved["class_name"] in ("car", "bus", "truck") and len(indices) > 1):
                if ground_mask is None:
                    token = frame["frame"]
                    file, ground_mask = ground.read_ground_mask(ground_directory, token, len(points))
                    ground_masks[token] = digest(file)
                local, indices, count = ground.remove_ground_from_crop(local, indices, ground_mask, box["size_m"][2])
                saved["ground_points_removed"] = count
                ground_points_removed += count
            ordinal = len([row for row in info["observations"] if "cloud" in row])
            filename = f"scan-{ordinal:06d}"
            keys, sums, counts = voxel_points(local, voxel)
            means = sums / counts[:, None]
            write_pcd(target / f"{filename}.pcd", means)
            np.save(target / f"{filename}-indices.npy", indices, allow_pickle=False)
            relative = target.relative_to(output)
            saved.update(status="measured" if len(indices) else "empty", points=len(indices),
                         cloud=str(relative / f"{filename}.pcd"),
                         source_point_indices=str(relative / f"{filename}-indices.npy"),
                         source_scan=str(path), source_scan_sha256=source_hash)
            for cell, total, count in zip(keys, sums, counts):
                cell = tuple(map(int, cell))
                if cell in info["voxels"]:
                    old_total, old_count = info["voxels"][cell]
                    info["voxels"][cell] = old_total + total, old_count + count
                else:
                    if len(info["voxels"]) >= MAX_OBJECT_VOXELS:
                        raise ValueError("Object exceeds 500,000 voxels. Increase object voxel size")
                    info["voxels"][cell] = total, int(count)
            info["measured_points"] += len(indices)

    for info in tracks:
        voxels = info.pop("voxels")
        name = hashlib.sha256(json.dumps((info["scene"], info["profile"], info["track_id"])).encode()).hexdigest()[:24]
        points = [total / count for _, (total, count) in sorted(voxels.items())]
        info["points"] = len(points)
        info["cloud"] = f"objects/{name}/accumulated.pcd"
        write_pcd(output / info["cloud"], points)
        measured = [row for row in info["observations"] if row["points"]]
        info["measured_scans"] = len(measured)
        info["unmeasured_observations"] = sum(row["evidence"] != "observed" for row in info["observations"])
        info["ego_vehicle_observations"] = sum(row["status"] == "ego_vehicle" for row in info["observations"])
    revision_copy = folder / "tracks.json"
    revision_copy.write_bytes(revision_path.read_bytes())
    source = document.get("source_tracklets")
    detector = Path(source).parent.parent / "summary.json" if source else None
    model = json.loads(detector.read_text(encoding="utf-8")) if detector and detector.is_file() else None
    ego_observations = sum(row["ego_vehicle_observations"] for row in tracks)
    report = {"type": "ObjectClouds", "schema_version": 1, "frame_id": "object", "units": "meters",
              "source_recording": str(manifest.resolve()), "source_manifest_sha256": digest(manifest),
              "source_revision": str(source_revision.resolve()), "track_revision": "objects/tracks.json",
              "track_revision_sha256": digest(revision_copy), "revision": document.get("version"),
              "model_provenance": model, "voxel_m": voxel, "box_inset_m": inset,
              "approved_only": approved_only, "overlap_policy": "exclude_ambiguous_returns",
              "ego_vehicle_policy": "Skip unreviewed, observed nuScenes detector car, bus and truck boxes that contain "
                                    "the scan-time ego origin in rotated LiDAR XY with synchronized poses.",
              "ego_vehicle_observations": ego_observations,
              "point_purity_reference": None, "tracks": tracks}
    if ground_directory is not None:
        report["ground_exclusion"] = {"method": ground.METHOD, "box_floor_band_m": ground.VEHICLE_FLOOR_BAND_M,
                                      "scope": "unreviewed detector car, bus and truck observations",
                                      "runner_sha256": runner_hash,
                                      "mask_sha256": ground_masks, "removed_points": ground_points_removed}
    write_json(folder / "index.json", report)
    summary = {"object_tracks": len(tracks), "object_points": sum(row["points"] for row in tracks),
               "object_ego_vehicle_observations": ego_observations, "object_clouds": "objects/index.json"}
    if ground_directory is not None:
        summary["object_ground_points_removed"] = ground_points_removed
    return summary

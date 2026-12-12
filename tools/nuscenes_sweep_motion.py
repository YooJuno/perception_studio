"""Bind unedited nuScenes keyframe tracklets to confirmed full-rate measured motion support."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .nuscenes_detection import read_scene
    from .nuscenes_track_review import PROFILE, metrics, tracks_for_review
    from .perception_data import nusc, nusc_transform, rigid_transform
else:
    from nuscenes_detection import read_scene
    from nuscenes_track_review import PROFILE, metrics, tracks_for_review
    from perception_data import nusc, nusc_transform, rigid_transform


MOTION_SOURCE = "nuscenes_confirmed_measured_sweeps"
POSE_TABLES = ("scene", "sample", "sample_data", "sensor", "calibrated_sensor", "ego_pose")
TIMING_COLUMNS = ("scene", "frame", "profile", "tracking_ms")


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            checksum.update(block)
    return checksum.hexdigest()


def verified_sweeps(dataset, metadata, scene, keyframes, run):
    scenes = nusc._index((row for row in nusc._records(metadata / "scene.json") if row["name"] == scene),
                         "name", "scene")
    samples = [frame["sample_token"] for frame in keyframes]
    sample_tokens = set(samples)
    scene_token = scenes[scene]["token"]
    checked = nusc._index((row for row in nusc._records(metadata / "sample.json") if row["token"] in sample_tokens),
                          "token", "sample")
    if set(checked) != sample_tokens or any(row["scene_token"] != scene_token for row in checked.values()):
        raise ValueError("The original keyframes do not all belong to the detector scene")
    sweep_rows, mounts = nusc._lidar_rows(metadata, {scene: samples}, keyframes_only=False)
    scans = list(metrics._read_rows(run / "scans.tsv", nusc.MANIFEST_COLUMNS))
    if len(scans) != len(sweep_rows):
        raise ValueError("The detector sweep manifest differs from the linked official scans")

    mount_values = {token: nusc._pose(row, f"LiDAR calibration {token}") for token, row in mounts.items()}
    mount_poses = {token: nusc_transform(row) for token, row in mounts.items()}
    ego_tokens = {row["ego_pose_token"] for _, row in sweep_rows}
    ego = nusc._index((row for row in nusc._records(metadata / "ego_pose.json") if row["token"] in ego_tokens),
                      "token", "ego pose")
    ego_poses = {token: nusc_transform(row) for token, row in ego.items()}
    decoded, keyframe_tokens, poses = [], [], {}
    for (_, row), scan in zip(sweep_rows, scans):
        token = row["token"]
        if (not nusc.FRAME_TOKEN.fullmatch(token) or token in poses or type(row["timestamp"]) is not int
                or row["timestamp"] <= 0 or type(row["is_key_frame"]) is not bool):
            raise ValueError("Invalid or repeated official LiDAR sweep identity")
        timestamp = row["timestamp"] * 1000
        cloud = nusc._blob(dataset, row["filename"])
        size = cloud.stat().st_size
        if not size or size % nusc.SCAN_POINT_BYTES:
            raise ValueError(f"Invalid raw LiDAR sweep records for {token}")
        sensor = row["calibrated_sensor_token"]
        rotation, translation = mount_values[sensor]
        values = (scene, token, timestamp, int(row["is_key_frame"]), cloud, *nusc._rotation_matrix(rotation), *translation)
        if tuple(scan.values()) != tuple(map(str, values)):
            raise ValueError(f"Detector sweep identity, timestamp, file or calibration differs for {token}")
        poses[token] = rigid_transform(ego_poses[row["ego_pose_token"]] @ mount_poses[sensor])
        decoded.append({"frame": token, "timestamp_ns": timestamp, "timestamp_domain": "nuscenes_unix"})
        if row["is_key_frame"]:
            keyframe_tokens.append((token, timestamp, str(cloud.resolve())))

    if keyframe_tokens != [(frame["frame"], frame["timestamp_ns"], frame["cloud"]) for frame in keyframes]:
        raise ValueError("The detector keyframes differ from the original prepared recording")
    for frame in keyframes:
        timestamp = frame["timestamp_ns"]
        if (frame.get("ego_timestamp_ns") != timestamp or
                frame.get("ego_timestamp_domain", "nuscenes_unix") != "nuscenes_unix" or
                not np.allclose(rigid_transform(frame["world_from_lidar"]), poses[frame["frame"]], rtol=0, atol=1e-8)):
            raise ValueError("The prepared keyframe pose differs from the official sweep pose")

    timings = metrics._read_rows(run / "native/tracking-timings.tsv", TIMING_COLUMNS)
    actual = [(row["scene"], row["frame"], row["profile"]) for row in timings]
    if actual != [(scene, row["frame"], PROFILE) for row in decoded]:
        raise ValueError("The native tracker run does not cover every linked LiDAR sweep in order")
    return decoded, poses


def matched_keyframes(sweep_tracks, keyframe_tokens, tracklets_bytes):
    expected = {}
    for track in sweep_tracks:
        observations = [row for row in track["observations"] if row["frame"] in keyframe_tokens]
        if observations:
            expected[track["track_id"]] = {**track, "observations": observations}
    supplied = {}
    for line in tracklets_bytes.decode("utf-8").splitlines():
        if not line.strip():
            continue
        track = json.loads(line)
        identity = track["track_id"]
        if identity in supplied:
            raise ValueError("Repeated track identity in the selected keyframe tracklets")
        supplied[identity] = track
    if not expected or supplied != expected:
        raise ValueError("The selected tracklets differ from the unedited keyframe tracks of this detector run")
    return set(expected)


def load_sweep_motion(manifest, manifest_bytes, tracklets_bytes, run, scene=None, profile=None):
    run = run.resolve(strict=True)
    manifest = manifest.resolve(strict=True)
    run_inputs = {"run_summary": run / "summary.json", "sweep_manifest": run / "scans.tsv",
                  "native_tracks": run / "native/tracks.tsv", "native_tracking_timings": run / "native/tracking-timings.tsv",
                  "source_import": manifest.parent / "import.json"}
    run_hashes = {name: digest(path) for name, path in run_inputs.items()}
    report = json.loads(run_inputs["run_summary"].read_text(encoding="utf-8"))
    if (manifest.name != "frames.jsonl" or report.get("type") != "NuScenesSceneDetection" or report.get("version") != 1
            or report.get("sweeps") is not True or Path(report["manifest"]).resolve(strict=True) != manifest):
        raise ValueError("Choose a full-rate nuScenes detector result for this original prepared recording")
    report_scene = report["scene"]
    if (scene is not None and scene != report_scene) or (profile is not None and profile != PROFILE):
        raise ValueError("The selected scene or tracker profile differs from the full-rate detector run")
    if type(report["score"]) not in (int, float) or not metrics.CANDIDATE_MIN <= report["score"] <= 1.:
        raise ValueError("Invalid confidence threshold in the native detector run")

    dataset, release, keyframes = read_scene(manifest.parent, report_scene, required_tables=POSE_TABLES)
    metadata = dataset / release
    pose_hashes = {name: digest(metadata / f"{name}.json") for name in POSE_TABLES}
    sweeps, poses = verified_sweeps(dataset, metadata, report_scene, keyframes, run)
    if release != report["release"] or len(sweeps) != report["scans"] or len(keyframes) != report["labels"]["frames"]:
        raise ValueError("The full-rate detector run does not describe the selected dataset and scans")
    tracks = tracks_for_review(run, sweeps, report, strict=True)
    identities = matched_keyframes(tracks, {frame["frame"] for frame in keyframes}, tracklets_bytes)

    histories = {}
    measured_sweeps = set()
    for track in tracks:
        identity = track["track_id"]
        if identity not in identities:
            continue
        history = []
        for row in track["observations"]:
            if row["evidence"] != "observed":
                continue
            pose = poses[row["frame"]]
            center = pose[:3, :3] @ row["box_lidar"]["center_m"] + pose[:3, 3]
            history.append({"frame": row["frame"], "timestamp_ns": row["timestamp_ns"], "evidence": row["evidence"],
                            "center_world_m": center.tolist()})
            measured_sweeps.add(row["frame"])
        histories[identity] = history
    if not measured_sweeps:
        raise ValueError("The linked full-rate tracks lack confirmed measured motion support")

    recording_hash = sha256(manifest_bytes).hexdigest()
    if (digest(manifest) != recording_hash or any(digest(path) != run_hashes[name] for name, path in run_inputs.items()) or
            any(digest(metadata / f"{name}.json") != checksum for name, checksum in pose_hashes.items())):
        raise ValueError("A recording, sweep pose table or detector input changed during motion validation")
    provenance = {
        "source": MOTION_SOURCE, "scene": report_scene, "profile": PROFILE, "detection_run": str(run),
        "input_sha256": {**run_hashes, "source_recording": recording_hash, "tracklets": sha256(tracklets_bytes).hexdigest()},
        "pose_tables_sha256": pose_hashes, "dataset_version": release, "detector_score_threshold": report["score"],
        "input_sweeps": len(sweeps), "support_sweeps": len(measured_sweeps),
        "support_observations": sum(len(history) for history in histories.values()), "keyframe_only": True,
    }
    return histories, provenance

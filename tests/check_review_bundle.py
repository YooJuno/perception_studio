"""Check the Studio export command and the training reader on a relocatable bundle."""

from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "modules/vision/python")]
from tools.reviewed_scene_dataset import ReviewedSceneDataset
from studio_scene_io import load_scene


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def write_revision(labels, frame, edition, statuses, *, added=(), case_id=None):
    folder = labels / frame["scene"] / frame["frame"]
    snapshot = json.loads((folder / "scene.json").read_text())
    decisions = [{**box, "review_state": status} for box, status in zip(snapshot["boxes"], statuses, strict=True)]
    cameras = []
    for camera in frame["cameras"]:
        projection = folder / f"{camera['camera_id']}.json"
        calibration = json.loads(projection.read_text())["calibration"] if projection.is_file() else camera
        intrinsic = [item for row in calibration["K"] for item in row]
        transform = [item for row in calibration["T_camera_source"] for item in row]
        cameras.append({"camera_id": camera["camera_id"], "image": camera["image"],
                        "image_timestamp_ns": camera["timestamp_ns"], "image_timestamp_domain": camera["timestamp_domain"],
                        "image_size": camera["image_size"], "intrinsics_row_major": intrinsic,
                        "camera_from_lidar_row_major": transform})
    revision = {
        "schema_version": 1, "type": "ReviewedLabelFrame", "dataset": frame["dataset"], "scene": frame["scene"],
        "frame": frame["frame"], "timestamp_ns": frame["timestamp_ns"], "timestamp_domain": frame["timestamp_domain"],
        "frame_id": "lidar_flu", "units": "meters", "version": edition, "source_snapshot": snapshot,
        "decisions": decisions, "accepted_boxes": [box for box in [*decisions, *added] if box["review_state"] == "accepted"],
        "cameras": cameras,
    }
    if added:
        revision["added_boxes"] = added
    if case_id:
        revision["failure_case_id"] = case_id
    write_json(folder / "reviews" / f"v{edition}" / "review.json", revision)


def fixture(root):
    recording = root / "source folder"
    recording.mkdir()
    labels = root / "detection" / "labels"
    manifest = recording / "frames.jsonl"
    scene = "scene-0001"
    frames = []
    for index in range(1, 5):
        token = f"{index:032x}"
        stamp = 1_532_401_191_234_567_000 + (index - 1) * 500_000_000
        scan = recording / f"scan-{index}.bin"
        scan.write_bytes(struct.pack("<5f", 12., float(index), 0., .5, 8.) * index)
        image = recording / f"camera-{index}.ppm"
        image.write_bytes(b"P6\n48 32\n255\n" + bytes([20 * index, 90, 120]) * 48 * 32)
        cameras = [{"camera_id": "CAM_FRONT", "image": str(image), "timestamp_ns": stamp + 17_000_000,
                    "timestamp_domain": "nuscenes_unix", "calibrated": True, "image_size": [48, 32],
                    "K": [[25, 0, 24], [0, 25, 16], [0, 0, 1]],
                    "T_camera_source": [[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]}]
        frames.append({"dataset": "nuscenes", "scene": scene, "frame": token, "sample_token": f"sample-{index}",
                       "timestamp_ns": stamp, "timestamp_domain": "nuscenes_unix", "lidar": str(scan),
                       "cloud": str(scan), "cameras": cameras})
        boxes = [{"id": f"candidate-{i}", "class_name": label, "center": [12., y, 0.], "size": [4., 2., 2.],
                  "orientation_xyzw": [0., 0., 0., 1.], "confidence": .8}
                 for i, (label, y) in enumerate((("car", 0.), ("truck", 3.), ("bus", -3.)))]
        write_json(labels / scene / token / "scene.json", {"type": "SceneSnapshot", "schema_version": 1,
                   "units": "meters", "frame_id": "lidar_flu", "timestamp_ns": stamp, "timestamp_domain": "nuscenes_unix",
                   "source": "prediction", "scene_id": token, "provenance": {"producer": "fixture", "model_id": "tiny"},
                   "boxes": boxes})
    manifest.write_text("\n".join(map(json.dumps, frames)) + "\n", encoding="utf-8")
    write_json(labels.parent / "summary.json", {"type": "NuScenesSceneDetection", "version": 1, "scene": scene,
                                               "manifest": str(manifest), "model": "tiny", "score": .35, "sweeps": True})
    write_revision(labels, frames[0], 1, ["rejected", "accepted", "unreviewed"])
    write_revision(labels, frames[0], 2, ["accepted", "rejected", "unreviewed"])
    write_revision(labels, frames[1], 1, ["accepted", "rejected", "rejected"])
    write_revision(labels, frames[1], 2, ["rejected", "rejected", "rejected"])
    write_revision(labels, frames[2], 1, ["accepted", "accepted", "unreviewed"])
    write_revision(labels, frames[3], 1, ["unreviewed", "accepted", "accepted"])
    return scene, recording, labels, frames


def road_fixture(recording, frames, root):
    (root / "bev").mkdir(parents=True)
    rows = {}
    layers = ("lane_divider", "road_divider", "ped_crossing", "drivable_boundary")
    for index, frame in enumerate(frames, 1):
        token = frame["frame"]
        mask = np.zeros((320, 320), dtype=np.uint8)
        mask[:index, :] = 255
        relative = f"bev/{token}.png"
        assert cv2.imwrite(str(root / relative), mask)
        rows[token] = {"scene": frame["scene"], "timestamp_ns": frame["timestamp_ns"],
                       "bev_drivable": relative, "drivable_cells": int(np.count_nonzero(mask)),
                       "bev_sha256": sha256((root / relative).read_bytes()).hexdigest(),
                       "world_xy_from_bev": [[1, 0, index], [0, 1, 8], [0, 0, 1]],
                       "bev_vectors_xy_m": {layer: [[-2, 0, 2, 0]] if layer == "lane_divider" else []
                                            for layer in layers},
                       "cameras": {camera["camera_id"]: {"image_size": camera["image_size"],
                           "layers": {layer: {"projected": [[0, 3, 22, 31]], "depth_occluded": []}
                                      for layer in layers}} for camera in frame["cameras"]}}
    report = root / "report.json"
    write_json(report, {"type": "NuScenesRoadLabels", "schema_version": 1,
                        "prepared_sha256": sha256((recording / "frames.jsonl").read_bytes()).hexdigest(),
                        "map": {"archive_sha256": "9dbc80a095b6b28d9b79fc9a43471a750dc92ca78c6d0db288fd92b34be5a144"},
                        "bev": {"shape": [320, 320], "cell_m": .25, "origin_ego_xy_m": [-40, -40],
                                "vector_order": ["x0", "y0", "x1", "y1"]},
                        "visibility": {"depth_cell_px": 8}, "frames": rows})
    return report


def check_road_bundle(executable):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        scene, recording, labels, frames = fixture(root)
        report = road_fixture(recording, frames, root / "source road labels")
        cmd = [executable, "--export-reviewed-scene", str(recording), "--labels", str(labels), "--scene", scene,
               "--frame", frames[0]["frame"], "--frame", frames[2]["frame"]]
        missing = json.loads(report.read_text())
        del missing["frames"][frames[2]["frame"]]
        partial_report = report.with_name("incomplete.json")
        write_json(partial_report, missing)
        output = root / "combined bundle"
        failed = subprocess.run([*cmd, "--road-labels", str(partial_report), "--output", str(output)],
                                capture_output=True, text=True)
        assert failed.returncode and "does not cover selected frame" in failed.stderr and not output.exists(), failed
        assert not list(root.glob(".combined bundle-export-*"))
        source_mask = report.parent / f"bev/{frames[0]['frame']}.png"
        original = source_mask.read_bytes()
        flipped = np.flipud(cv2.imread(str(source_mask), cv2.IMREAD_GRAYSCALE))
        assert cv2.imwrite(str(source_mask), flipped)
        failed = subprocess.run([*cmd, "--road-labels", str(report), "--output", str(output)],
                                capture_output=True, text=True)
        assert failed.returncode and "mask digest differs" in failed.stderr and not output.exists(), failed
        source_mask.write_bytes(original)
        subprocess.run([*cmd, "--road-labels", str(report), "--output", str(output)],
                       check=True, capture_output=True, text=True)
        # A scene artifact must remain usable when another scene in the recording changes.
        manifest = recording / "frames.jsonl"
        original_manifest = manifest.read_bytes()
        scoped = json.loads(report.read_text())
        scoped["prepared_scene"] = {"scene": scene, "sha256": sha256(original_manifest).hexdigest()}
        scoped_report = report.with_name("scoped.json")
        write_json(scoped_report, scoped)
        other = {**frames[0], "scene": "scene-0002", "frame": "f" * 32}
        manifest.write_bytes(original_manifest + (json.dumps(other) + "\n").encode())
        independent = root / "different unrelated scene"
        subprocess.run([*cmd, "--road-labels", str(scoped_report), "--output", str(independent)],
                       check=True, capture_output=True, text=True)
        assert ReviewedSceneDataset(independent)[0]["road_labels"]["bev_drivable"].sum() == 320
        manifest.write_bytes(manifest.read_bytes().replace(b'"sample-1"', b'"edited-sample-1"'))
        changed = root / "changed selected scene"
        failed = subprocess.run([*cmd, "--road-labels", str(scoped_report), "--output", str(changed)],
                                capture_output=True, text=True)
        assert failed.returncode and "different recording" in failed.stderr and not changed.exists(), failed
        manifest.write_bytes(original_manifest)
        first, camera = frames[0], frames[0]["cameras"][0]
        transform = [row[:] for row in camera["T_camera_source"]]
        transform[0][3] += .1
        write_json(labels / scene / first["frame"] / "CAM_FRONT.json", {
            "type": "PseudoLabelReview", "scene_id": first["frame"], "timestamp_ns": first["timestamp_ns"],
            "timestamp_domain": first["timestamp_domain"], "camera_id": "CAM_FRONT", "time_alignment_verified": True,
            "image_timestamp_ns": camera["timestamp_ns"], "image_timestamp_domain": camera["timestamp_domain"],
            "image_size": camera["image_size"], "calibration": {**camera, "T_camera_source": transform},
        })
        write_revision(labels, first, 3, ["accepted", "rejected", "unreviewed"])
        incompatible = root / "different calibration"
        failed = subprocess.run([*cmd, "--road-labels", str(report), "--output", str(incompatible)],
                                capture_output=True, text=True)
        assert failed.returncode and "different camera calibration" in failed.stderr and not incompatible.exists(), failed
        report.parent.rename(root / "roads offline")
        recording.rename(root / "sensors offline")
        moved = root / "training folder"
        output.rename(moved)
        dataset = ReviewedSceneDataset(moved)
        assert len(dataset) == 2 and len(list((moved / "road-labels/bev").glob("*.png"))) == 2
        for index, expected_rows in enumerate((1, 3)):
            sample = dataset[index]
            road = sample["road_labels"]
            assert road["coverage"] == "map_projection" and sample["coverage"] == "reviewed_candidates"
            assert road["bev_drivable"][:expected_rows].all() and not road["bev_drivable"][expected_rows:].any()
            assert road["world_xy_from_bev"][0, 2] == expected_rows
            assert road["bev_vectors_xy_m"]["lane_divider"].tolist() == [[-2, 0, 2, 0]]
            assert road["cameras"]["CAM_FRONT"]["layers"]["lane_divider"]["projected"] == [[0, 3, 22, 31]]
        (moved / f"road-labels/bev/{frames[0]['frame']}.png").write_bytes(b"replaced")
        try:
            dataset[0]
        except ValueError as error:
            assert "mask differs from its export receipt" in str(error)
        else:
            raise AssertionError("Accepted a modified mask in the exported bundle")


def check_review_bundle(executable):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        scene, recording, labels, frames = fixture(root)
        cmd = [executable, "--export-reviewed-scene", str(recording), "--labels", str(labels), "--scene", scene]
        selection = ["--frame", frames[2]["frame"], "--frame", frames[0]["frame"]]
        output = root / "dataset export"
        subprocess.run([*cmd, "--output", str(output), *selection], check=True, capture_output=True, text=True)
        assert subprocess.run([*cmd, "--output", str(output), *selection], capture_output=True).returncode
        rejected = root / "rejected"
        bad = subprocess.run([*cmd, "--output", str(rejected), "--allow-empty", "--frame", frames[1]["frame"]],
                             capture_output=True, text=True)
        assert bad.returncode and "no saved approvals" in bad.stderr and not rejected.exists(), bad

        no_approvals = root / "no approvals"
        no_approvals.mkdir()
        empty_scene, empty_recording, empty_labels, empty_frames = fixture(no_approvals)
        for frame in empty_frames:
            write_revision(empty_labels, frame, 3, ["rejected", "rejected", "unreviewed"])
        empty = subprocess.run([executable, "--export-reviewed-scene", str(empty_recording),
                                "--labels", str(empty_labels), "--scene", empty_scene,
                                "--output", str(rejected), "--allow-empty"], capture_output=True, text=True)
        assert empty.returncode == 0 and "No approved boxes" in empty.stdout and not rejected.exists(), empty

        damaged = root / "partial"
        scan = Path(frames[2]["lidar"])
        scan.write_bytes(b"corrupt")
        bad = subprocess.run([*cmd, "--output", str(damaged), *selection], capture_output=True, text=True)
        assert bad.returncode and "LiDAR point layout" in bad.stderr and not damaged.exists(), bad
        assert not list(root.glob(".partial-export-*"))

        recording.rename(root / "source offline")
        moved = root / "relocated"
        output.rename(moved)
        dataset = ReviewedSceneDataset(moved)
        assert len(dataset) == 2 and dataset.info["approved_boxes"] == 3
        assert [row["sample_token"] for row in dataset.frames] == ["sample-1", "sample-3"]
        first, last = dataset[0], dataset[1]
        assert first["frame"]["review"]["revision"] == 2 and first["coverage"] == "reviewed_candidates"
        assert [box["class_name"] for box in first["boxes_3d"]] == ["car"]
        scene_data = load_scene(moved / first["frame"]["review"]["boxes_3d"])
        assert [box["id"] for box in scene_data["boxes"]] == ["candidate-0"]
        assert first["lidar_xyzi"].shape == (1, 4) and first["lidar_xyzi"][0].tolist() == [12., 1., 0., .5]
        assert last["lidar_xyzi"].shape == (3, 4) and first["split_group"] == last["split_group"]
        front = first["cameras"]["CAM_FRONT"]
        assert front["timestamp_ns"] - first["frame"]["timestamp_ns"] == 17_000_000
        assert front["image"].is_file() and len(front["boxes_2d"]) == 1
        receipt = json.loads((moved / first["frame"]["review"]["receipt"]).read_text())
        assert {box["review_state"] for box in receipt["decisions"]} == {"accepted", "rejected", "unreviewed"}
        opened = subprocess.run([executable, "lidar", "--session", str(moved), "--session-scene", "--session-frame", "2", "--inspect"],
                                capture_output=True, text=True)
        assert opened.returncode == 0 and "selected frame 3 points" in opened.stdout, opened


def check_added_boxes_bundle(executable):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        scene, recording, labels, frames = fixture(root)
        frame = frames[1]
        added = {"id": "manual-1", "class_name": "car", "center": [12., 1., 0.], "size": [4., 2., 2.],
                 "orientation_xyzw": [0., 0., 0., 1.], "reference_id": "dataset-car", "review_state": "accepted"}
        pending = {**added, "id": "manual-2", "review_state": "unreviewed"}
        write_revision(labels, frame, 3, ["rejected", "rejected", "rejected"],
                       added=[added, pending], case_id="missed-case")
        output = root / "corrected export"
        subprocess.run([executable, "--export-reviewed-scene", str(recording), "--labels", str(labels),
                        "--scene", scene, "--frame", frame["frame"], "--output", str(output)],
                       check=True, capture_output=True, text=True)
        sample = ReviewedSceneDataset(output)[0]
        assert [box["id"] for box in sample["boxes_3d"]] == ["manual-1"]
        assert [box["id"] for box in sample["cameras"]["CAM_FRONT"]["boxes_2d"]] == ["manual-1"]
        review = sample["frame"]["review"]
        parsed = load_scene(output / review["boxes_3d"])
        assert parsed["boxes"][0]["provenance"]["producer"] == "perception_studio.label_review"
        saved = json.loads((output / review["receipt"]).read_text())
        assert saved["failure_case_id"] == "missed-case" and saved["added_boxes"][0]["reference_id"] == "dataset-car"


def check_track_bundle(executable, *, driving=False):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        scene, recording, labels, frames = fixture(root)
        if driving:
            labels = track_root = root / "driving" / "auto-labels"
            profile = "adaptive_vehicle_mini"
            report = track_root.parent / "report.json"
            provenance = {"type": "DrivingPerception", "schema_version": 1, "dataset": "nuscenes",
                          "scene": scene, "frames": len(frames), "camera_model": profile,
                          "manifest_sha256": sha256((recording / "frames.jsonl").read_bytes()).hexdigest()}
            write_json(report, provenance)
        else:
            track_root = labels.parent / "track-review"
            profile = "studio"
        track_root.mkdir()
        source = track_root / "tracklets.jsonl"

        def capture(index):
            return {key: frames[index][key] for key in ("frame", "timestamp_ns", "timestamp_domain")}

        def observation(index, state, evidence="observed"):
            return {**capture(index), "class_name": "car", "source_track_id": "7", "state": state,
                    "evidence": evidence, "box_lidar": {"center_m": [12., 0., 0.], "size_m": [4., 2., 2.],
                    "orientation_xyzw": [0., 0., 0., 1.]}}

        first = observation(0, "accepted")
        if driving:
            first.update(confidence=.84, camera_support=["CAM_FRONT"])
        middle = {**observation(1, "accepted", "interpolated"), "anchors": [capture(0), capture(2)]}
        last = observation(2, "rejected")
        track = {"track_id": "7", "profile": profile, "scene": scene}
        source.write_text(json.dumps({**track, "observations": [first, last]}) + "\n", encoding="utf-8")
        revision = track_root / "reviews/v1/tracks.json"
        tracks = [{**track, "observations": [first, middle, last]},
                  {**track, "track_id": "8", "observations": [observation(1, "unreviewed")]}]
        if driving:
            assisted = {**observation(1, "accepted", "camera_assisted"), "class_name": "pedestrian",
                        "camera_support": ["CAM_FRONT"], "lidar_support": 8,
                        "recovery": {"method": "subject_aligned", "sweeps": 3, "reprojection_iou": .71,
                                     "speed_mps": 1.1, "association": "motion_and_appearance"}}
            tracks.append({**track, "track_id": "9", "observations": [assisted]})
        write_json(revision, {"type": "ReviewedTracklets", "schema_version": 1, "version": 1,
                              "recording": str(recording / "frames.jsonl"), "source_tracklets": str(source),
                              "frame_id": "lidar_flu", "units": "meters", "tracks": tracks})
        output = root / "track export"
        cmd = [executable, "--export-reviewed-scene", str(recording), "--labels", str(labels), "--scene", scene,
               "--output", str(output), "--track-revision", str(revision)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        dataset = ReviewedSceneDataset(output)
        assert len(dataset) == 2 and dataset.info["approved_boxes"] == (3 if driving else 2)
        assert (output / dataset.info["track_revision"]).is_file()
        assert dataset[0]["track_targets"]["7"]["evidence"] == "observed"
        assert dataset[1]["track_targets"]["7"] == {
            "profile": profile, "track_id": "7", "source_track_id": "7", "evidence": "interpolated",
            "anchor_frames": [frames[0]["frame"], frames[2]["frame"]],
        }
        assert [box["id"] for box in dataset[1]["boxes_3d"]] == (["7", "9"] if driving else ["7"])
        if driving:
            assert dataset.detector["model"] == profile
            assert dataset[0]["track_targets"]["7"]["source_score"] == .84
            assert dataset[0]["track_targets"]["7"]["camera_support"] == ["CAM_FRONT"]
            assert dataset[1]["track_targets"]["9"]["evidence"] == "camera_assisted"
            assert dataset[1]["track_targets"]["9"]["lidar_support"] == 8
            assert dataset[1]["track_targets"]["9"]["recovery"] == assisted["recovery"]
            write_json(report, dict(provenance, manifest_sha256="0" * 64))
            mismatch = root / "different source"
            args = [str(mismatch) if arg == str(output) else arg for arg in cmd]
            failed = subprocess.run(args, capture_output=True, text=True)
            assert failed.returncode and "different scene or recording" in failed.stderr and not mismatch.exists(), failed


if __name__ == "__main__":
    check_review_bundle(sys.argv[1])
    check_added_boxes_bundle(sys.argv[1])
    check_road_bundle(sys.argv[1])
    check_track_bundle(sys.argv[1])
    check_track_bundle(sys.argv[1], driving=True)

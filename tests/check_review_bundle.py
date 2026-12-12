"""Check the Studio export command and the training reader on a relocatable bundle."""

import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "modules/vision/python")]
from tools.reviewed_scene_dataset import ReviewedSceneDataset
from studio_scene_io import load_scene


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def write_revision(labels, frame, edition, statuses):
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
    write_json(folder / "reviews" / f"v{edition}" / "review.json", {
        "schema_version": 1, "type": "ReviewedLabelFrame", "dataset": frame["dataset"], "scene": frame["scene"],
        "frame": frame["frame"], "timestamp_ns": frame["timestamp_ns"], "timestamp_domain": frame["timestamp_domain"],
        "frame_id": "lidar_flu", "units": "meters", "version": edition, "source_snapshot": snapshot,
        "decisions": decisions, "accepted_boxes": [box for box in decisions if box["review_state"] == "accepted"],
        "cameras": cameras,
    })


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
        bad = subprocess.run([*cmd, "--output", str(rejected), "--frame", frames[1]["frame"]], capture_output=True, text=True)
        assert bad.returncode and "no saved approvals" in bad.stderr and not rejected.exists(), bad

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


def check_track_bundle(executable):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        scene, recording, labels, frames = fixture(root)
        track_root = labels.parent / "track-review"
        track_root.mkdir()
        source = track_root / "tracklets.jsonl"

        def capture(index):
            return {key: frames[index][key] for key in ("frame", "timestamp_ns", "timestamp_domain")}

        def observation(index, state, evidence="observed"):
            return {**capture(index), "class_name": "car", "source_track_id": "7", "state": state,
                    "evidence": evidence, "box_lidar": {"center_m": [12., 0., 0.], "size_m": [4., 2., 2.],
                    "orientation_xyzw": [0., 0., 0., 1.]}}

        first = observation(0, "accepted")
        middle = {**observation(1, "accepted", "interpolated"), "anchors": [capture(0), capture(2)]}
        last = observation(2, "rejected")
        track = {"track_id": "7", "profile": "studio", "scene": scene}
        source.write_text(json.dumps({**track, "observations": [first, last]}) + "\n", encoding="utf-8")
        revision = track_root / "reviews/v1/tracks.json"
        write_json(revision, {"type": "ReviewedTracklets", "schema_version": 1, "version": 1,
                              "recording": str(recording / "frames.jsonl"), "source_tracklets": str(source),
                              "frame_id": "lidar_flu", "units": "meters", "tracks": [
                                  {**track, "observations": [first, middle, last]},
                                  {**track, "track_id": "8", "observations": [observation(1, "unreviewed")]},
                              ]})
        output = root / "track export"
        cmd = [executable, "--export-reviewed-scene", str(recording), "--labels", str(labels), "--scene", scene,
               "--output", str(output), "--track-revision", str(revision)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        dataset = ReviewedSceneDataset(output)
        assert len(dataset) == 2 and dataset.info["approved_boxes"] == 2
        assert (output / dataset.info["track_revision"]).is_file()
        assert dataset[0]["track_targets"]["7"]["evidence"] == "observed"
        assert dataset[1]["track_targets"]["7"] == {
            "profile": "studio", "track_id": "7", "source_track_id": "7", "evidence": "interpolated",
            "anchor_frames": [frames[0]["frame"], frames[2]["frame"]],
        }
        assert [box["id"] for box in dataset[1]["boxes_3d"]] == ["7"]


if __name__ == "__main__":
    check_review_bundle(sys.argv[1])
    check_track_bundle(sys.argv[1])

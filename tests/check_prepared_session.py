"""Exercise the prepared-session entry point with two distinct scans."""

import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def run_session_check(executable):
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        frames = []
        for frame_number in (1, 2):
            scan = directory / f"frame {frame_number}.bin"
            scan.write_bytes(struct.pack("<4f", 10, 2, 0, .5) * frame_number)
            image = directory / f"front {frame_number}.png"
            image.touch()
            frames.append({"scene": "fixture", "frame": str(frame_number), "lidar": scan.name,
                           "dataset": "kitti-raw",
                           "timestamp_ns": 100 * frame_number, "timestamp_domain": "fixture_clock",
                           "cameras": [{"camera_id": "image_02", "image": image.name}]})

        manifest = directory / "frames.jsonl"
        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
        command = [executable, "lidar", "--session", str(directory), "--session-frame"]
        opened = subprocess.run([*command, "2", "--inspect"], capture_output=True, text=True)
        if opened.returncode or "frame 2.bin" not in opened.stdout or "first frame 2 points" not in opened.stdout:
            raise RuntimeError(opened.stderr or opened.stdout or "LiDAR session did not open the second scan")
        missing = subprocess.run([*command, "3", "--inspect"], capture_output=True, text=True)
        if missing.returncode == 0 or "outside the frame list" not in missing.stderr:
            raise RuntimeError("The app accepted a frame beyond the end of the recording")

        labels = directory / "candidates"
        prediction = labels / "fixture/2/scene.json"
        prediction.parent.mkdir(parents=True)
        prediction.write_text(json.dumps({"scene_id": "2", "timestamp_ns": 100,
                                          "timestamp_domain": "fixture_clock", "type": "SceneSnapshot",
                                          "frame_id": "lidar_flu", "source": "prediction"}))
        stale = subprocess.run([*command, "2", "--session-labels", str(labels), "--inspect"],
                               capture_output=True, text=True)
        if stale.returncode == 0 or "do not match this session frame and timestamp" not in stale.stderr:
            raise RuntimeError("The app accepted prediction labels from a different measurement time")

        mapping = [executable, "lidar", "--map-session", str(directory), "--output", str(directory / "maps")]
        invalid_range = subprocess.run([*mapping, "--first", "2", "--last", "1"], capture_output=True, text=True)
        if invalid_range.returncode == 0 or "range containing at least two recorded scans" not in invalid_range.stderr:
            raise RuntimeError("The app accepted a reversed mapping range")
        frames[1]["timestamp_ns"] = frames[0]["timestamp_ns"]
        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
        duplicate_time = subprocess.run(mapping, capture_output=True, text=True)
        if duplicate_time.returncode == 0 or "ordered scan timestamps in one clock domain" not in duplicate_time.stderr:
            raise RuntimeError("The app accepted duplicate LiDAR timestamps for mapping")

        frames[1]["timestamp_ns"] = 200
        other_scene = {**frames[0], "scene": "other"}
        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in (frames[0], other_scene, frames[1])))
        scene = subprocess.run([*command, "3", "--session-scene", "--inspect"], capture_output=True, text=True)
        if scene.returncode or "2 frames | selected frame 2 points | profile kitti" not in scene.stdout:
            raise RuntimeError(scene.stderr or scene.stdout or "The LiDAR workspace did not open the selected scene")

        summary = directory / "summary.json"
        report_frame = {"session_frame": 2, "frame_id": "2", "timestamp_ns": 200, "ape_se3_m": .5}
        report = {"scene": "fixture", "timestamp_domain": "fixture_clock", "common_frames": 2,
                  "models": {"ICP": {"ape_se3_m": {"rmse": .4}, "worst_frames": [report_frame]}}}
        summary.write_text(json.dumps(report))
        review_command = [executable, "lidar", "--session", str(directory), "--session-report", str(summary),
                          "--session-scene", "--inspect"]
        review = subprocess.run(review_command, capture_output=True, text=True)
        if review.returncode or "2 frames | selected frame 2 points" not in review.stdout:
            raise RuntimeError(review.stderr or review.stdout or "The app did not resolve the report frame by source ID")
        report_frame["timestamp_ns"] = 201
        summary.write_text(json.dumps(report))
        stale_report = subprocess.run(review_command, capture_output=True, text=True)
        if stale_report.returncode == 0 or "does not match this session and timestamp" not in stale_report.stderr:
            raise RuntimeError("The app accepted an odometry report with a mismatched scan timestamp")

        loop_file = directory / "loop-review.json"
        anchor = {"recording": str(manifest), "scene": "fixture", "frame_id": "1",
                  "timestamp_ns": 100, "timestamp_domain": "fixture_clock"}
        query = {**anchor, "frame_id": "2", "timestamp_ns": 200}
        loop = {"type": "LoopClosureReview", "schema_version": 1, "candidates": [{
            "anchor": anchor, "query": query, "score": .4,
            "T_anchor_lidar_from_query_lidar": [[1, 0, 0, 3], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "reference_check": {"status": "unavailable"},
        }]}
        loop_file.write_text(json.dumps(loop))
        opened_loop = subprocess.run([executable, "lidar", "--inspect-loop", str(loop_file)],
                                     capture_output=True, text=True)
        if opened_loop.returncode or "Query in anchor coordinates: 3 0 0 m" not in opened_loop.stdout:
            raise RuntimeError(opened_loop.stderr or opened_loop.stdout or "The loop transform was not applied")


if __name__ == "__main__":
    run_session_check(sys.argv[1])

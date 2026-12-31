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
        # --help stops after Scene has accepted the session, without opening a window.
        scene_command = [executable, "--driving-perception", "--session", str(directory), "--session-frame"]
        inputs = [{**frames[0], "lidar": None}, {**frames[1], "cameras": []},
                  {**frames[0], "frame": "missing", "lidar": "missing.bin", "cameras": []}]
        manifest.write_text("".join(json.dumps(row) + "\n" for row in inputs))
        for index in ("1", "2"):
            result = subprocess.run([*scene_command, index, "--help"], capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr or "Scene rejected a single-sensor recording")
        for index, message in (("3", "No camera image or LiDAR scan"), ("4", "outside the frame list")):
            result = subprocess.run([*scene_command, index, "--help"], capture_output=True, text=True)
            if result.returncode == 0 or message not in result.stderr:
                raise RuntimeError("Scene accepted a missing or invalid session frame")

        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
        command = [executable, "lidar", "--session", str(directory), "--session-frame"]
        opened = subprocess.run([*command, "2", "--inspect"], capture_output=True, text=True)
        if opened.returncode or "frame 2.bin" not in opened.stdout or "first frame 2 points" not in opened.stdout:
            raise RuntimeError(opened.stderr or opened.stdout or "LiDAR session did not open the second scan")
        # A numbered filtered nuScenes scan has no format hint in the filename.
        scan = directory / "00000002.bin"
        scan.write_bytes(struct.pack("<5f", 10, 2, 0, .5, 7) * 4)
        nuscenes = {**frames[1], "lidar": scan.name, "dataset": "nuscenes",
                    "cameras": [{"camera_id": "CAM_FRONT", "image": "offline.png"}]}
        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in (frames[0], nuscenes)))
        opened = subprocess.run([*command, "2", "--inspect"], capture_output=True, text=True)
        if opened.returncode or "00000002.bin" not in opened.stdout or "first frame 4 points" not in opened.stdout:
            raise RuntimeError(opened.stderr or opened.stdout or "LiDAR session did not read the four nuScenes XYZIR points")
        no_image = subprocess.run([executable, "vision", *command[2:], "2", "--runtime-check"],
                                  capture_output=True, text=True)
        if no_image.returncode == 0 or "No camera image" not in no_image.stderr:
            raise RuntimeError("The Vision workspace accepted a frame with a missing camera image")
        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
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
        search = {**loop, "limits": {"reference_distance_m": 12},
                  "search": {"method": "InLiER", "scene": "fixture", "odometry": "GICP", "scans": 2, "gaps": 0,
                             "longest_interval_s": 1e-7, "threshold": .35, "exclusion_s": 1e-8, "departure_m": 24,
                             "coverage": {"accepted_scans": 2, "queries_with_candidate": 1, "reference_missing": 1,
                                          "outside_window": 1, "nearby_only": 0, "revisit_queries": 0,
                                          "consistent_queries": 0, "nonrevisit_queries": 0, "nonrevisit_with_candidate": 0}}}
        # The other scene occupies manifest row 2, even though only two scans were searched.
        pair = {**loop["candidates"][0], "anchor": {**anchor, "session_frame": 1},
                "query": {**query, "session_frame": 3}}
        search["candidates"] = [pair, {**pair, "score": .8, "T_anchor_lidar_from_query_lidar":
                                        [[1,0,0,4], [0,1,0,0], [0,0,1,0], [0,0,0,1]]}]
        loop_file.write_text(json.dumps(search))
        command = [executable, "lidar", "--inspect-loop", str(loop_file)]
        check = subprocess.run(command, capture_output=True, text=True)
        if check.returncode or "InLiER best per scan: 1" not in check.stdout or "Query in anchor coordinates: 4 0 0 m" not in check.stdout:
            raise RuntimeError(check.stderr or check.stdout or "Did not select the highest-scoring pair")
        # Reference pairs are diagnostic and never become extra review decisions.
        search["search"]["recording"] = str(manifest)
        search["search"]["coverage"].update(
            reference_missing=0, revisit_queries=1,
            misses=dict(not_verified=1, failed_verification=0, below_threshold=0, pose_disagreement=0))
        sample = dict(stage="not_verified", anchor=pair["anchor"], query=pair["query"],
                      reference_transform=pair["T_anchor_lidar_from_query_lidar"], distance_m=3.,
                      overlap=.75, heading_deg=0., anchor_cells=2, anchor_supported=1, query_cells=1,
                      query_supported=1, crosses_gap=False, odometry_error_m=.4, odometry_error_deg=.5)
        search["revisit_diagnostics"] = dict(schema_version=1, voxel_m=.5, support_m=.75, min_range_m=3.,
                                             max_range_m=50., rows=[sample])
        loop_file.write_text(json.dumps(search))
        check = subprocess.run(command, capture_output=True, text=True)
        if check.returncode or "Reference pairs for inspection: 1" not in check.stdout or "Loop candidates: 2" not in check.stdout:
            raise RuntimeError(check.stderr or check.stdout or "Missing separate diagnostic pair")
        for invalid in (dict(stage="matched"), dict(overlap=.9), dict(anchor_supported=3),
                        dict(query={**sample["query"], "timestamp_ns": 201}), dict(crosses_gap=True)):
            search["revisit_diagnostics"]["rows"] = [{**sample, **invalid}]
            loop_file.write_text(json.dumps(search))
            if not subprocess.run(command, capture_output=True).returncode:
                raise RuntimeError(f"Accepted invalid diagnostic pair {invalid}")
        del search["revisit_diagnostics"]
        search["search"]["coverage"]["queries_with_candidate"] = 2
        loop_file.write_text(json.dumps(search))
        if not subprocess.run(command, capture_output=True).returncode:
            raise RuntimeError("Accepted duplicate queries in the InLiER summary")
        kiss = {**loop["candidates"][0], "type": "KissMatcherAlignment", "schema_version": 1, "dataset_only": True,
                "units": "meters", "status": "estimated", "algorithm": {"name": "KISS-Matcher", "version": "1.0.2"},
                "registration": {"rotation_inliers": 9, "final_inliers": 7, "elapsed_ms": 4.1, "upstream_valid": True},
                "reference_check": {"status": "measured", "reference_distance_m": 2.,
                                    "translation_error_m": 1., "rotation_error_deg": 0.}}
        kiss.pop("score")
        loop_file.write_text(json.dumps(kiss))
        estimate = subprocess.run([executable, "lidar", "--inspect-loop", str(loop_file)], capture_output=True, text=True)
        if (estimate.returncode or "KISS-Matcher alignments: 1" not in estimate.stdout or
                "Alignment error: 1 m / 0 deg" not in estimate.stdout):
            raise RuntimeError(estimate.stderr or estimate.stdout or "KISS-Matcher did not retain separate reference evidence")


def run_loop_map_check(executable):
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        rows = []
        for name, correction in (("prior", 0), ("revisit", 2)):
            recording = directory / name
            recording.mkdir()
            (recording / "scan.bin").write_bytes(struct.pack("<4f", 10, 2, 0, .5))
            manifest = recording / "frames.jsonl"
            frame = {"scene": "fixture", "frame": "1", "lidar": "scan.bin", "dataset": "kitti-raw",
                     "timestamp_ns": 10, "timestamp_domain": "clock", "cameras": []}
            manifest.write_text("".join(json.dumps(row) + "\n" for row in
                                        (frame, {**frame, "frame": "2", "timestamp_ns": 20})))
            rows.append({"recording": str(manifest), "scene": "fixture", "frame_id": "1", "timestamp_ns": 10,
                         "timestamp_domain": "clock", "segment_start": True, "initial": [0, 0, 0, 0, 0, 0, 1],
                         "optimized": [correction, 0, 0, 0, 0, 0, 1]})
        graph = {"type": "LoopPoseGraph", "schema_version": 1, "pose_count": 2, "scan_poses": rows}
        report = directory / "summary.json"
        report.write_text(json.dumps(graph))
        command = [executable, "lidar", "--rebuild-loop-maps", str(directory), "--voxel", "0.2"]
        result = Path(subprocess.check_output(command, text=True).strip())
        lidar_only = [executable, "lidar", "--session", rows[0]["recording"], "--session-scene", "--inspect"]
        opened = subprocess.run(lidar_only, capture_output=True, text=True)
        assert opened.returncode == 0 and "2 frames | selected frame 1 points" in opened.stdout, opened.stderr

        def coordinates(name, folder=result):
            payload = (folder / name).read_bytes().split(b"DATA binary\n", 1)[1]
            return [xyz for xyz in struct.iter_unpack("<3f", payload)]

        assert coordinates("initial.pcd") == [(10., 2., 0.)]
        assert coordinates("optimized.pcd") == [(10., 2., 0.), (12., 2., 0.)]
        comparison = result / "comparison.json"
        saved = json.loads(comparison.read_text())
        assert saved["pose_graph_snapshot"] == graph
        inspect = [executable, "lidar", "--inspect-loop-maps", str(comparison)]
        rows[1]["timestamp_ns"] = 11
        report.write_text(json.dumps(graph))
        assert "1 initial / 2 optimized points | 0.2 m voxels | 2 saved poses" in subprocess.check_output(inspect, text=True)
        bad = {**saved, "maps": [dict(saved["maps"][0], points=9), saved["maps"][1]]}
        comparison.write_text(json.dumps(bad))
        damaged = subprocess.run(inspect, capture_output=True, text=True)
        assert damaged.returncode != 0 and "Point count does not match" in damaged.stderr
        saved.pop("pose_graph_snapshot")
        comparison.write_text(json.dumps(saved))
        legacy = subprocess.check_output(inspect, text=True)
        assert "1 initial / 2 optimized points" in legacy and "saved poses" not in legacy
        invalid = subprocess.run(command, capture_output=True, text=True)
        assert invalid.returncode != 0 and "does not match a unique source scan" in invalid.stderr
        assert list(directory.glob("maps-*")) == [result]

        rows[1]["timestamp_ns"] = 10
        for row, delta in zip(rows, (1, 2)):
            row["initial"][0], row["optimized"][0] = 100, 100 + delta
        graph["gnss"] = {"reference_world_frame": "fixture_enu"}
        report.write_text(json.dumps(graph))
        absolute = Path(subprocess.check_output(command, text=True).strip())
        assert coordinates("initial.pcd", absolute) == [(110., 2., 0.)]
        assert coordinates("optimized.pcd", absolute) == [(111., 2., 0.), (112., 2., 0.)]

        # Both graphs share scans, but changing one pose only invalidates its own saved maps.
        second = directory / "second-graph"
        second.mkdir()
        (second / "summary.json").write_text(report.read_text())
        queue = directory / "map-queue"
        helper = Path(__file__).resolve().parents[1] / "tools/loop_map_queue.py"
        refresh = [sys.executable, str(helper), "--queue", str(queue), "--runner", executable,
                   "--graph", str(directory), "--graph", str(second), "--voxel", ".2"]

        def update(expected):
            subprocess.run(refresh, check=True, capture_output=True, text=True)
            jobs = json.loads((queue / "queue.json").read_text())["jobs"]
            assert [job["status"] for job in jobs] == expected
            return [Path(job["output"]) / "maps-1" for job in jobs]

        first, other = update(["complete", "complete"])
        assert update(["cached", "cached"]) == [first, other]
        rows[1]["optimized"][0] = 103
        report.write_text(json.dumps(graph))
        revised, unchanged = update(["complete", "cached"])
        assert unchanged == other and revised != first
        assert coordinates("optimized.pcd", revised) == [(111., 2., 0.), (113., 2., 0.)]
        assert coordinates("optimized.pcd", first) == [(111., 2., 0.), (112., 2., 0.)]
        # Changing a referenced cloud invalidates both graphs, even with unchanged poses.
        (directory / "prior/scan.bin").write_bytes(struct.pack("<4f", 13, 2, 0, .5))
        revised, rebuilt = update(["complete", "complete"])
        assert rebuilt != other
        assert sorted(coordinates("optimized.pcd", revised)) == [(113., 2., 0.), (114., 2., 0.)]


def run_motion_check(executable):
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        frames = []
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 4), }"
        header += b" " * (-(len(header) + 11) % 64) + b"\n"
        for index, stamp in enumerate((1_000_000_000, 1_100_000_000)):
            scan = directory / f"{index}.npy"
            scan.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
                             + struct.pack("<8f", 10, 2, 0, .5, 15, 2, 0, .5))
            scan.with_suffix(".times").write_bytes(struct.pack("<8sqq2I", b"SCANTIME", stamp - 5, stamp, 0, 10))
            frames.append({"scene": "fixture", "frame": str(index), "lidar": scan.name, "dataset": "boreas",
                           "timestamp_ns": stamp, "timestamp_domain": "clock", "cameras": []})
        (directory / "frames.jsonl").write_text("".join(json.dumps(frame) + "\n" for frame in frames))
        metadata_path = directory / "session-imu.json"
        metadata = {"type": "PreparedLidarImu", "schema_version": 1, "scene": "fixture", "timestamp_domain": "clock",
                    "source": "fixture IMU", "imu_frame": "fixture_imu", "lidar_frame": "fixture_lidar"}
        metadata_path.write_text(json.dumps(metadata))
        (directory / "imu-from-lidar.txt").write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n")
        (directory / "timed-imu.tsv").write_text("".join(f"{stamp}\t0\t0\t9.81\t0\t0\t0\n"
                                                      for stamp in range(900_000_000, 1_200_000_001, 5_000_000)))
        command = [executable, "lidar", "--session", str(directory), "--session-scene", "--inspect"]
        validated = subprocess.check_output(command, text=True)
        assert "fixture IMU (61 samples, 0 ms skew)" in validated
        metadata_path.write_text(json.dumps({**metadata, "timestamp_domain": "unrelated"}))
        mismatch = subprocess.run(command, capture_output=True, text=True)
        assert mismatch.returncode and "must share a clock" in mismatch.stderr
        metadata_path.write_text(json.dumps(metadata))
        (directory / "1.times").write_bytes(struct.pack("<8sqq2I", b"SCANTIME", 1_100_000_000, 1_100_000_001, 0, 10))
        unmatched = subprocess.run(command, capture_output=True, text=True)
        assert unmatched.returncode and "Point timestamps do not match the prepared scan" in unmatched.stderr


def run_quality_check(executable):
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for name in ("scan.bin", "front.png", "side.png"):
            (directory / name).touch()
        pose = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        front = {"camera_id": "front", "image": "front.png", "timestamp_ns": 120_000_000,
                 "timestamp_domain": "shared", "calibrated": True,
                 "K": [[600, 0, 320], [0, 600, 240], [0, 0, 1]], "T_camera_source": pose}
        side = {**front, "camera_id": "side", "image": "side.png", "timestamp_ns": 74_000_000}
        good = {"scene": "drive", "frame": "first", "lidar": "scan.bin", "timestamp_ns": 100_000_000,
                "timestamp_domain": "shared", "cameras": [front, side],
                "ego_timestamp_ns": 100_000_000, "world_from_ego": pose, "world_from_lidar": pose}
        bad_front = {**front, "timestamp_domain": "unrelated", "image": "missing.png",
                     "K": [[-600, 0, 320], [0, 600, 240], [0, 0, 1]]}
        bad = {**good, "frame": "second", "lidar": "missing.bin", "timestamp_ns": 99_000_000,
               "cameras": [bad_front], "ego_timestamp_ns": 124_000_000,
               "world_from_ego": None, "world_from_lidar": [[2, 0, 0, 0], *pose[1:]]}
        other = {**good, "scene": "other", "cameras": [front]}
        gap_frames = [
            {**good, "scene": "gap", "frame": str(index), "timestamp_ns": time, "ego_timestamp_ns": time,
             "cameras": [{**front, "timestamp_ns": time}]}
            for index, time in enumerate((0, 100_000_000, 200_000_000, 700_000_000))
        ]
        manifest = directory / "frames.jsonl"
        manifest.write_text("".join(json.dumps(frame) + "\n" for frame in (good, other, bad, *gap_frames)))
        command = [executable, "--session-quality", str(directory)]
        report = json.loads(subprocess.check_output(command, text=True))
        drive = report["scenes"]["drive"]
        assert drive["frames"] == drive["affected_frames"] == 2
        assert drive["cameras"]["front"] == {"paired": 1, "above_limit": 0, "p95_ms": 20., "maximum_ms": 20.}
        assert drive["cameras"]["side"]["above_limit"] == 1
        assert report["scenes"]["other"]["issues"] == []
        gap = report["scenes"]["gap"]
        assert gap["affected_frames"] == 1 and gap["typical_scan_interval_ms"] == 100.
        assert gap["issues"][0]["code"] == "scan_gap" and gap["issues"][0]["interval_ms"] == 500.
        assert "offset_ms" not in gap["issues"][0]
        findings = {(row["session_frame"], row["sensor"], row.get("camera_id"), row["code"]): row
                    for row in drive["issues"]}
        assert findings[1, "camera", "side", "time_offset"]["offset_ms"] == -26.
        assert findings[3, "ego", None, "time_offset"]["offset_ms"] == 25.
        assert findings[3, "camera", "front", "clock_mismatch"]["frame_id"] == "second"
        assert (3, "camera", "front", "missing_image") in findings
        assert (3, "camera", "front", "invalid_calibration") in findings
        assert (3, "camera", "side", "missing_camera") in findings
        assert (3, "lidar", None, "missing_scan") in findings
        assert (3, "lidar", None, "scan_order") in findings
        assert (3, "lidar", None, "invalid_pose") in findings
        assert (3, "ego", None, "missing_pose") in findings
        looser = json.loads(subprocess.check_output([*command, "--max-skew-ms", "26"], text=True))
        assert looser["scenes"]["drive"]["cameras"]["side"]["above_limit"] == 0
        invalid = subprocess.run([*command, "--max-skew-ms", "nan"], capture_output=True, text=True)
        assert invalid.returncode != 0 and "finite and nonnegative" in invalid.stderr


if __name__ == "__main__":
    run_session_check(sys.argv[1])
    run_loop_map_check(sys.argv[1])
    run_motion_check(sys.argv[1])
    run_quality_check(sys.argv[1])

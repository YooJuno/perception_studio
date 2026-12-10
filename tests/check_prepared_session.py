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


if __name__ == "__main__":
    run_session_check(sys.argv[1])

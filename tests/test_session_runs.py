import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.perception_data import transform
from tools.session_runs import changed, inventory, tracklets


class SessionRunsTests(unittest.TestCase):
    def test_calibration_only_invalidates_affected_session_and_label_stages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "scan.bin"
            payload.write_bytes(b"recorded input")
            matrix = transform(np.eye(3), (0, 0, 1.73)).tolist()
            camera = {"camera_id": "front", "image": str(payload), "calibration_id": "example",
                      "calibrated": True, "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                      "image_size": [640, 480], "T_camera_source": matrix,
                      "timestamp_domain": "fixture", "timestamp_ns": 1_010_000_000}
            row = {"frame": "12", "dataset": "fixture", "scene": "drive-1", "cloud": str(payload),
                   "timestamp_domain": "fixture", "timestamp_ns": 1_000_000_000,
                   "detector_from_lidar": matrix, "cameras": [camera]}
            manifest = root / "frames.jsonl"
            manifest.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, scene="drive-2")) + "\n")
            first = inventory(root, {}, {}, 50_000_000)
            previous = json.loads(manifest.read_text().splitlines()[1])
            camera["K"][0][0] = 501
            manifest.write_text(json.dumps(row) + "\n" + json.dumps(previous) + "\n")
            second = inventory(root, {}, {}, 50_000_000)
            self.assertEqual(second["sessions"]["drive-1"]["qa"]["camera_skew"]["front"]["p95_ms"], 10.0)
            self.assertEqual(changed(first, second), {"removed": [], "reprocess": {
                "drive-1": {"inputs": ["camera_calibration"], "stages": ["camera_labels", "training_export"]}}})

    def test_world_tracklets_keep_coasting_separate_from_observations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = {"scene": "drive", "frame": "ab", "timestamp_ns": 100, "timestamp_domain": "clock",
                   "ego_timestamp_ns": 100, "detector_from_lidar": transform(np.eye(3), (0, 0, 2)).tolist(),
                   "world_from_lidar": transform(np.eye(3), (100, 0, 2)).tolist()}
            (root / "frames.jsonl").write_text(json.dumps(row) + "\n")
            path = root / "tracks.tsv"
            path.write_text("scene\tframe\tprofile\tid\tclass_id\tx\ty\tz\tscore\tconfirmed\tpredicted\n"
                            "drive\tab\tstudio\t1\t0\t7\t1\t2\t0.7\t1\t1\n")
            track, = tracklets(root, path, "studio", 50_000_000)
            result, = track["observations"]
            self.assertEqual(result["center_world_m"], [107, 1, 2])
            self.assertEqual(result["evidence"], "predicted_gap")

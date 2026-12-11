import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.loop_closures import export_closures, stage_recording


class LoopClosuresTests(unittest.TestCase):
    def test_candidate_uses_original_scan_ids_and_query_to_anchor_transform(self):
        first = {"scene": "fixture", "frame_id": "one", "timestamp_ns": 1317042272360000001, "timestamp_domain": "clock"}
        second = {**first, "frame_id": "two", "timestamp_ns": first["timestamp_ns"] + 100000002}
        frames = [first, second]
        row = {"db_scan_idx": 0, "q_scan_idx": 1, "db_stamp": 0, "q_stamp": .1,
               "tx": 3, "ty": 0, "tz": 0, "score": .6, "rank": 0, "refined": 1}
        row.update({f"r{i}{j}": int(i == j) for i in range(3) for j in range(3)})
        with TemporaryDirectory() as directory:
            source = Path(directory) / "closures.csv"
            result = Path(directory) / "closures.jsonl"
            with source.open("w", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=row.keys())
                writer.writeheader()
                writer.writerow({**row, "q_scan_idx": 0, "q_stamp": 0})
                writer.writerow(row)
            self.assertEqual(export_closures(source, result, frames, frames), 1)
            closure = json.loads(result.read_text())
            self.assertEqual((closure["anchor"]["frame_id"], closure["query"]["frame_id"]), ("one", "two"))
            self.assertEqual(closure["T_anchor_lidar_from_query_lidar"][0][3], 3)
            with self.assertRaisesRegex(ValueError, "timestamp does not match"):
                export_closures(source, Path(directory) / "stale.jsonl",
                                [first, {**second, "timestamp_ns": first["timestamp_ns"] + 400000000}], frames)

    def test_stage_numpy_scans_in_original_inlier_xyzi_layout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "frames.jsonl"
            frames = [{"scene": "revisit", "frame": str(index), "timestamp_ns": index,
                       "timestamp_domain": "boreas_unix", "lidar": f"{index}.npy", "dataset": "boreas"}
                      for index in (1, 2)]
            manifest.write_text("".join(json.dumps(frame) + "\n" for frame in frames))
            np.save(root / "1.npy", np.array([[1, 2, 3]], dtype=np.float32))
            np.save(root / "2.npy", np.array([[4, 5, 6, .7]], dtype=np.float64))
            trajectory = root / "trajectory.csv"
            trajectory.write_text("timestamp_ns,status,x_m,y_m,z_m,qx,qy,qz,qw\n"
                                  "1,Origin,0,0,0,0,0,0,1\n2,Registered,1,0,0,0,0,0,1\n")
            staged = root / "staged"
            selected = stage_recording(root, trajectory, None, staged)
            self.assertEqual([row["frame_id"] for row in selected], ["1", "2"])
            np.testing.assert_allclose(np.fromfile(staged / "scans/00000000.bin", dtype="<f4"), [1, 2, 3, 0])
            np.testing.assert_allclose(np.fromfile(staged / "scans/00000001.bin", dtype="<f4"), [4, 5, 6, .7])

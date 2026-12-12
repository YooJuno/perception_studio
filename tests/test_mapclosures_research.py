"""Check typed LiDAR inputs and the authors' closure transform convention."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.mapclosures_research import ScanSequence, candidate_reports, scene_inputs


class MapClosuresResearchTests(unittest.TestCase):
    def test_nuscenes_xyz_reaches_upstream_without_ring_or_reference_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            manifest = folder / "frames.jsonl"
            xyzir = np.arange(30, dtype="<f4").reshape(6, 5)
            frames = []
            for timestamp in (10, 20):
                filename = f"{timestamp}.bin"
                xyzir.tofile(folder / filename)
                frames.append({"scene": "sample", "frame": str(timestamp), "dataset": "nuscenes",
                               "timestamp_ns": timestamp, "timestamp_domain": "fixture", "lidar": filename,
                               "world_from_lidar": np.eye(4).tolist()})
            manifest.write_text("\n".join(json.dumps(frame) for frame in frames))
            scans, reference_frames, manifest_sha = scene_inputs(manifest, "sample")
            dataset = ScanSequence(scans)
            xyz, times = dataset[0]
            self.assertEqual(manifest_sha, sha256(manifest.read_bytes()).hexdigest())
            self.assertEqual(dataset.scans[0]["scan_sha256"], sha256(xyzir.tobytes()).hexdigest())
            np.testing.assert_array_equal(xyz, xyzir[:, :3])
            self.assertEqual(xyz.dtype, np.float64)
            self.assertEqual(times.size, 0)
            self.assertNotIn("world_from_lidar", dataset.scans[0])
            self.assertEqual(reference_frames, frames)

    def test_candidate_uses_reference_as_anchor_and_keeps_unscored_accepted_rows(self):
        query_from_anchor = np.array([[0., -1., 0., 3.], [1., 0., 0., -5.],
                                      [0., 0., 1., 2.], [0., 0., 0., 1.]])
        application_pose = np.linalg.inv(query_from_anchor)
        upstream_row = np.r_[0, 1, query_from_anchor.flatten()]
        local_maps = [{"origin": {"frame_id": "anchor"}}, {"origin": {"frame_id": "query"}}]
        accepted = [(0, 1, 7)]
        candidate, = candidate_reports([upstream_row], accepted, local_maps, {0: np.eye(4), 1: application_pose})
        np.testing.assert_array_equal(candidate["T_anchor_lidar_from_query_lidar"], application_pose)
        self.assertEqual(candidate["anchor"]["frame_id"], "anchor")
        self.assertEqual(candidate["query"]["frame_id"], "query")
        self.assertEqual(candidate["number_of_inliers"], 7)
        self.assertEqual(candidate["reference_check"]["translation_error_m"], 0.)
        self.assertEqual(candidate["reference_check"]["rotation_error_deg"], 0.)
        unscored, = candidate_reports([upstream_row], accepted, local_maps, {})
        self.assertEqual(unscored["reference_check"]["status"], "unavailable")
        self.assertEqual(unscored["T_anchor_lidar_from_query_lidar"], candidate["T_anchor_lidar_from_query_lidar"])


if __name__ == "__main__":
    unittest.main()

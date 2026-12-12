import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.static_scene import generate


def fixture(root):
    frames, observations = [], []
    for i in range(8):
        stamp = 1_000_000_000_000_000_000 + i * 200_000_000
        rotation = Rotation.from_euler("z", i * 20, degrees=True).as_matrix()
        center = np.array([10. + i * .3, 0., 1.])
        local = np.array([[.1 * i, .2, .2], [.1 * i, -.2, -.2]])
        xyz = local @ rotation.T + center
        if i == 4:
            xyz = np.empty((0, 3))
        xyz = np.vstack([xyz, [25., 5., 1.], [10. + i * .3, 0., -.5]])
        points = np.c_[xyz, np.full(len(xyz), .7), np.zeros(len(xyz))]
        scan = root / f"{i}.bin"
        points.astype("<f4").tofile(scan)
        pose = np.eye(4)
        pose[1, 3] = .5 * i
        capture = dict(frame=str(i), timestamp_ns=stamp, timestamp_domain="fixture")
        frames.append(dict(capture, scene="scene", dataset="nuscenes", cameras=[], lidar=scan.name,
                           ego_timestamp_ns=stamp, world_from_lidar=pose.tolist()))
        box = dict(center_m=center.tolist(), size_m=[3., 2., 2.], orientation_xyzw=Rotation.from_matrix(rotation).as_quat().tolist())
        observations.append(dict(capture, class_name="car", state="rejected" if i == 5 else "accepted",
                                 evidence="predicted_gap" if i == 6 else "interpolated" if i == 7 else "observed",
                                 source_track_id="old-id", box_lidar=box))
    manifest = root / "frames.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in frames))
    tracks = [dict(scene="scene", profile="studio", track_id="../../car", source_track_ids=["old-id"],
                   observations=observations),
              dict(scene="scene", profile="studio", track_id="overlap", observations=[observations[3]])]
    revision = root / "tracks.json"
    revision.write_text(json.dumps(dict(type="ReviewedTracklets", schema_version=1, version=4,
                                       recording=str(manifest), units="meters", frame_id="lidar_flu", tracks=tracks)))
    return manifest, revision


def read_pcd(path):
    payload = path.read_bytes().split(b"DATA binary\n", 1)[1]
    return np.frombuffer(payload, dtype="<f4").reshape(-1, 4)


class ObjectCloudTests(unittest.TestCase):
    def test_rotation_overlap_and_unmeasured_history(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, revision = fixture(root)
            output = root / "result"
            report = generate(manifest, revision, output, .3, 1., 0., scene="scene", profile="studio", object_voxel=.03)
            data = json.loads((output / report["object_clouds"]).read_text())
            car = data["tracks"][0]
            self.assertEqual((car["measured_scans"], car["measured_points"], car["points"]), (3, 6, 6))
            self.assertEqual([row["status"] for row in car["observations"]],
                             ["measured", "measured", "measured", "empty", "empty", "rejected", "unmeasured", "unmeasured"])
            self.assertEqual(car["observations"][3]["overlap_points"], 2)
            self.assertEqual(car["unmeasured_observations"], 2)
            np.testing.assert_allclose(read_pcd(output / car["cloud"])[:, 2], [-.2, .2] * 3, atol=1e-5)
            first = car["observations"][0]
            np.testing.assert_array_equal(np.load(output / first["source_point_indices"]), [0, 1])
            np.testing.assert_allclose(read_pcd(output / first["cloud"])[:, :3], [[0, -.2, -.2], [0, .2, .2]], atol=1e-5)
            self.assertEqual(data["revision"], 4)
            self.assertEqual(json.loads((output / data["track_revision"]).read_text())["version"], 4)
            self.assertTrue((output / "objects/source-frames.jsonl").is_file())
            self.assertTrue(all((output / t["cloud"]).resolve().is_relative_to(output) for t in data["tracks"]))
            # Reference fixture points are known independently of the detector boxes.
            self.assertEqual(len(read_pcd(output / car["cloud"])), 6)  # all six are real object returns
            second = root / "repeat"
            generate(manifest, revision, second, .3, 1., 0., scene="scene", profile="studio", object_voxel=.03)
            self.assertEqual((output / car["cloud"]).read_bytes(), (second / car["cloud"]).read_bytes())
            with self.assertRaises(FileExistsError):
                generate(manifest, revision, output, .3, 1., 0., scene="scene", profile="studio", object_voxel=.03)

    def test_mismatched_capture_and_recording_are_not_published(self):
        for change in ("timestamp", "recording", "pose", "voxel"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory)
                manifest, revision = fixture(root)
                data = json.loads(revision.read_text())
                if change == "timestamp":
                    data["tracks"][0]["observations"][0]["timestamp_ns"] += 1
                if change == "recording":
                    data["recording"] = str(root / "different.jsonl")
                if change == "pose":
                    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
                    rows[0].pop("world_from_lidar")
                    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
                revision.write_text(json.dumps(data))
                output = root / "failed"
                with self.assertRaises(ValueError):
                    generate(manifest, revision, output, .3, 1., 0., scene="scene", profile="studio",
                             object_voxel=float("nan") if change == "voxel" else .03)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

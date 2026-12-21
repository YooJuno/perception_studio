import tempfile
from pathlib import Path
import unittest
from zipfile import ZipFile

import numpy as np

from tools.driving_perception import SceneTracker
from tools.fusion_tracker import mini_policy
from tools.kradar_id_review import compare, links, replay
from tools.kradar_sequence import Keyframe, load_sequence


def sequence(n=10):
    frames = []
    for i in range(n):
        pose = np.eye(4)
        pose[0, 3] = 1.5 * i
        # A 25 m/s vehicle ahead of a 15 m/s recording car. Local IDs change every frame.
        labels = [(i, i-1, "Sedan", np.array([24.+i, 0., 0., 0., 2., 1., .7]))]
        frames.append(Keyframe(str(i), str(i*3), i*100_000_000, i*100_000_000-1, pose, labels))
    return frames


class TestKradarSequence(unittest.TestCase):
    def test_pairs_by_header_not_by_row_or_floating_second(self):
        with tempfile.TemporaryDirectory() as td:
            metadata = Path(td)/"58_meta.zip"
            poses = Path(td)/"gt_58.txt"
            with ZipFile(metadata, "w") as archive:
                archive.writestr("58_meta/info_label/00006_00004.txt",
                                 "* idx(tesseract_os2-64_cam-front_os1-128_cam-lrr)="
                                 "00006_00004_00013_00004_00001, timestamp=1647650394.531374413\n"
                                 "*, 5, -1, Bus or Truck, 16., -3., -.8, 0., 5., 1.5, 1.5\n")
                archive.writestr("58_meta/time_info/os2-64.txt", "os2-64_00004.pcd, 1647650394.531374413\n")
                archive.writestr("58_meta/time_info/cam-front.txt", "cam-front_00013.png, 1647650394.531374412\n")
                archive.writestr("58_meta/info_calib/calib_radar_lidar.txt", "frame difference,x,y\n5,-2.54,0.3\n")
            row = "1 0 0 1 0 1 0 2 0 0 1 3\n"
            poses.write_text(row)
            f, = load_sequence(metadata, poses)
            self.assertEqual((f.lidar, f.camera, f.timestamp_ns-f.camera_ns), ("00004", "00013", 1))
            self.assertEqual(f.labels[0][:3], (5, -1, "Bus or Truck"))
            self.assertEqual(f.radar_to_lidar_m, (2.54, -.3, -.7))
            np.testing.assert_allclose(f.labels[0][-1][:3], [18.54, -3.3, -1.5])
            np.testing.assert_equal(f.world_from_lidar[:3, 3], [1., 2., 3.])
            for invalid in (row*2, row.replace("1 0 0", "-1 0 0")):
                poses.write_text(invalid)
                with self.assertRaises(ValueError):
                    load_sequence(metadata, poses)
            poses.write_text(row)
            with ZipFile(metadata, "a") as archive:
                archive.writestr("58_meta/info_label/00007_00005.txt",
                                 "* idx(tesseract_os2-64_cam-front_os1-128_cam-lrr)="
                                 "00007_00005_00013_00004_00001, timestamp=1647650394.631374413\n")
            poses.write_text(row*2)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                load_sequence(metadata, poses)

    def test_matched_endpoints_and_masked_frames_are_unobserved(self):
        frames = sequence()
        observations = replay(frames, gap=3, period=7)
        self.assertEqual(observations[4:7], [{}, {}, {}])
        self.assertEqual(observations[0][0], observations[7][7])
        result = compare(frames, gap=3, period=7)
        self.assertEqual(result["totals"]["all_links"], 9)
        self.assertEqual(result["totals"]["all_normal_changes"], 0)
        self.assertEqual(result["totals"]["links"], 6)
        self.assertEqual(result["totals"]["recovery_links"], 1)
        self.assertEqual(result["changes"], [])

    def test_only_comparable_links_are_scored_across_expiry(self):
        frames = sequence(18)
        result = compare(frames, gap=13, period=16)
        self.assertEqual(result["totals"]["new_changes"], 1)
        self.assertEqual(result["changes"][0]["previous_index"], 2)
        self.assertTrue(result["changes"][0]["recovery"])
        self.assertEqual(result["changes"][0]["lidar"], "16")
        frames[8].labels.clear()
        result = compare(frames, gap=13, period=16)
        self.assertEqual(result["totals"]["recovery_links"], 0)
        self.assertEqual(result["excluded"]["missing"], 1)
        self.assertEqual(result["changes"], [])

    def test_adaptive_comparison_scores_the_same_annotation_links(self):
        frames = sequence()
        history = replay(frames, gap=3, period=7, adaptive_policy=mini_policy())
        self.assertEqual(history[4:7], [{}, {}, {}])
        self.assertTrue(history[0][0].startswith("track-"))
        result = compare(frames, gap=3, period=7, elevation=True)
        for profile, elevation in (("adaptive", False), ("adaptive_elevation", True)):
            self.assertEqual(result[profile]["policy"]["vehicle_elevation"], elevation)
            for key in ("all_links", "links", "recovery_links"):
                self.assertEqual(result[profile]["totals"][key], result["totals"][key])

    def test_broken_or_duplicate_references_do_not_count_as_swaps(self):
        frames = sequence(5)
        frames[1].labels.append((12, 0, "Sedan", frames[1].labels[0][-1]))
        frames[2].labels[0] = (2, 1, "Bus or Truck", frames[2].labels[0][-1])
        frames[4].labels[0][-1][0] += 100
        _, excluded = links(frames)
        self.assertEqual(excluded, dict(ambiguous=2, class_change=2, jump=1))

    def test_new_vehicle_gate_stays_axial_local_and_short_lived(self):
        frame = dict(timestamp_ns=0, world_from_lidar=np.eye(4), world_from_ego=np.eye(4))
        vehicle = dict(class_name="car", camera_recovered=False, center=[10., 0., 0.],
                       camera_evidence=[], orientation_xyzw=[0., 0., 0., 1.])

        def keeps_id(x, y=0., dt=100_000_000, **kwargs):
            tracker = SceneTracker(0)
            first = tracker.update(frame, [vehicle])[0]
            second = dict(vehicle, center=[x, y, 0.], **kwargs)
            objects = tracker.update(dict(frame, timestamp_ns=dt), [second])
            current, = [item for item in objects if not item["coasting"]]
            return first["id"] == current["id"]

        self.assertTrue(keeps_id(12.55))
        self.assertTrue(keeps_id(7.45, orientation_xyzw=[0., 0., 1., 0.]))
        self.assertFalse(keeps_id(10., 2.55))
        self.assertFalse(keeps_id(12.55, frustum=True))
        self.assertFalse(keeps_id(12.55, orientation_xyzw=[0., 0., .70710678, .70710678]))
        self.assertFalse(keeps_id(13.7))
        self.assertFalse(keeps_id(19., dt=500_000_000))


if __name__ == "__main__":
    unittest.main()

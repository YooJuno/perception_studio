from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.occtrack360_sequence import (
    CAMERA_MASKS, RECORD, capture_indices, observed_world_center, pack_frame, timestamp_stamp, verified_velodyne_pose,
)


class OccTrack360SequenceTest(unittest.TestCase):
    def test_track_position_uses_capture_pose_and_velodyne_offset(self):
        pose = np.eye(4)
        pose[:3,3] = [10.,2.,0.]
        camera_from_velodyne = np.eye(4)
        camera_from_velodyne[1,3] = 1.
        with TemporaryDirectory() as work:
            path = Path(work) / "frame.npz"
            np.savez(path,ego2global=pose)
            world = verified_velodyne_pose(path,197,{197:pose},camera_from_velodyne)
            np.testing.assert_allclose(observed_world_center(np.array([(1,2,0,10,7,0)],dtype=RECORD),world),
                                       [10.3,-22.1,-1.9])
            with self.assertRaisesRegex(ValueError,"poses disagree"):
                verified_velodyne_pose(path,197,{197:np.eye(4)},camera_from_velodyne)

    def test_compact_scan_index_uses_original_capture_number(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "kitti_360_match.txt"
            path.write_text("drive_6 0000000197.png 000100.png\ndrive_9 0000000250.png 000100.png\n")
            self.assertEqual(capture_indices(path,"drive_6"),{100:197})

    def test_voxel_encoding_preserves_one_shared_id_and_four_masks(self):
        shape = (2, 3, 2)
        labels = np.zeros(shape, dtype=np.int32)
        labels[1, 2, 0] = 10
        instances = np.zeros_like(labels)
        instances[1, 2, 0] = 26024
        masks = {key: np.zeros(shape, dtype=bool) for key in CAMERA_MASKS}
        masks[CAMERA_MASKS[0]][1, 2, 0] = True
        masks[CAMERA_MASKS[2]][1, 2, 0] = True
        with TemporaryDirectory() as work:
            path = Path(work) / "frame.npz"
            np.savez(path, semantics=labels, instances=instances, **masks)
            with patch("tools.occtrack360_sequence.GRID", shape):
                packed = pack_frame(path, {10: "car"})
        self.assertEqual(RECORD.itemsize, 10)
        self.assertEqual(packed.tolist(), [(1, 2, 0, 10, 26024, 5)])

    def test_preserves_all_nine_digits_of_scan_time(self):
        before = timestamp_stamp("2013-05-28 10:37:26.690439865")
        after = timestamp_stamp("2013-05-28 10:37:27.001234567")
        self.assertEqual(after-before, 310794702)

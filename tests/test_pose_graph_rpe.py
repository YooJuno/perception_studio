from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.pose_graph_rpe import reference_runs, score_run


class PoseGraphRelativeErrorTests(unittest.TestCase):
    def test_reference_runs_end_at_missing_poses_and_odometry_boundaries(self):
        class References:
            def resolve(self, row):
                pose = None if row["timestamp_ns"] == 300 else np.eye(4)
                return row["recording"], pose, None

        nodes = [("capture", "scene", str(i), 100 * i, "clock") for i in range(1, 8)]
        runs = list(reference_runs(nodes, [[0, 1, 2, 3], [4, 5, 6]], References()))
        self.assertEqual([[record[0] for record in run] for run in runs], [[0, 1], [3], [4, 5, 6]])

    def test_evo_compares_the_same_reference_pairs_in_both_trajectories(self):
        binary = shutil.which("evo_rpe", path=str(Path(sys.executable).parent)) or shutil.which("evo_rpe")
        if not binary:
            self.skipTest("Optional evo trajectory evaluator is unavailable")
        reference = np.repeat(np.eye(4)[None], 11, axis=0)
        reference[:, 0, 3] = np.arange(len(reference))
        before = reference.copy()
        before[:, 0, 3] *= 1.1
        run = [(i, 100_000_000 * i, pose) for i, pose in enumerate(reference)]
        with TemporaryDirectory() as directory:
            destination = Path(directory) / "segment"
            count, errors, distance = score_run(binary, destination, run, before, reference, 5.)
            self.assertEqual((count, distance), (6, 10.))
            self.assertAlmostEqual(np.sqrt(errors["initial_translation_m"] / count), .5)
            self.assertAlmostEqual(errors["optimized_translation_m"], 0.)
            self.assertAlmostEqual(errors["initial_rotation_deg"], 0.)
            self.assertIsNone(score_run(binary, Path(directory) / "short", run[:4], before, reference, 5.))

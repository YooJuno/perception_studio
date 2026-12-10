from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.mapping_evaluation import read_estimate, write_tum


class MappingEvaluationTests(unittest.TestCase):
    def test_estimates_preserve_exact_scan_timestamps_and_exclude_rejected_poses(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "trajectory.csv"
            first, second = 1317042272360000001, 1317042272460000003
            source.write_text(
                "frame,timestamp_ns,status,x_m,y_m,z_m,qx,qy,qz,qw\n"
                f"1,{first},Origin,0,0,0,0,0,0,1\n"
                f"2,{second},Low overlap,4,0,0,0,0,0,1\n"
            )
            estimates, statuses = read_estimate(source, [first, second], by_frame=False)
            self.assertEqual(list(estimates), [first])
            self.assertEqual(statuses, {"Origin": 1, "Low overlap": 1})
            with self.assertRaisesRegex(ValueError, "does not belong"):
                read_estimate(source, [first, second - 1], by_frame=False)

            output = Path(directory) / "sample.tum"
            write_tum(output, {first: [0, 0, 0, 0, 0, 0, 1], second: [1, 0, 0, 0, 0, 0, 1]}, [first, second])
            self.assertEqual(output.read_text().splitlines()[1].split()[0], "0.100000002")

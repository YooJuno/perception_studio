import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.mapping_evaluation import read_estimate, write_diagnostics, write_tum


class MappingEvaluationTests(unittest.TestCase):
    def test_estimates_preserve_exact_scan_timestamps_and_exclude_rejected_poses(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "trajectory.csv"
            first, second = 1317042272360000001, 1317042272460000003
            source.write_text(
                "frame,timestamp_ns,status,x_m,y_m,z_m,qx,qy,qz,qw,overlap\n"
                f"1,{first},Origin,0,0,0,0,0,0,1,\n"
                f"2,{second},Low overlap,4,0,0,0,0,0,1,0.14\n"
            )
            estimates, observations = read_estimate(source, [first, second], by_frame=False)
            self.assertEqual(list(estimates), [first])
            self.assertEqual(observations, {first: {"status": "Origin"}, second: {"status": "Low overlap", "overlap": .14}})
            with self.assertRaisesRegex(ValueError, "does not belong"):
                read_estimate(source, [first, second - 1], by_frame=False)

            output = Path(directory) / "sample.tum"
            write_tum(output, {first: [0, 0, 0, 0, 0, 0, 1], second: [1, 0, 0, 0, 0, 0, 1]}, [first, second])
            self.assertEqual(output.read_text().splitlines()[1].split()[0], "0.100000002")

            diagnostics = Path(directory) / "frames.csv"
            indexed_frames = [(3, {"frame": "one", "timestamp_ns": first}),
                              (7, {"frame": "two", "timestamp_ns": second}),
                              (8, {"frame": "three", "timestamp_ns": second + 1})]
            worst = write_diagnostics(diagnostics, indexed_frames, estimates, observations, {first: .25})
            self.assertEqual(worst[0]["session_frame"], 3)
            with diagnostics.open() as file:
                _, rejected, missing = list(csv.DictReader(file))
            self.assertEqual((rejected["status"], rejected["ape_se3_m"]), ("Low overlap", ""))
            self.assertEqual((missing["status"], missing["has_reference"]), ("Not exported", "0"))

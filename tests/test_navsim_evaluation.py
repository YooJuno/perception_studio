import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.navsim_evaluation import (
    OFFSETS_NS, SUMMARY, load_predictions, resample_trajectory, split_tokens, summarize_scores,
)


class NavsimEvaluationTests(unittest.TestCase):
    def test_warmup_uses_exact_tokens_from_both_stages(self):
        first, second = split_tokens("warmup_two_stage")
        self.assertEqual((len(first), len(second)), (16, 204))
        self.assertTrue(first.isdisjoint(second))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "second.jsonl"
            rows = [
                json.dumps({
                    "token": token, "frame_id": "navsim_rear_axle", "units": "meters_radians",
                    "future_offset_ns": OFFSETS_NS.tolist(), "predicted_xyh": [[1, 0, 0]] * len(OFFSETS_NS),
                })
                for token in sorted(second)
            ]
            path.write_text("\n".join(rows))
            predictions = load_predictions(path, second, "Stage two")
            self.assertEqual(set(predictions), second)
            path.write_text("\n".join(rows[1:]))
            with self.assertRaisesRegex(ValueError, "1 missing"):
                load_predictions(path, second, "Stage two")
            path.write_text("\n".join(rows + rows[:1]))
            with self.assertRaisesRegex(ValueError, "Repeated token"):
                load_predictions(path, second, "Stage two")

    def test_rear_axle_frame_resolution_and_heading_wrap(self):
        offsets = list(range(300_000_000, 4_300_000_000, 300_000_000))
        row = {
            "frame_id": "navsim_rear_axle", "units": "meters_radians", "future_offset_ns": offsets,
            "predicted_xyh": [[t / 1e9, 0, 3.1 if i % 2 == 0 else -3.1] for i, t in enumerate(offsets)],
        }
        result = resample_trajectory(row)
        np.testing.assert_allclose(result[:, 0], OFFSETS_NS / 1e9)
        self.assertGreater(abs(result[0, 2]), 3.1)
        with self.assertRaisesRegex(ValueError, "rear-axle"):
            resample_trajectory(dict(row, frame_id="ego_flu"))
        with self.assertRaisesRegex(ValueError, "ordered poses"):
            resample_trajectory(dict(row, future_offset_ns=offsets[1:]))
        with self.assertRaisesRegex(ValueError, "ordered poses"):
            resample_trajectory(dict(row, future_offset_ns=offsets[:-1]))

    def test_scores_require_valid_token_and_aggregate_rows(self):
        token = "ab12"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"

            def write_rows(combined):
                with path.open("w", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(("token", "valid", "score"))
                    writer.writerows([(token, "True", ".8"), (SUMMARY[0], "True", ".8"),
                                      (SUMMARY[1], "True", ".6"), combined])

            write_rows((SUMMARY[2], "True", ".48"))
            report = summarize_scores(path, {token})
            self.assertEqual(report["epdms"], .48)
            self.assertEqual(report["lowest_scores"], [{"token": token, "score": .8}])
            write_rows((SUMMARY[2], "False", ".48"))
            with self.assertRaisesRegex(ValueError, "invalid"):
                summarize_scores(path, {token})
            write_rows((SUMMARY[2], "True", "NaN"))
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                summarize_scores(path, {token})

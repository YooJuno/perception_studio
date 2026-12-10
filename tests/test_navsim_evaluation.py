import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.navsim_evaluation import (
    OFFSETS_NS, SUMMARY, compare_scores, constant_turn_rate_poses, load_predictions, resample_trajectory,
    split_tokens, summarize_scores,
)
from tools.navsim_review import choose_tokens


class NavsimEvaluationTests(unittest.TestCase):
    def test_review_selects_regressions_and_keeps_explicit_token_order(self):
        reference = {"a": {"score": .8}, "b": {"score": .6}, "c": {"score": .2}}
        candidate = {"a": {"score": .7}, "b": {"score": .1}, "c": {"score": .9}}
        options = SimpleNamespace(token=None, selection="regressions", count=2)
        self.assertEqual(choose_tokens(options, set(reference), reference, candidate), ["b", "a"])
        options.token = ["c", "a"]
        self.assertEqual(choose_tokens(options, set(reference), reference, candidate), ["c", "a"])

    def test_constant_turn_rate_matches_straight_and_curving_motion(self):
        def statuses(headings):
            return [SimpleNamespace(ego_pose=(0, 0, angle), ego_velocity=(5, 0)) for angle in headings]

        straight = constant_turn_rate_poses(statuses([0, 0, 0, 0]))
        np.testing.assert_allclose(straight[-1], [20, 0, 0])
        left = constant_turn_rate_poses(statuses([-.3, -.2, -.1, 0]))
        right = constant_turn_rate_poses(statuses([.3, .2, .1, 0]))
        expected = [25 * np.sin(.8), 25 * (1 - np.cos(.8)), .8]
        np.testing.assert_allclose(left[-1], expected)
        np.testing.assert_allclose(right[-1], np.array(expected) * [1, -1, -1])
        with self.assertRaisesRegex(ValueError, "at least two past poses"):
            constant_turn_rate_poses(statuses([0]))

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

    def test_comparison_pairs_same_tokens_by_stage(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.csv"
            candidate = Path(directory) / "candidate.csv"

            def write_scores(path, scores):
                with path.open("w", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(("token", "valid", "score"))
                    writer.writerows((token, "True", score) for token, score in scores.items())

            totals = dict(zip(SUMMARY, (.5, .25, .125)))
            write_scores(reference, {"a": .6, "b": .2, "c": 0., **totals})
            write_scores(candidate, {"c": .5, "b": .2, "a": .4, **totals, SUMMARY[2]: .2})
            result = compare_scores(reference, candidate, ({"a"}, {"b", "c"}))
            self.assertAlmostEqual(result["epdms"]["delta"], .075)
            self.assertEqual(result["stage_one"]["largest_regressions"][0]["token"], "a")
            self.assertEqual(result["stage_two"]["largest_improvements"][0]["token"], "c")
            self.assertEqual(result["stage_two"]["unchanged"], 1)
            with self.assertRaisesRegex(ValueError, "missing"):
                compare_scores(reference, candidate, ({"a"}, {"b", "d"}))

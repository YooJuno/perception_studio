import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from tools.navsim_branches import attribute, read_details, write_details
from tools.navsim_evaluation import (
    OFFSETS_NS, SUMMARY, compare_scores, constant_turn_rate_poses, load_predictions, resample_trajectory,
    split_groups, split_tokens, summarize_scores,
)
from tools.navsim_review import choose_tokens


class NavsimEvaluationTests(unittest.TestCase):
    def test_branch_details_reconcile_with_official_two_stage_totals(self):
        groups = [("a", "b", [("x", "u"), ("y", "v")])]
        scores = {"a": .8, "b": .4, "x": 0., "y": .8, "u": 1., "v": .2,
                  **dict(zip(SUMMARY, (.6, .4, .2)))}
        weights = {"a": 1., "b": 1., "x": .75, "y": .25, "u": .5, "v": .5}
        rows = [{"token": token, "weight": weight, "score": scores[token], "endpoint_x": 10., "endpoint_y": 20.,
                 "start_point_x": 13., "start_point_y": 24.} for token, weight in weights.items()]
        report = attribute(rows, groups, scores, SUMMARY)
        self.assertEqual(report["x"]["parent"], "a")
        self.assertEqual(report["x"]["distance_m"], 5.)
        self.assertEqual(report["x"]["epdms_contribution"], 0.)
        self.assertAlmostEqual(report["x"]["epdms_loss"], .3)
        self.assertAlmostEqual(sum(row["epdms_contribution"] for row in report.values()), .2)
        options = SimpleNamespace(token=None, selection="weighted-loss", count=1)
        self.assertEqual(choose_tokens(options, set(report), scores, scores, report), ["x"])
        with self.assertRaisesRegex(ValueError, "must cover each official token"):
            attribute(rows[:-1], groups, scores, SUMMARY)
        with self.assertRaisesRegex(ValueError, "weight sum"):
            attribute(rows[:-1] + [dict(rows[-1], weight=.2)], groups, scores, SUMMARY)
        with self.assertRaisesRegex(ValueError, "EPDMS"):
            attribute(rows, groups, {**scores, SUMMARY[2]: .4}, SUMMARY)

        with TemporaryDirectory() as directory:
            csv_file = Path(directory) / "official.csv"
            csv_file.write_text("official fixture contents")
            write_details(csv_file, report)
            stages = ({"a", "b"}, set(report))
            self.assertEqual(read_details(csv_file, stages), report)
            csv_file.write_text("different official csv")
            with self.assertRaisesRegex(ValueError, "does not match the supplied score CSV"):
                read_details(csv_file, stages)

    def test_navhard_requires_complete_official_groups(self):
        split = "navhard_two_stage"
        groups = split_groups(split)
        first, second = split_tokens(split)
        self.assertEqual((len(groups), len(first), len(second)), (225, 450, 5462))
        group = "557a287c11cc5960"
        original, synthetic = split_tokens(split, [group])
        self.assertEqual(original, {group, "48fecfd582935aac"})
        self.assertEqual(len(synthetic), 20)
        self.assertTrue(synthetic < second)
        with self.assertRaisesRegex(ValueError, "distinct group IDs"):
            split_tokens(split, [group, group])
        with self.assertRaisesRegex(ValueError, "distinct group IDs"):
            split_tokens(split, ["48fecfd582935aac"])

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
            self.assertAlmostEqual(result["stage_two"]["mean_token_score"]["delta"], .25)
            self.assertEqual(result["stage_two"]["delta"], 0.)
            with self.assertRaisesRegex(ValueError, "missing"):
                compare_scores(reference, candidate, ({"a"}, {"b", "d"}))

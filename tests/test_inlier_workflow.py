"""Single-session place recognition must distinguish stops, revisits and missing poses."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import json
import unittest

from tools.inlier_workflow import coverage, run, verification_pairs
from tools.inlier_submaps import windows, Clouds

SECOND = 1_000_000_000


def match(first, second, consistent=True):
    return {"anchor": {"timestamp_ns": first * SECOND}, "query": {"timestamp_ns": second * SECOND},
            "reference_check": {"status": "consistent" if consistent else "inconsistent"}}


class RevisitWorkflowTests(unittest.TestCase):
    def test_causal_windows_stop_at_gaps_and_never_consume_future_scans(self):
        stamps = [n * SECOND for n in (0, 1, 2, 3, 22, 23, 24, 25)]
        ranges = windows(stamps, 3, 30)
        self.assertEqual([list(r) for r in ranges],
                         [[0], [1, 0], [2, 1, 0], [3, 2, 1], [4], [5, 4], [6, 5, 4], [7, 6, 5]])
        self.assertEqual([list(r) for r in windows(stamps, 1, 30)], [[i] for i in range(8)])

    def test_short_exclusion_does_not_share_points_with_database(self):
        stamps = [i * SECOND for i in range(6)]
        self.assertEqual(list(windows(stamps, 5, 2)[5]), [5, 4])
        for count, times in ((0, stamps), (6, stamps), (3, [1, 1]), (3, [2, 1])):
            with self.assertRaises(ValueError):
                windows(times, count, 10)
        with self.assertRaisesRegex(ValueError, "GICP pose"):
            Clouds(None, [1, 2], [1], [range(1)])

    def test_missed_returns_count_each_query_only_at_furthest_stage(self):
        stamps = [i * SECOND for i in range(8)]
        positions = {t: [x, 0, 0] for t, x in zip(stamps, [0, 1, 40, 1, 1, 1, 1, 1])}
        attempted = {3 * SECOND: {2 * SECOND: True}, 4 * SECOND: {0: False},
                     5 * SECOND: {0: False, SECOND: True}, 6 * SECOND: {0: True}, 7 * SECOND: {0: True}}
        rows = [match(0, 6, False), match(0, 7)]
        result = coverage(stamps, positions, rows, .5, 12., attempted)
        self.assertEqual(result["revisit_queries"], 5)
        self.assertEqual(result["consistent_queries"], 1)
        self.assertEqual(result["misses"], dict(not_verified=1, failed_verification=1,
                                                below_threshold=1, pose_disagreement=1))
        with self.assertRaisesRegex(ValueError, "Accepted pair"):
            coverage(stamps, positions, rows, .5, 12., {})

    def test_verification_file_rejects_repeated_and_invalid_scan_indices(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "per_pair_verify_test.csv"
            header = "query_idx,db_idx,success\n"
            path.write_text(header + "2,0,1\n2,1,0\n")
            self.assertEqual(verification_pairs(root, [1, 2, 3]), {3: {1: True, 2: False}})
            for values in ("2,0,1\n2,0,0", "3,1,1", "2,-1,1", "0,2,1", "2,1,2"):
                path.write_text(header + values + "\n")
                with self.assertRaises(ValueError):
                    verification_pairs(root, [1, 2, 3])

    def test_scan_counts_deduplicate_pairs_and_require_departure_before_return(self):
        stamps = [i*SECOND for i in range(8)]
        positions = {t: [x, 0, 0] for t, x in zip(stamps, [0, 0, 1, 1, 50, 2, 60, 99])}
        rows = [match(0, 3), match(0, 5), match(1, 5), match(0, 7, False)]
        result = coverage(stamps, positions, rows, 2, 12.)
        self.assertEqual(result["outside_window"], 3)
        self.assertEqual(result["nearby_only"], 1)
        self.assertEqual(result["revisit_queries"], 1)
        self.assertEqual(result["consistent_queries"], 1)
        self.assertEqual(result["nonrevisit_queries"], 3)
        self.assertEqual(result["nonrevisit_with_candidate"], 1)
        self.assertEqual([r["reference_check"]["visit"] for r in rows],
                         ["nearby_only", "returned", "returned", "outside_radius"])

    def test_exact_time_boundary_and_missing_poses(self):
        stamps = [i*SECOND for i in range(5)]
        with self.assertRaisesRegex(ValueError, "excluded"):
            coverage(stamps, {}, [match(0, 2)], 2, 12.)
        with self.assertRaisesRegex(ValueError, "excluded"):
            coverage(stamps, {}, [match(0, 6)], 2, 12.)
        result = coverage(stamps, {0: (0,0,0)}, [], 2, 12.)
        self.assertEqual((result["reference_missing"], result["nonrevisit_queries"]), (2, 0))

    def test_static_pair_does_not_receive_credit_for_an_earlier_visit(self):
        stamps = [i*SECOND for i in range(140)]
        truth = {t: (0, 0, 0) for t in stamps}
        truth[65*SECOND] = (25, 0, 0)
        result = coverage(stamps, truth, [match(68, 139)], 30, 12.)
        self.assertGreater(result["revisit_queries"], 0)
        self.assertEqual(result["consistent_queries"], 0)

    def test_invalid_search_stops_before_mapping(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "frames.jsonl"
            rows = [{"scene": "one", "timestamp_domain": "clock", "timestamp_ns": i*SECOND} for i in range(4)]
            args = SimpleNamespace(recording=inputs, scene="one", threshold=.35, exclusion_seconds=3.)
            inputs.write_text("".join(json.dumps(row)+"\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "shorter"):
                run(args)
            rows[1]["timestamp_domain"] = "other"
            inputs.write_text("".join(json.dumps(row)+"\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "clock"):
                run(args)

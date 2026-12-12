"""Static map audit handles duplicate LiDAR returns and uncertain box membership."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.static_map_annotation_audit import (INSTANCE_FIELDS, add_rates, count_scan, instance_summary, reference_group,
                                               reference_version, removed_mask, update_instance)


def scan(rows):
    return np.asarray(rows, dtype="<f4").tobytes()


class StaticMapAnnotationAuditTests(unittest.TestCase):
    def test_byte_subset_preserves_duplicates_and_rejects_reordered_or_modified_scans(self):
        one, two, three = ([i, 0, 0, 1, 3] for i in (1, 2, 3))
        original = scan([one, one, two, three])
        np.testing.assert_array_equal(removed_mask(original, scan([one, two])), [False, True, False, True])
        for retained in ([two, one], [one, one, one], [two[:3] + [0, 3]]):
            with self.subTest(retained=retained), self.assertRaisesRegex(ValueError, "ordered subset"):
                removed_mask(original, scan(retained))

    def test_ambiguous_unknown_and_unlabelled_drops_do_not_enter_accuracy_denominators(self):
        def box(center):
            return {"center_m": [center, 0, 0], "size_m": [2, 2, 2], "orientation_xyzw": [0, 0, 0, 1]}

        xyz = np.array([[x, 0., 0.] for x in (.1, .7, 1.5, 7, 10)])
        boxes = [(box(0), reference_group(["vehicle.moving"])),
                 (box(1.5), reference_group(["vehicle.parked"])),
                 (box(7), reference_group(["cycle.with_rider"]))]
        counts, per_box = count_scan(xyz, np.array([True, True, False, True, True]), boxes)
        add_rates(counts)
        self.assertEqual(counts["moving_box_removal_rate"], 1.)
        self.assertEqual(counts["stationary_box_retention_rate"], 1.)
        self.assertEqual(counts["reference_coverage"], .4)
        for group in ("overlapping_boxes", "unknown_box", "outside_boxes"):
            self.assertEqual(counts[f"removed_{group}_points"], 1)
        self.assertEqual(per_box, [(1, 1), (1, 0), (1, 1)])
        self.assertEqual(reference_group(["vehicle.moving", "vehicle.stopped"]), "unknown_box")

    def test_instance_average_keeps_motion_states_separate_and_unmeasured_rows_unscored(self):
        instances = {}
        observations = [
            ("dense", "moving_box", 100, 0),
            ("sparse", "moving_box", 2, 2),
            ("sparse", "moving_box", 0, 0),
            ("occluded", "moving_box", 0, 0),
            ("dense", "stationary_box", 3, 1),
            ("unknown", "unknown_box", 50, 47),
        ]
        for token, group, points, removed in observations:
            update_instance(instances, "scene", token, "vehicle.car", group, points, removed)
        summary, rows = instance_summary(instances)
        self.assertEqual(summary["moving"]["reference_instances"], 3)
        self.assertEqual(summary["moving"]["measured_instances"], 2)
        self.assertEqual(summary["moving"]["mean_instance_removal_rate"], .5)
        self.assertEqual(summary["moving"]["zero_removal_instances"], 1)
        self.assertEqual(summary["moving"]["full_removal_instances"], 1)
        self.assertAlmostEqual(summary["stationary"]["mean_instance_retention_rate"], 2 / 3)
        self.assertEqual(len(rows), 4)
        by_state = {(row["instance_token"], row["motion_state"]): row for row in rows}
        self.assertIsNone(by_state["occluded", "moving"]["point_policy_rate"])
        self.assertEqual(by_state["sparse", "moving"]["box_observations"], 2)
        self.assertEqual(by_state["sparse", "moving"]["scored_box_observations"], 1)

    def test_missed_moving_instance_links_the_scan_with_most_retained_points(self):
        instances = {}
        observations = [
            ("partial", "moving_box", 21, 1, 30),
            ("partial", "moving_box", 30, 10, 20),
            ("partial", "moving_box", 12, 0, 10),
            ("untouched", "moving_box", 8, 0, 40),
            ("full", "moving_box", 16, 16, 50),
            ("occluded", "moving_box", 0, 0, 60),
            ("parked", "stationary_box", 10, 0, 70),
            ("ambiguous", "unknown_box", 20, 0, 80),
        ]
        for token, group, points, removed, stamp in observations:
            scan_row = {"frame": f"frame-{stamp}", "sample_token": f"sample-{stamp}",
                        "timestamp_ns": stamp, "timestamp_domain": "nuscenes_unix"}
            update_instance(instances, "scene", token, "vehicle.car", group, points, removed, scan=scan_row)
        summary, rows = instance_summary(instances)
        missed = summary["missed_moving"]
        self.assertEqual((missed["untouched_instances"], missed["partial_instances"]), (1, 1))
        untouched, partial = missed["cases"]
        self.assertEqual((untouched["instance_token"], untouched["status"]), ("untouched", "untouched"))
        self.assertEqual((partial["instance_token"], partial["status"]), ("partial", "partial"))
        self.assertEqual((partial["reference_points"], partial["removed_points"], partial["retained_points"]), (63, 11, 52))
        self.assertEqual(partial["scan"], {"frame": "frame-20", "sample_token": "sample-20", "timestamp_ns": 20,
                                           "timestamp_domain": "nuscenes_unix", "reference_points": 30,
                                           "removed_points": 10, "retained_points": 20})
        self.assertTrue(all(set(row) == set(INSTANCE_FIELDS) for row in rows))

    def test_missed_moving_reports_counts_and_limits_cases_per_status(self):
        instances = {}
        scan_row = {"frame": "frame", "sample_token": "sample", "timestamp_ns": 100, "timestamp_domain": "nuscenes_unix"}
        for removed in (1, 0):
            for index in reversed(range(12)):
                update_instance(instances, "scene", f"instance-{removed}-{index:02}", "vehicle.car", "moving_box",
                                15 if index == 11 else 10, removed, scan=scan_row)
        summary, _ = instance_summary(instances)
        missed = summary["missed_moving"]
        self.assertEqual((missed["untouched_instances"], missed["partial_instances"]), (12, 12))
        limit = missed["limit_per_status"]
        self.assertEqual(len(missed["cases"]), 2 * limit)
        self.assertEqual([case["instance_token"] for case in missed["cases"]],
                         [f"instance-{removed}-{index:02}" for removed in (0, 1) for index in (11, *range(limit - 1))])

    def test_import_release_prevents_accidentally_scoring_against_another_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "recording" / "frames.jsonl"
            source.parent.mkdir()
            (source.parent / "import.json").write_text(json.dumps({"type": "NuScenesImport", "source": {"release": "v1.0-mini"}}))
            self.assertEqual(reference_version(root, source, None), "v1.0-mini")
            with self.assertRaisesRegex(ValueError, "differs from the source import"):
                reference_version(root, source, "v1.0-trainval")


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.surround_axes import axis_error, match, summarize, upstream
from tools.surround_heading import heading_error, heading_step, longitudinal_motion


class AxisTests(unittest.TestCase):
    def test_no_heading_sign_assumption(self):
        self.assertEqual(axis_error(2.0, 179.0), 3.0)
        self.assertEqual(axis_error(-1.0, 179.0), 0.0)
        self.assertEqual(axis_error(90.0, 0.0), 90.0)
        self.assertEqual(axis_error(-190.0, 10.0), 20.0)

    def test_heading_holds_while_stopped_and_backing_then_resets_on_gap(self):
        _, first, state = heading_step(1, (3, 0), 0, None)
        self.assertIsNone(first)
        _, confirmed, state = heading_step(179, (3, 0), 500_000_000, state)
        self.assertEqual(confirmed, 359)
        _, stopped, state = heading_step(1, (0, 0), 1_000_000_000, state)
        self.assertEqual(stopped, 1)
        motion, backing, state = heading_step(2, (-2, 0), 1_500_000_000, state)
        self.assertEqual(motion, 182)
        self.assertEqual(heading_error(backing, motion), 180)
        self.assertLess(longitudinal_motion(backing, (-2, 0))[0], 0)
        _, reset, _ = heading_step(3, (-2, 0), 2_500_000_000, state)
        self.assertIsNone(reset)

    def test_sign_not_seeded_from_lateral_motion_or_one_frame_flip(self):
        motion, _, state = heading_step(0, (0, 3), 0, None)
        self.assertIsNone(motion)
        self.assertIsNone(state)
        _, _, state = heading_step(0, (2, 0), 0, None)
        _, heading, _ = heading_step(0, (-2, 0), 500_000_000, state)
        self.assertIsNone(heading)

    def test_match_once_ignore_outside_two_meters(self):
        rows = [dict(xy=[x, 0]) for x in [0, 0.2, 7, 14]]
        gt = [dict(xy=[x, 0]) for x in [0, 5, 16.01]]
        self.assertEqual(match(rows, gt), [(0, 0), (2, 1)])
        self.assertEqual(match(rows, []), [])

    def test_only_matched_axis_errors_contribute(self):
        stats = summarize([dict(area_error=10, lshape_error=85), dict(area_error=11, lshape_error=0)])
        self.assertEqual(stats["area"]["within10"], 1)
        self.assertEqual(stats["area"]["median"], 10.5)
        self.assertGreater(stats["lshape"]["p90"], 70)

    def test_reject_replaced_upstream_module(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("tools.surround_axes.urlopen") as get:
                get.return_value.__enter__.return_value.read.return_value = b"modified"
                with self.assertRaisesRegex(ValueError, "checksum"):
                    upstream(root / "execution", root / "cache")
            self.assertFalse((root / "execution").exists())

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.surround_axes import axis_error, match, summarize, upstream


class AxisTests(unittest.TestCase):
    def test_no_heading_sign_assumption(self):
        self.assertEqual(axis_error(2.0, 179.0), 3.0)
        self.assertEqual(axis_error(-1.0, 179.0), 0.0)
        self.assertEqual(axis_error(90.0, 0.0), 90.0)
        self.assertEqual(axis_error(-190.0, 10.0), 20.0)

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

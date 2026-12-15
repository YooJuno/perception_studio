import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.parking_recording import evaluate, read_clip, slot_polygon


class RecordingTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        for name in ("02.png", "01.jpg"):
            (self.folder / name).touch()

    def manifest(self, **updates):
        first = dict(image="01.jpg", timestamp_ns=0)
        second = dict(image="02.png", timestamp_ns=100_000_000)
        second.update(updates)
        (self.folder / "frames.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(second))

    def test_without_manifest_preserves_order_and_marks_clock_assumption(self):
        entries, assumed = read_clip(self.folder)
        self.assertTrue(assumed)
        self.assertEqual([e["image"] for e in entries], ["01.jpg", "02.png"])
        self.assertEqual(entries[1]["timestamp_ns"], 100_000_000)

    def test_read_recorded_measurements(self):
        self.manifest(wheel_kmh=[-3] * 4, gyro_z=0.2, gear="R", slots=[[59, 20, 159, 20, 0]])
        entries, assumed = read_clip(self.folder)
        self.assertFalse(assumed)
        self.assertNotIn("slots", entries[0])
        self.assertEqual(entries[1]["slots"][0][-1], 0)

    def test_optional_back_corners_and_reversed_order(self):
        shape = [10, 100, 90, 100, 1, 90, 0, 10, 0]
        plain = [150, 100, 220, 100, None]
        self.manifest(slots=[shape, plain])
        entries, _ = read_clip(self.folder)
        self.assertEqual(slot_polygon(entries[1]["slots"][0]), [[10, 100], [90, 100], [90, 0], [10, 0]])
        self.assertIsNone(slot_polygon(entries[1]["slots"][1]))
        self.manifest(slots=[[10, 100, 90, 100, 1, 10, 0, 90, 0]])
        with self.assertRaisesRegex(ValueError, "convex slot"):
            read_clip(self.folder)

    def test_reject_bad_rows(self):
        for bad in [
            dict(timestamp_ns=0), dict(image="../01.jpg"), dict(gear="Reverse"),
            dict(wheel_kmh=[1, 2, 3]), dict(gyro_z=float("nan")),
            dict(slots=[[0, 1, 0, 1, 1]]), dict(slots=[[0, 0, 600, 2, None]]),
            dict(slots=[[1, 2, 3, 4, "full"]]),
        ]:
            self.manifest(**bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_clip(self.folder)

    def test_reverse_requires_gear_and_four_wheels(self):
        def frame(gear, speeds, state, labeled=True):
            pairs = [(0, 0)] if labeled else None
            return dict(
                gear=gear, wheel=speeds, detected=[dict(state=state)], pairs=pairs,
                occupied=[1] if labeled else [], truth=[[]] if labeled else None,
                causal=[], temporal=[], markings=[], causal_pairs=[] if labeled else None,
                temporal_pairs=[] if labeled else None, marking_pairs=[] if labeled else None,
            )
        rows = [
            frame("R", [-2] * 4, 0),
            frame("D", [-2] * 4, 1),
            frame("R", [-2, -2, -2, 0], 1),
            frame("R", None, 0),
            frame("R", [-2] * 4, 0, False),
            frame("R", [-2] * 4, None),
        ]
        metrics = {k: {} for k in ("causal", "temporal", "markings", "vps")}
        evaluate(rows, metrics)
        self.assertEqual(metrics["reverse_frames"], 3)
        self.assertEqual(metrics["vps"]["reverse"], dict(scored=2, labels=2, predictions=2, matched=2))
        self.assertEqual(metrics["causal"]["reverse"]["matched"], 0)
        self.assertEqual(metrics["vps"]["reverse_occupancy"],
                         dict(labeled=2, classified=1, correct=0, false_vacant=1))
        self.assertEqual(rows[0]["occupancy_errors"], [0])
        self.assertFalse(rows[-1]["occupancy_errors"])

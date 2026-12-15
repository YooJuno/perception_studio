import unittest
import numpy as np

from tools.parking_gaps import windows, summarize, trails


def track(speed):
    t = np.arange(101) / 25
    return np.column_stack([t, 10 + speed * t, t * 0, t * 0])


def sample(path, kind="car"):
    return next(windows([("vehicle", kind, path)]))


class ParkingForecastTests(unittest.TestCase):
    def test_reverse_heading_and_hold_baseline(self):
        result = sample(track(-1))
        self.assertEqual(result["group"], "Reverse estimate")
        self.assertEqual(result["reference"][-1], [0.0, -2.0])
        self.assertEqual(result["timestamp"], 2)
        scores = summarize([result])["Reverse estimate"]
        self.assertEqual(scores["hold"][0]["fde"], 1.0)
        self.assertEqual(scores["hold"][1]["fde"], 2.0)
        self.assertLess(scores["kf"][1]["fde"], 0.05)
        self.assertLess(scores["ekf"][1]["fde"], 0.05)

    def test_held_out_positions_cannot_change_filter_path(self):
        past = track(1)
        later = past.copy()
        later[51:, 1:3] += 100
        a, b = sample(past), sample(later)
        self.assertEqual(a["group"], "Forward estimate")
        self.assertNotEqual(a["reference"], b["reference"])
        for key in ["kf", "ekf", "past"]:
            self.assertEqual(a[key], b[key])

    def test_flipped_heading_stationary_and_pedestrian(self):
        values = track(1)
        values[:, 3] = np.pi
        self.assertEqual(sample(values)["group"], "Reverse estimate")
        self.assertEqual(sample(values, "person")["group"], "Pedestrian")
        self.assertEqual(sample(track(0))["group"], "Slow or turning")
        values[74:, 0] += 0.04
        self.assertEqual(list(windows([("a", "car", values)])), [])

    def test_disallow_record_cycles(self):
        agents = {"a": dict(type="Car", first_instance="1")}
        rows = {"1": dict(agent_token="a", frame_token="t", coords=[0, 0], heading=0, next="1")}
        with self.assertRaises(ValueError):
            list(trails({"t": dict(timestamp=0)}, agents, rows))

"""Causal reverse forecasts and logged-input replay for the nuScenes maneuver clips."""

from bisect import bisect_right
import math

import numpy as np

if __package__:
    from .surround_motion import integrate
else:
    from surround_motion import integrate

HORIZON_US = 1_000_000
STEP_US = 50_000


class Stream:
    def __init__(self, rows):
        self.rows = rows
        self.times = [row["utime"] for row in rows]
        if not self.times or any(a >= b for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Invalid CAN stream ordering")

    def previous(self, time, limit):
        i = bisect_right(self.times, time) - 1
        if i < 0 or time - self.times[i] > limit:
            return None
        return self.rows[i]

    def interpolate(self, at, values, maximum_gap=60_000):
        t = np.asarray(self.times)
        at = np.asarray(at)
        j = np.searchsorted(t, at)
        if np.any(j == len(t)):
            return None
        left = np.where(t[j] == at, j, j-1)
        if np.any(left < 0) or np.any(t[j] - t[left] > maximum_gap):
            return None
        return np.column_stack([np.interp(at, t, a) for a in np.asarray(values).T])


def yaw(quaternion):
    w, x, y, z = quaternion
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap_degrees(angle):
    return abs(math.degrees(math.remainder(angle, 2*math.pi)))


def path(velocity, angle, wheelbase):
    turns = velocity * np.tan(angle) / wheelbase
    return integrate(STEP_US * 1e-6, np.column_stack((velocity, turns)))


class Maneuvers:
    def __init__(self, pose, steering, monitor, wheelbase, ratio):
        self.pose = Stream(pose)
        self.steering = Stream(steering)
        self.monitor = Stream(monitor)
        self.pose_values = np.column_stack(
            ([p["pos"][0] for p in pose], [p["pos"][1] for p in pose],
             np.unwrap([yaw(p["orientation"]) for p in pose]), [p["vel"][0] for p in pose])
        )
        self.steering_values = np.asarray([[p["value"]] for p in steering])
        self.wheelbase = wheelbase
        self.ratio = ratio
        if not np.isfinite(self.pose_values).all() or not np.isfinite(self.steering_values).all():
            raise ValueError("Nonfinite CAN maneuver measurements")

    def sample(self, stamp):
        pose = self.pose.previous(stamp, 30_000)
        steering = self.steering.previous(stamp, 30_000)
        gear = self.monitor.previous(stamp, 550_000)
        if pose is None or steering is None or gear is None:
            return dict(status="missing_input")
        speed = pose["vel"][0]
        if gear["gear_position"] != 1 or speed > -.15 or speed < -4.0:
            return dict(status="unconfirmed_reverse")
        angle = steering["value"] / self.ratio
        if abs(angle) > math.radians(40):
            return dict(status="steering_out_of_range")
        times = stamp + np.arange(0, HORIZON_US + STEP_US, STEP_US)
        actual = self.pose.interpolate(times, self.pose_values)
        midpoints = times[:-1] + STEP_US//2
        signals = self.pose.interpolate(midpoints, self.pose_values[:, 3:])
        steer_replay = self.steering.interpolate(midpoints, self.steering_values)
        if actual is None or signals is None or steer_replay is None:
            return dict(status="reference_gap")
        body_yaw = actual[0, 2]
        dx, dy = (actual[:, :2] - actual[0, :2]).T
        reference = np.column_stack((dx*math.cos(body_yaw)+dy*math.sin(body_yaw),
                                      -dx*math.sin(body_yaw)+dy*math.cos(body_yaw),
                                      actual[:, 2]-body_yaw))
        speed_samples = np.full(len(midpoints), speed)
        replay_angles = steer_replay.ravel() / self.ratio
        if np.any(abs(replay_angles) > math.radians(40)):
            return dict(status="steering_out_of_range")
        modes = {
            "straight": path(speed_samples, np.zeros(len(midpoints)), self.wheelbase),
            "bicycle": path(speed_samples, np.full(len(midpoints), angle), self.wheelbase),
            "replay": path(signals.ravel(), replay_angles, self.wheelbase),
        }
        result = dict(
            status="scored",
            speed_mps=speed,
            steering_wheel_deg=math.degrees(steering["value"]),
            wheel_deg=math.degrees(angle),
            input_age_ms={
                name: (stamp-sample["utime"]) * .001
                for name, sample in zip(("pose","steering","gear"), (pose, steering, gear))
            },
            continuous_reverse=bool(np.all(actual[:, 3] <= -.15)),
            reference=reference.tolist(),
        )
        for key, estimate in modes.items():
            delta = estimate[:, :2]-reference[:, :2]
            result[key] = dict(
                path=estimate.tolist(),
                end_m=float(np.linalg.norm(delta[-1])),
                yaw_deg=wrap_degrees(estimate[-1, 2]-reference[-1, 2]),
            )
        return result


def attach(report, source, *, wheelbase=2.59, ratio=15.0):
    if not (1 <= wheelbase <= 5 and 8 <= ratio <= 32):
        raise ValueError("Invalid wheelbase or steering ratio")
    if report.get("type") != "ReverseTracking" or report.get("schema_version") != 1 or len(report["frames"]) != 122:
        raise ValueError("Expected a saved three-drive reverse tracking report")
    for scene, count in (("0778",40), ("0731",41), ("0945",41)):
        rows = [row for row in report["frames"] if row["scene"] == scene]
        if len(rows) != count or any(a["timestamp"] >= b["timestamp"] for a, b in zip(rows,rows[1:])):
            raise ValueError("Missing maneuver timestamps")
        messages = [source(f"can_bus/scene-{scene}_{key}.json")
                    for key in ("pose", "steeranglefeedback", "vehicle_monitor")]
        runner = Maneuvers(*messages, wheelbase, ratio)
        # CAN streams bracket the same 20 s recording. Reject mismatched saved frames.
        if abs(rows[0]["timestamp"] - runner.pose.times[0]) > 600_000 or abs(rows[-1]["timestamp"] - runner.pose.times[-1]) > 600_000:
            raise ValueError(f"Saved camera times do not match CAN scene {scene}")
        for row in rows:
            row["maneuver"] = runner.sample(row["timestamp"]) if row["direction"] == "reverse" else None
    report["maneuvers"] = dict(wheelbase=wheelbase, ratio=ratio, step_us=STEP_US, horizon_us=HORIZON_US)
    return report

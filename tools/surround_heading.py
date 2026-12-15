"""Resolve the sign of a LiDAR vehicle axis with causal track motion."""

import math

import numpy as np

MAX_GAP_NS = 800_000_000
MAX_TURN_DEG = 40.0
MIN_SPEED = 1.0
MIN_ALIGNMENT = math.cos(math.radians(25.0))


def heading_error(a, b):
    return abs(math.remainder(a - b, 360.0))


def longitudinal_motion(heading, velocity):
    vx, vy = velocity
    angle = math.radians(heading)
    speed = math.hypot(vx, vy)
    longitudinal = vx * math.cos(angle) + vy * math.sin(angle)
    aligned = speed >= MIN_SPEED and abs(longitudinal) >= MIN_ALIGNMENT * speed
    return float(longitudinal), aligned


def heading_step(axis, velocity, stamp, previous):
    """Return motion sign, continuous heading, and the state for the next fit.

    Two aligned observations initialize the sign. A consistent axis can carry
    it through stops and direction changes. Long gaps and abrupt turns reset it.
    """
    speed, aligned = longitudinal_motion(axis, velocity)
    motion = (axis + (180.0 if speed < 0.0 else 0.0)) % 360.0 if aligned else None
    if previous is not None:
        last_stamp, last_heading, confirmed = previous
        near = (axis + (180.0 if heading_error(axis, last_heading) > 90.0 else 0.0)) % 360.0
        if 0 < stamp - last_stamp <= MAX_GAP_NS and heading_error(near, last_heading) <= MAX_TURN_DEG:
            if confirmed or (motion is not None and heading_error(motion, last_heading) <= MAX_TURN_DEG):
                return motion, near, (stamp, near, True)
    return motion, None, (stamp, motion, False) if motion is not None else None


def compare_headings(samples):
    comparable = [sample for sample in samples if sample["motion"] is not None and sample["heading"] is not None]
    result = {}
    for name in ("motion", "heading"):
        errors = np.array([sample[name + "_error"] for sample in samples if sample[name] is not None])
        result[name] = dict(
            count=len(errors),
            median=float(np.median(errors)) if len(errors) else None,
            p90=float(np.percentile(errors, 90)) if len(errors) else None,
            reversed=int((errors >= 150).sum()),
            common_reversed=sum(sample[name + "_error"] >= 150 for sample in comparable),
        )
    result["common"] = len(comparable)
    result["retained"] = sum(sample["heading"] is not None and sample["motion"] is None for sample in samples)
    result["opposing_motion"] = sum(
        sample["heading"] is not None and sample["motion"] is not None and
        heading_error(sample["heading"], sample["motion"]) >= 150 for sample in samples
    )
    return result

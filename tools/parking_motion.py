"""Audit signed BEV motion without feeding wheel or inertial data to the image fit."""

import math

import numpy as np


def estimate(matrix, dt, ppm):
    """Project static ground displacement onto the vehicle's mid-interval forward axis."""
    if matrix is None or not 0 < dt <= 0.2:
        return None
    center = np.array([299.5, 299.5])
    shift = matrix[:, :2] @ center + matrix[:, 2] - center
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    forward = np.array([-math.sin(yaw / 2), math.cos(yaw / 2)])
    return float(shift @ forward / (ppm * dt)), yaw / dt


def direction(speed):
    if abs(speed) < 0.25:
        return "slow"
    return "reverse" if speed < 0 else "forward"


def compare(previous, current, matrix, ppm):
    dt = (current["timestamp_ns"] - previous["timestamp_ns"]) * 1e-9
    visual = estimate(matrix, dt, ppm)
    result = {"visual": visual, "wheel_mps": None, "gyro_rad_s": None, "conflict": False}
    if not 0 < dt <= 0.2:
        return result
    pair = (previous, current)
    if all(row["gyro_z"] is not None for row in pair):
        result["gyro_rad_s"] = sum(row["gyro_z"] for row in pair) / 2
    if any(row["wheel"] is None for row in pair):
        return result
    wheels = np.asarray([row["wheel"] for row in pair])
    if wheels.min() < -0.1 and wheels.max() > 0.1:
        return result
    speed = result["wheel_mps"] = float(wheels.mean() / 3.6)
    if visual:
        result["conflict"] = (
            direction(speed) != direction(visual[0]) and min(abs(speed), abs(visual[0])) >= 0.25
        )
    return result


def summarize(rows):
    intervals = [row["motion_check"] for row in rows[1:]]
    usable = [r for r in intervals if r["visual"] is not None]
    result = dict(intervals=len(intervals), aligned=len(usable), conflicts=sum(r["conflict"] for r in usable))
    for index, key in enumerate(("wheel_mps", "gyro_rad_s")):
        errors = [abs(r["visual"][index] - r[key]) for r in usable if r[key] is not None]
        result[key] = dict(
            count=len(errors),
            median=float(np.median(errors)) if errors else None,
            p95=float(np.percentile(errors, 95)) if errors else None,
        )
    matched = [r for r in usable if r["wheel_mps"] is not None]
    result["moving"] = sum(min(abs(r["visual"][0]), abs(r["wheel_mps"])) >= 0.25 for r in matched)
    result["reverse"] = sum(
        direction(r["visual"][0]) == "reverse" and direction(r["wheel_mps"]) == "reverse" for r in matched
    )
    return result

"""Trace measured ParkOcc returns through the published voxel grid."""

import numpy as np


def trace_voxels(points, lower, dimensions, cell, sensor_origin=None):
    """Return voxel masks for ray crossings before a return and exact endpoint hits."""
    endpoints = np.asarray(points, dtype=np.float64)
    sensor = np.zeros(3) if sensor_origin is None else np.asarray(sensor_origin, dtype=np.float64)
    shape = np.asarray(dimensions, dtype=np.int32)
    upper = lower + shape * cell
    if not ((sensor >= lower) & (sensor < upper)).all():
        raise ValueError("LiDAR origin outside the reference volume")
    directions = endpoints - sensor
    hits = np.zeros(dimensions, dtype=bool)
    crossed = np.zeros_like(hits)
    valid = np.isfinite(directions).all(axis=1) & np.any(directions != 0, axis=1)
    directions = directions[valid]
    if not len(directions):
        return crossed, hits

    endpoints = endpoints[valid]
    enclosed = ((endpoints >= lower) & (endpoints < upper)).all(axis=1)
    end_cells = np.floor((endpoints[enclosed]-lower)/cell).astype(np.int32)
    hits[tuple(np.minimum(end_cells, shape-1).T)] = True

    step = np.sign(directions).astype(np.int32)
    origin = (sensor-lower) / cell
    # The LiDAR origin lies on grid faces. Enter the voxel in each beam's travel direction.
    indices = np.floor(np.nextafter(origin, origin+step)).astype(np.int32)
    boundary = lower + (indices + (step > 0))*cell
    next_face = np.divide(boundary-sensor, directions, out=np.full_like(directions, np.inf), where=step != 0)
    stride = np.divide(cell, abs(directions), out=np.full_like(directions, np.inf), where=step != 0)
    live = ((indices >= 0) & (indices < shape)).all(axis=1)
    for _ in range(int(shape.sum())):
        if not live.any():
            break
        crossed[tuple(indices[live].T)] = True
        first_face = next_face.min(axis=1)
        # Simultaneous crossings of a grid edge enter only the voxel with nonzero ray length.
        live &= first_face < 1.-1e-12
        move = (next_face <= first_face[:, None]+1e-12) & live[:, None]
        indices += step * move
        np.add(next_face, stride, out=next_face, where=move)
        live &= ((indices >= 0) & (indices < shape)).all(axis=1)
    return crossed & ~hits, hits

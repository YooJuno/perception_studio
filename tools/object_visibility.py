"""Measure which return rays reach a box at an unobserved track pose."""

import numpy as np

if __package__:
    from .perception_data import rotation_xyzw
else:
    from perception_data import rotation_xyzw

MIN_RETURNS = 5
MAJORITY = .8
DEPTH_MARGIN_M = .10
MAX_EXAMPLES = 64

POLICY = {
    "method": "measured_return_ray_box_intersection",
    "depth_margin_m": DEPTH_MARGIN_M,
    "minimum_resolved_returns": MIN_RETURNS,
    "dominance": MAJORITY,
    "examples_per_group": MAX_EXAMPLES,
}


class ScanRays:
    def __init__(self, xyz):
        self.xyz = xyz
        ranges = np.linalg.norm(xyz.astype(np.float64), axis=1)
        self.indices = np.flatnonzero(ranges >= .25)
        self.ranges = ranges[self.indices]
        self.directions = xyz[self.indices] / self.ranges[:, None]

    def inspect(self, box):
        center = np.asarray(box["center_m"], dtype=float)
        half_size = .5 * np.asarray(box["size_m"], dtype=float)
        rotation = rotation_xyzw(box["orientation_xyzw"])
        origin = -center @ rotation
        empty = {"foreground": 0, "inside": 0, "through": 0, "boundary": 0, "examples": {}}
        if np.all(np.abs(origin) <= half_size + DEPTH_MARGIN_M):
            return {"status": "sensor_near_box", **empty}

        # The box's circumsphere bounds the eligible return directions. This
        # avoids transforming an entire scan for each gap in a crowded frame.
        distance = np.linalg.norm(center)
        radius = np.linalg.norm(half_size)
        if distance > radius:
            cutoff = np.sqrt(1 - (radius / distance)**2)
            dot = np.einsum("ij,j->i", self.directions, center / distance)
            candidates = np.flatnonzero(dot >= cutoff - 1e-12)
        else:
            candidates = np.arange(len(self.ranges))
        directions = self.directions[candidates] @ rotation
        parallel = np.abs(directions) <= 1e-12
        lower = np.divide(-half_size - origin, directions, out=np.zeros_like(directions), where=~parallel)
        upper = np.divide(half_size - origin, directions, out=np.zeros_like(directions), where=~parallel)
        enters = np.maximum(np.where(parallel, -np.inf, np.minimum(lower, upper)).max(axis=1), 0.)
        exits = np.where(parallel, np.inf, np.maximum(lower, upper)).min(axis=1)
        eligible = (exits >= enters) & ~np.any(parallel & (np.abs(origin) > half_size), axis=1)
        enters, exits = enters[eligible], exits[eligible]
        candidates = candidates[eligible]
        distances = self.ranges[candidates]
        counts = {}
        examples = {}
        for kind, mask, depths in (
            ("foreground", distances < enters - DEPTH_MARGIN_M, enters - distances),
            ("inside", (distances >= enters) & (distances <= exits), np.abs(distances - enters)),
            ("through", distances > exits + DEPTH_MARGIN_M, distances - exits),
        ):
            selected = np.flatnonzero(mask)
            counts[kind] = len(selected)
            if len(selected):
                nearest = selected[np.argsort(depths[selected], kind="stable")[:MAX_EXAMPLES]]
                indices = self.indices[candidates[nearest]]
                local = (self.xyz[indices] - center) @ rotation
                examples[kind] = [[*point, int(index)] for point, index in zip(local.round(4).tolist(), indices)]
        resolved = sum(counts.values())
        strongest = max(counts, key=counts.get)
        if not resolved:
            status = "no_resolved_rays"
        elif resolved < MIN_RETURNS:
            status = "limited"
        elif counts[strongest] >= MAJORITY * resolved:
            status = strongest
        else:
            status = "mixed"
        return {"status": status, **counts, "boundary": int(len(distances) - resolved), "examples": examples}

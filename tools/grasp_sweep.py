"""Bound motion between saved joint poses against static workcell boxes."""
from collections import deque
import math

import numpy as np

if __package__:
    from .grasp_workcell import equipment_contact
else:
    from grasp_workcell import equipment_contact

PROTOCOL = dict(method="joint_linear_projection_v1", max_depth=12, max_nodes=1023, tolerance_m=1e-7)


def separated(gap, motion):
    return gap > motion + PROTOCOL["tolerance_m"]


class EquipmentSweep:
    def __init__(self, model, cell):
        import mujoco as mj
        self.mj, self.model = mj, model
        self.state = mj.MjData(model)
        self.moving = np.r_[np.flatnonzero(model.geom_group == 3), model.geom("tool_envelope").id]
        self.fixed = [model.geom(f"equipment_{i}").id for i in range(len(cell["boxes_m"]))]
        allowed = {mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_CYLINDER}
        if (model.nq != 6 or not np.all(model.jnt_type == mj.mjtJoint.mjJNT_HINGE)
                or any(model.geom_type[i] not in allowed for i in self.moving)):
            raise ValueError("Expected the original UR5e collision shapes and six hinge joints")
        self.ancestors = np.zeros((len(self.moving), 6))
        for i, geom in enumerate(self.moving):
            body = model.geom_bodyid[geom]
            while body:
                self.ancestors[i, model.jnt_bodyid == body] = 1.
                body = model.body_parentid[body]
        self.radius = model.geom_rbound[self.moving, None]
        self.segment = np.zeros(6)
        self.nodes = 0

    def _gap(self, moving, fixed):
        # Use MuJoCo's nearest points only to propose a separating axis. Recompute
        # the actual projection gap so even an approximate direction is conservative.
        m, d = self.model, self.state
        self.segment.fill(0.)
        self.mj.mj_geomDistance(m, d, moving, fixed, 10., self.segment)
        axis = self.segment[3:] - self.segment[:3]
        length = np.linalg.norm(axis)
        if not length > 1e-12:
            return 0.
        axis /= length
        offset = abs((d.geom_xpos[moving] - d.geom_xpos[fixed]) @ axis)
        extent = m.geom_size[fixed] @ np.abs(axis)  # base-aligned box
        local = np.abs(axis @ d.geom_xmat[moving].reshape(3, 3))
        size = m.geom_size[moving]
        kind = m.geom_type[moving]
        if kind == self.mj.mjtGeom.mjGEOM_BOX:
            extent += size @ local
        elif kind == self.mj.mjtGeom.mjGEOM_CAPSULE:
            extent += size[0] + size[1] * local[2]
        else:
            extent += size[0] * math.hypot(*local[:2]) + size[1] * local[2]
        return offset - extent

    def _clear(self, half_delta):
        m, d = self.model, self.state
        centers = d.geom_xpos[self.moving]
        # From the midpoint, change joints base-to-tip. Each previous rotation
        # transports the next anchor and the shape together, preserving distance.
        # The sum of per-joint arc lengths bounds every point on the moving shape.
        radii = np.linalg.norm(centers[:, None] - d.xanchor, axis=2) + self.radius
        travel = (radii * self.ancestors) @ half_delta
        for fixed in self.fixed:
            delta = np.abs(centers - d.geom_xpos[fixed]) - m.geom_size[fixed]
            sphere_gap = np.max(delta, axis=1) - self.radius[:, 0]
            for i in np.flatnonzero(~separated(sphere_gap, travel)):
                if not separated(self._gap(self.moving[i], fixed), travel[i]):
                    return False
        return True

    def _probe(self, q, half_delta):
        self.state.qpos[:] = q
        self.mj.mj_fwdPosition(self.model, self.state)
        self.nodes += 1
        if self.state.ncon:
            hit = equipment_contact(self.model, self.state)
            if hit:
                return hit
        return None if self._clear(half_delta) else "split"

    def check(self, start, end):
        self.nodes = 0
        return check_interval(start, end, self._probe)


def check_interval(start, end, probe):
    # Interpolate actual, unwrapped joints in motion order.
    delta = end - start
    pending = deque([(0., 1., 0)])
    unresolved = False
    for _ in range(PROTOCOL["max_nodes"]):
        if not pending:
            break
        left, right, depth = pending.popleft()
        mid = (left + right) * .5
        issue = probe(start + mid * delta, np.abs(delta) * ((right - left) * .5))
        if isinstance(issue, dict):
            issue["interval"] = dict(fraction=mid, start_deg=np.degrees(start).tolist(),
                                     end_deg=np.degrees(end).tolist())
            return issue
        if issue is None:
            continue
        if depth >= PROTOCOL["max_depth"]:
            unresolved = True
            continue
        pending.extend(((left, mid, depth + 1), (mid, right, depth + 1)))
    return "unresolved_clearance" if pending or unresolved else None

"""Offline sampled approach checks against the unchanged Menagerie UR5e."""
import math

import numpy as np

if __package__:
    from .grasp_sweep import EquipmentSweep
    from .grasp_workcell import compile_cell, equipment_contact
else:
    from grasp_sweep import EquipmentSweep
    from grasp_workcell import compile_cell, equipment_contact

MAX_STEP = math.radians(12)
STEPS = 5
RETREAT_STEPS = 10
SPACING_M = .01


def mount(x, y, z, yaw_deg, tool):
    values = np.array([x, y, z, yaw_deg, tool], dtype=float)
    if (not np.isfinite(values).all() or np.max(np.abs(values[:3])) > 3 or
            abs(yaw_deg) > 180 or not .06 <= tool <= .4):
        raise ValueError("Invalid virtual fixture or tool length")
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, s, 0., x], [s, -c, 0., y], [0., 0., -1., z], [0., 0., 0., 1.]])


def flange_target(base_grasp, insertion, tool, flip):
    # GraspNet local X points into the object. Flange Z points towards the tips.
    result = base_grasp.copy()
    sign = -1 if flip else 1
    result[:3, :3] = base_grasp[:3, :3] @ np.array([[0, 0, 1], [0, sign, 0], [-sign, 0, 0]])
    result[:3, 3] += (insertion - tool) * result[:3, 2]
    return result


def wrap_near(q, previous, limits):
    low, high = limits.T
    turns = np.rint((previous - q) / math.tau)
    turns = np.clip(turns, np.ceil((low - q) / math.tau), np.floor((high - q) / math.tau))
    return q + math.tau * turns


class Arm:
    sweep = None

    def __init__(self, xml, cell=None):
        import mujoco as mj
        from ur_analytic_ik import ur5e
        self.ik = ur5e.inverse_kinematics
        self.mj = mj
        m = self.m = compile_cell(xml, cell)
        if cell:
            self.sweep = EquipmentSweep(m, cell)
        self.d = mj.MjData(m)
        self.site = m.site("attachment_site").id
        self.floor_geoms = np.flatnonzero(m.geom_group == 3)
        self.limits = m.jnt_range.copy()
        self.home = m.key("home").qpos.copy()
        self.jac = np.empty((6, 6))

    def configuration(self, target, q):
        # The analytic UR and Menagerie link lengths differ slightly. Refine
        # against the latter's site Jacobian, keeping the desired wrist rotation.
        mj, m, d, site = self.mj, self.m, self.d, self.site
        d.qpos[:] = q
        for iteration in range(4):
            mj.mj_fwdPosition(m, d)
            delta = target[:3, 3] - d.site_xpos[site]
            rot = target[:3, :3] @ d.site_xmat[site].reshape(3, 3).T
            error = np.linalg.norm(delta)
            angle = math.acos(np.clip((np.trace(rot) - 1.) / 2., -1., 1.))
            if error <= 5e-5 and angle <= 1e-4:
                break
            if iteration == 3:
                return "pose_error"
            mj.mj_jacSite(m, d, self.jac[:3], self.jac[3:], site)
            skew = (rot - rot.T) / 2
            twist = np.r_[delta, skew[2, 1], skew[0, 2], skew[1, 0]]
            dq = np.linalg.lstsq(self.jac, twist, rcond=1e-6)[0]
            if np.max(np.abs(dq)) > MAX_STEP:
                return "singular"
            d.qpos[:] += dq
        if d.ncon:
            return equipment_contact(m, d) or "self_contact"
        ids = self.floor_geoms
        axis_z = np.abs(d.geom_xmat[ids, 8])
        radius, half = m.geom_size[ids, :2].T
        extent = np.where(m.geom_type[ids] == mj.mjtGeom.mjGEOM_CYLINDER,
                          np.sqrt(np.maximum(0., 1. - axis_z ** 2)), 1.)
        if np.any(d.geom_xpos[ids, 2] < radius * extent + half * axis_z):
            return "below_base"
        return d.qpos.copy(), error, angle, np.vstack([d.xanchor, d.site_xpos[site]])

    def solve(self, goal, approach):
        # Search backwards so endpoint reach and approach failures stay distinct.
        return self._segment(goal, -approach / STEPS * goal[:3, 2], STEPS, None)

    def retreat(self, goal, endpoint):
        # Start exactly at the selected approach endpoint, keeping wrist orientation fixed.
        return self._segment(goal, np.array([0., 0., SPACING_M]), RETREAT_STEPS,
                             np.radians(endpoint["joints_deg"]))

    def _segment(self, goal, offset, steps, seed):
        backward = seed is None
        frontier = [([], self.home if backward else seed)]
        for step in range(0 if backward else 1, steps + 1):
            pose = goal.copy()
            pose[:3, 3] += step * offset
            solutions = np.asarray(self.ik(pose), dtype=float).reshape(-1, 6)
            following, reasons, contact, contact_path = {}, set(), None, None
            for raw in solutions:
                if not np.isfinite(raw).all():
                    continue
                if step and all(np.max(np.abs((raw - prev + np.pi) % math.tau - np.pi)) > MAX_STEP * 2
                                for _, prev in frontier):
                    reasons.add("discontinuous")
                    continue
                config = self.configuration(pose, raw)
                if isinstance(config, dict):
                    contact = contact or config
                    reasons.add("equipment")
                    continue
                if isinstance(config, str):
                    reasons.add(config)
                    continue
                angles, error, angle, links = config
                for history, prev in frontier:
                    q = wrap_near(angles, prev, self.limits)
                    margin = np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q).min()
                    if margin < 0:
                        reasons.add("joint_limit")
                        continue
                    if step and np.max(np.abs(q - prev)) > MAX_STEP:
                        reasons.add("discontinuous")
                        continue
                    if step and self.sweep is not None:
                        # Approach is solved backwards. Check the stored joint
                        # precision, in the order the arm would actually move.
                        pair = [q, prev] if backward else [prev, q]
                        start, end = np.radians(np.degrees(pair).round(6))
                        issue = self.sweep.check(start, end)
                        if isinstance(issue, dict):
                            if contact_path is None:
                                contact, contact_path = issue, history
                            reasons.add("equipment")
                            continue
                        if issue:
                            reasons.add(issue)
                            continue
                    entry = dict(joints_deg=np.degrees(q).round(6).tolist(), links_m=links.round(6).tolist(),
                                 margin_deg=round(math.degrees(margin), 6), residual_mm=round(error * 1000, 6),
                                 residual_deg=round(math.degrees(angle), 7))
                    following.setdefault(tuple(q), (history + [entry], q))
            if not following:
                path, _ = min(frontier, key=lambda item: np.linalg.norm(item[1] - self.home))
                if contact_path is not None:
                    path = contact_path
                return dict(status="blocked", passed_samples=len(path), reasons=sorted(reasons) or ["no_ik"],
                            samples=path[::-1] if backward else path, **({"contact": contact} if contact else {}))
            frontier = list(following.values())
        path, _ = min(frontier, key=lambda item: np.linalg.norm(item[1] - self.home))
        return dict(status="reachable", passed_samples=len(path), samples=path[::-1] if backward else path, reasons=[])

    def check(self, grasp, insertion, tool, approach):
        best = None
        for flip in (False, True):
            goal = flange_target(grasp, insertion, tool, flip)
            result = self.solve(goal, approach)
            result.update(flipped=flip, tip_m=(goal[:3, 3] + goal[:3, 2] * tool).round(6).tolist(),
                          axis=goal[:3, 2].round(8).tolist())
            if result["status"] == "reachable":
                result["retreat"] = self.retreat(goal, result["samples"][-1])
                return result
            if best is None or result["passed_samples"] > best["passed_samples"]:
                best = result
            elif result["passed_samples"] == best["passed_samples"]:
                reasons = sorted(set(best["reasons"] + result["reasons"]))
                # Keep the chosen witness with its own IK history and wrist flip.
                if "contact" in result and ("contact" not in best or "interval" in result["contact"]):
                    best = result
                best["reasons"] = reasons
        return best

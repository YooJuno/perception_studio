"""Small, runtime-free regressions for virtual arm placement and approach checks."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.grasp_sweep import EquipmentSweep, PROTOCOL, separated
from tools.grasp_workcell import layout
from tools.grasp_arm import Arm, flange_target, mount, wrap_near
from tools.grasp_reachability import checked_pose, read


class GraspReachTest(unittest.TestCase):
    def test_subdivision_preserves_unwrapped_motion_and_fails_closed(self):
        sweep = EquipmentSweep.__new__(EquipmentSweep)
        sweep.model = None
        sweep.state = SimpleNamespace(qpos=np.zeros(6), ncon=0)
        def forward(model, data):
            data.ncon = int(abs(data.qpos[0] - 3.15) < 1e-9)
        sweep.mj = SimpleNamespace(mj_fwdPosition=forward)
        sweep._clear = lambda half_delta: False
        with patch("tools.grasp_sweep.equipment_contact", return_value={"link": "tool"}) as contact:
            result = sweep.check(np.full(6, 3.1), np.full(6, 3.3))
            self.assertEqual(result["interval"]["fraction"], .25)
            contact.assert_called_once()
        with patch.dict(PROTOCOL, max_nodes=3):
            self.assertEqual(sweep.check(np.zeros(6), np.ones(6)), "unresolved_clearance")
            self.assertEqual(sweep.nodes, 3)
        self.assertFalse(separated(.01, .01))
        self.assertTrue(separated(.011, .01))

    def test_sweep_in_approach_and_retreat_order(self):
        arm = Arm.__new__(Arm)
        arm.home = np.zeros(6)
        arm.limits = np.tile([-3., 3.], (6, 1))
        arm.ik = lambda pose: [np.full(6, pose[2, 3])]
        arm.configuration = lambda pose, q: (q, 0., 0., np.zeros((7, 3)))
        edges = []
        def check(a, b):
            edges.append((a[0], b[0]))
            return "unresolved_clearance" if len(edges) == 2 else None
        arm.sweep = SimpleNamespace(check=check)
        result = arm.solve(np.eye(4), .05)
        self.assertEqual(result["passed_samples"], 2)
        self.assertEqual(result["reasons"], ["unresolved_clearance"])
        np.testing.assert_allclose(edges, [[-.01, 0], [-.02, -.01]], atol=1e-8)
        edges.clear()
        result = arm.retreat(np.eye(4), {"joints_deg": [0.] * 6})
        self.assertEqual(result["passed_samples"], 1)
        np.testing.assert_allclose(edges, [[0, .01], [.01, .02]], atol=1e-8)

    def test_equipment_layout(self):
        self.assertIsNone(layout(None, .16))
        post = [.48, .16, .28, .12, .08, .56]
        cell = layout([post], .16)
        self.assertEqual(cell["tool_size_m"], [.08, .12, .16])
        self.assertEqual(cell["boxes_m"], [post])
        for invalid in [[post] * 5, [post[:-1]], [post[:-1] + [0]], [[np.inf] + post[1:]], [[3.1] + post[1:]]]:
            with self.assertRaises(ValueError):
                layout(invalid, .16)

    def test_contact_excludes_only_the_colliding_branch(self):
        arm = Arm.__new__(Arm)
        arm.limits = np.tile([-3., 3.], (6, 1))
        arm.home = np.zeros(6)
        arm.ik = lambda pose: [np.zeros(6), np.full(6, .5)]
        witness = {"box": 1, "link": "tool"}
        arm.configuration = lambda pose, q: (witness if q[0] == 0 else (q, 0., 0., np.zeros((7, 3))))
        result = arm.solve(np.eye(4), .05)
        self.assertEqual(result["status"], "reachable")
        self.assertNotIn("contact", result)
        self.assertTrue(all(sample["joints_deg"][0] > 0 for sample in result["samples"]))
        arm.ik = lambda pose: [np.zeros(6)]
        arm.configuration = lambda pose, q: (witness if pose[2, 3] > .02 else (q, 0., 0., np.zeros((7, 3))))
        result = arm.check(np.eye(4), .02, .16, .05)
        self.assertEqual(result["retreat"]["reasons"], ["equipment"])
        self.assertEqual(result["retreat"]["contact"], witness)
        arm.configuration = lambda pose, q: witness
        result = arm.check(np.eye(4), .02, .16, .05)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["contact"], witness)
        self.assertNotIn("retreat", result)

    def test_frame_and_symmetric_jaws(self):
        base = mount(.5, 0, 1, 90, .16)
        np.testing.assert_allclose(base @ [.1, .2, .7, 1], [.7, .1, .3, 1])
        t = flange_target(base, .03, .16, False)
        other = flange_target(base, .03, .16, True)
        np.testing.assert_allclose(t @ [0, 0, .16, 1], base @ [.03, 0, 0, 1])
        np.testing.assert_allclose(other @ [0, .04, .16, 1], t @ [0, -.04, .16, 1])
        self.assertAlmostEqual(np.linalg.det(t[:3, :3]), 1)
        for tool in [.001, np.nan, 50]:
            with self.assertRaises(ValueError):
                mount(0, 0, 0, 0, tool)

    def test_camera_roundoff_and_corruption(self):
        view = dict(world_from_camera=np.eye(4), proposals=[dict(camera_from_grasp=np.eye(4), width_m=.03)])
        p = dict(candidate=0, insertion_m=.02, width_m=.04, world_from_grasp=np.eye(4))
        for value in [1.00000008, -1, 1.01]:
            p["world_from_grasp"][0, 0] = value
            view["proposals"][0]["camera_from_grasp"][0, 0] = value
            if value == 1.00000008:
                np.testing.assert_allclose(checked_pose(view, p), np.eye(4))
            else:
                with self.assertRaises(ValueError):
                    checked_pose(view, p)
        view["world_from_camera"][1, 3] = .05
        p["world_from_grasp"][0, 0] = view["proposals"][0]["camera_from_grasp"][0, 0] = 1
        with self.assertRaises(ValueError):
            checked_pose(view, p)

    def test_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "report.json"
            file.write_text(json.dumps(dict(schema_version=1)))
            _, digest = read(file)
            file.write_text(json.dumps(dict(schema_version=1, instance=3)))
            with self.assertRaises(ValueError):
                read(file, digest)

    def test_continuity_and_limits(self):
        limits = np.array([[-6.28, 6.28], [-3.14, 3.14]])
        wrapped = wrap_near(np.array([-3.13, -3.13]), np.array([3.13, 3.13]), limits)
        np.testing.assert_allclose(wrapped, [2 * np.pi - 3.13, -3.13])

    def test_endpoint_not_enough(self):
        arm = Arm.__new__(Arm)
        arm.limits = np.tile([-3., 3.], (6, 1))
        arm.home = np.zeros(6)
        arm.ik = lambda target: [np.zeros(6)]
        arm.configuration = lambda pose, q: ((q, 0., 0., np.zeros((7, 3))) if pose[2, 3] >= -.02 else "self_contact")
        result = arm.solve(np.eye(4), .05)
        self.assertEqual(result["passed_samples"], 3)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reasons"], ["self_contact"])
        arm.configuration = lambda pose, q: (q, 0., 0., np.zeros((7, 3)))
        arm.ik = lambda target: [np.full(6, .4 if target[2, 3] < 0. else 0.)]
        self.assertEqual(arm.solve(np.eye(4), .05)["reasons"], ["discontinuous"])
        arm.ik = lambda target: [np.full(6, 3.1)]
        self.assertEqual(arm.solve(np.eye(4), .05)["reasons"], ["joint_limit"])
        arm.ik = lambda target: []
        self.assertEqual(arm.solve(np.eye(4), .05)["reasons"], ["no_ik"])

    def test_retreat_starts_at_approach_joints_and_rejects_branch_switch(self):
        arm = Arm.__new__(Arm)
        arm.limits = np.tile([-3., 3.], (6, 1))
        arm.home = np.zeros(6)
        arm.ik = lambda target: [np.full(6, .5)]
        arm.configuration = lambda pose, q: (q, 0., 0., np.zeros((7, 3)))
        result = arm.retreat(np.eye(4), {"joints_deg": [0.] * 6})
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reasons"], ["discontinuous"])
        self.assertEqual(result["passed_samples"], 0)

    def test_retreat_is_world_vertical_and_stops_before_collision(self):
        arm = Arm.__new__(Arm)
        arm.limits = np.tile([-3., 3.], (6, 1))
        arm.home = np.zeros(6)
        goal = np.eye(4)
        goal[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        positions = []
        def ik(target):
            positions.append(target.copy())
            return [np.zeros(6)]
        arm.ik = ik
        arm.configuration = lambda pose, q: ("self_contact" if pose[2, 3] >= .06 else
                                             (q, 0., 0., np.zeros((7, 3))))
        result = arm.retreat(goal, {"joints_deg": [0.] * 6})
        self.assertEqual(result["passed_samples"], 5)
        self.assertEqual(result["reasons"], ["self_contact"])
        np.testing.assert_allclose(np.asarray(positions)[:, 2, 3], np.arange(1, 7) * .01)
        for pose in positions:
            np.testing.assert_array_equal(pose[:2], goal[:2])
            np.testing.assert_array_equal(pose[:3, :3], goal[:3, :3])
        arm.configuration = lambda pose, q: (q, 0., 0., np.zeros((7, 3)))
        result = arm.retreat(goal, {"joints_deg": [0.] * 6})
        self.assertEqual(result["passed_samples"], 10)
        self.assertEqual(result["status"], "reachable")
        self.assertAlmostEqual(positions[-1][2, 3], .1)

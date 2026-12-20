"""Post-selection XYZ-IBD reference-part check for a rigid lift past fixed equipment."""
import hashlib
import json

import numpy as np

if __package__:
    from .grasp_sweep import check_interval, separated
else:
    from grasp_sweep import check_interval, separated


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vertices(path):
    # XYZ-IBD's BOP model is an ASCII PLY with position as the first three fields.
    with path.open(encoding="ascii") as stream:
        if stream.readline().strip() != "ply" or stream.readline().strip() != "format ascii 1.0":
            raise ValueError("Expected the original XYZ-IBD ASCII model")
        fields, count = [], 0
        for _ in range(64):
            line = stream.readline().strip()
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            if line.startswith("property "):
                fields.append(line.split()[-1])
            if line == "end_header":
                break
        else:
            raise ValueError("Invalid XYZ-IBD CAD header")
        if fields[:3] != ["x", "y", "z"] or not 4 <= count <= 200000:
            raise ValueError("Invalid XYZ-IBD CAD coordinates")
        points = np.loadtxt(stream, usecols=(0, 1, 2), max_rows=count) * .001
    if points.shape != (count, 3) or not np.isfinite(points).all() or np.max(np.abs(points)) > 1:
        raise ValueError("Invalid XYZ-IBD CAD vertices")
    return points


def rigid(rotation, translation_mm):
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(rotation).reshape(3, 3)
    pose[:3, 3] = np.asarray(translation_mm).reshape(3) * .001
    u, scale, vt = np.linalg.svd(pose[:3, :3])
    if not np.isfinite(pose).all() or np.max(abs(scale - 1)) > 1e-5 or np.linalg.det(u @ vt) < 0:
        raise ValueError("Invalid XYZ-IBD reference pose")
    pose[:3, :3] = u @ vt
    return pose


def references(root, reports, base):
    # A single fixed reference camera for all policies. Never used by the selector.
    scene = root / "val/000030"
    inputs = [scene / "scene_camera_photoneo.json", scene / "scene_gt_photoneo.json",
              root / "models/obj_000005.ply"]
    cameras, labels = [json.loads(path.read_bytes()) for path in inputs[:2]]
    poses = {}
    for report in reports:
        part = report["instance"]
        for view in report["views"]:
            if view["sensor"] != "photoneo":
                continue
            capture = view["capture"]
            key = (part, capture)
            if key in poses:
                continue
            info = cameras[str(capture)]
            label = labels[str(capture)][part]
            camera = np.linalg.inv(rigid(info.get("cam_R_w2c", info.get("R_w2c")),
                                         info.get("cam_t_w2c", info.get("t_w2c"))))
            mask = scene / "mask_visib_photoneo" / f"{capture:06}_{part:06}.png"
            if (label["obj_id"] != 5 or view["object_id"] != 5 or digest(mask) != view["input_sha256"]["mask"]
                    or not np.allclose(camera, view["world_from_camera"], atol=1e-6, rtol=0)):
                raise ValueError("The selected XYZ-IBD folder does not match the grasp study")
            poses[key] = base @ camera @ rigid(label["cam_R_m2c"], label["cam_t_m2c"])
    return poses, vertices(inputs[-1]), {path.name: digest(path) for path in inputs}


def flange(data):
    site = data.site("attachment_site")
    transform = np.eye(4)
    transform[:3, :3] = site.xmat.reshape(3, 3)
    transform[:3, 3] = site.xpos
    return transform


def contours(points):
    theta = np.arange(32) * np.pi / 16
    directions = np.array([np.cos(theta), np.sin(theta)])
    polygons = []
    for plane in ([0, 1], [0, 2]):
        xy = points[:, plane]
        polygon = xy[np.argmax(xy @ directions, axis=0)].round(6)
        polygons.append(polygon[np.any(polygon != np.roll(polygon, 1, axis=0), axis=1)].tolist())
    return polygons


class Payload:
    def __init__(self, robot, cell, points):
        import mujoco as mj
        self.mj, self.robot = mj, robot
        self.arm = mj.MjData(robot)
        self.points = points
        self.center = points.mean(axis=0)
        self.radius = np.linalg.norm(points - self.center, axis=1).max()
        self.boxes = np.asarray(cell["boxes_m"])
        # Separate collision scene. The reference object never changes the IK
        # search, proposal ranking or original arm-only results.
        spec = mj.MjSpec()
        spec.add_mesh(name="part", uservert=points.ravel().tolist())
        for box in self.boxes:
            spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=box[3:] * .5, pos=box[:3])
        body = spec.worldbody.add_body()
        body.add_freejoint()
        body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname="part", name="load")
        self.model = spec.compile()
        self.load = self.model.geom("load").id
        self.state = mj.MjData(self.model)
        self.segment = np.zeros(6)

    def place(self, q):
        self.arm.qpos[:] = q
        self.mj.mj_fwdPosition(self.robot, self.arm)
        pose = flange(self.arm) @ self.attached
        self.state.qpos[:3] = pose[:3, 3]
        self.mj.mju_mat2Quat(self.state.qpos[3:], np.ascontiguousarray(pose[:3, :3]).ravel())
        self.mj.mj_fwdPosition(self.model, self.state)
        return pose

    def probe(self, q, half_delta):
        pose = self.place(q)
        rot, pos = pose[:3, :3], pose[:3, 3]
        if self.state.ncon:
            hit = self.state.contact[0]
            box = next(int(i) for i in hit.geom if i != self.load)
            tool = self.arm.geom("tool_envelope")
            tip = tool.xpos + tool.xmat.reshape(3, 3)[:, 2] * self.robot.geom("tool_envelope").size[2]
            links = np.vstack((self.arm.xanchor, self.arm.site("attachment_site").xpos, tip))
            return dict(box=box, link="carried part", point_m=hit.pos.round(6).tolist(),
                        links_m=links.round(6).tolist(), joints_deg=np.degrees(q).round(6).tolist(),
                        outlines_m=contours(self.points @ rot.T + pos))
        if half_delta is None:
            return None
        center = rot @ self.center + pos
        motion = (np.linalg.norm(self.arm.xanchor - center, axis=1) + self.radius) @ half_delta
        for index, box in enumerate(self.boxes):
            if separated(np.max(abs(center - box[:3]) - box[3:] * .5) - self.radius, motion):
                continue
            self.segment.fill(0.)
            self.mj.mj_geomDistance(self.model, self.state, self.load, index, 10., self.segment)
            axis = self.segment[3:] - self.segment[:3]
            length = np.linalg.norm(axis)
            if not length > 1e-12:
                return "split"
            axis /= length
            if (box[:3] - center) @ axis < 0:
                axis *= -1
            gap = (box[:3] - pos) @ axis - box[3:] @ np.abs(axis) * .5 - np.max(self.points @ (rot.T @ axis))
            if not separated(gap, motion):
                return "split"
        return None

    def check(self, path, pose):
        start = path["samples"][-1]
        q = np.radians(start["joints_deg"])
        self.arm.qpos[:] = q
        self.mj.mj_fwdPosition(self.robot, self.arm)
        self.attached = np.linalg.inv(flange(self.arm)) @ pose
        initial = self.probe(q, None)
        if initial:
            return dict(status="initial_contact", step=0, contact=initial)
        for i, sample in enumerate(path["retreat"]["samples"], 1):
            end = np.radians(sample["joints_deg"])
            hit = self.probe(end, None) or check_interval(q, end, self.probe)
            if isinstance(hit, dict):
                return dict(status="contact", step=i, contact=hit)
            if hit:
                return dict(status="uncertain", step=i)
            q = end
        return dict(status="clear", step=10)


def check_payload(result, root, reports, base, robot, cell):
    poses, points, hashes = references(root, reports, base)
    payload = Payload(robot, cell, points)
    owners = {}
    for trial in result["rows"]:
        for row in [trial] + ([trial["retry"]] if "retry" in trial else []):
            path = result["paths"][row["path"]]
            if path.get("retreat", {}).get("status") != "reachable":
                continue
            key = row["part"], row["capture"]
            if owners.setdefault(row["path"], key) != key:
                raise ValueError("Ambiguous grasp path for reference part")
            if "payload" not in path:
                path["payload"] = payload.check(path, poses[key])
    result["payload_check"] = dict(method="xyzibd_rigid_hull_v1", object_id=5, inputs=hashes,
                                   vertices=len(points), paths=len(owners))

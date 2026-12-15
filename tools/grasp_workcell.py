"""Optional virtual fixtures for the original UR5e in the robot base frame."""
import numpy as np


def layout(boxes, tool):
    if not boxes:
        return None
    values = np.asarray(boxes, dtype=float)
    if (values.ndim != 2 or values.shape[1] != 6 or len(values) > 4 or not np.isfinite(values).all()
            or np.any(np.abs(values[:, :3]) > 3) or np.any(values[:, 3:] < .01)
            or np.any(values[:, 3:] > 3) or not .06 <= tool <= .4):
        raise ValueError("Expected up to four equipment boxes in meters, center XYZ and full size XYZ")
    # One conservative tool envelope for all openings. The separate GraspNet
    # checks against sensor data still use the actual candidate jaw dimensions.
    return dict(frame="robot_base", boxes_m=values.tolist(), tool_size_m=[.08, .12, float(tool)])


def compile_cell(xml, cell):
    import mujoco as mj
    if not cell:
        return mj.MjModel.from_xml_path(str(xml))
    spec = mj.MjSpec.from_file(str(xml))
    for i, box in enumerate(cell["boxes_m"]):
        spec.worldbody.add_geom(name=f"equipment_{i}", type=mj.mjtGeom.mjGEOM_BOX,
                                pos=box[:3], size=np.array(box[3:]) * .5, contype=0, conaffinity=3)
    site = spec.site("attachment_site")
    half = np.array(cell["tool_size_m"]) * .5
    quat = site.quat / np.linalg.norm(site.quat)
    delta = np.zeros(3)
    mj.mju_rotVecQuat(delta, np.array([0., 0., half[2]]), quat)
    # Only pair the tool with the added equipment, leaving original self contacts unchanged.
    spec.body("wrist_3_link").add_geom(name="tool_envelope", type=mj.mjtGeom.mjGEOM_BOX,
        pos=site.pos + delta, quat=quat, size=half, group=4, contype=2, conaffinity=0, mass=0.)
    return spec.compile()


def equipment_contact(model, data):
    for contact in data.contact:
        for a, b in (contact.geom, contact.geom[::-1]):
            name = model.geom(a).name
            if name.startswith("equipment_"):
                link = "tool" if model.geom(b).name == "tool_envelope" else model.body(model.geom_bodyid[b]).name
                tool = data.geom("tool_envelope")
                tip = tool.xpos + tool.xmat.reshape(3, 3)[:, 2] * model.geom("tool_envelope").size[2]
                links = np.vstack((data.xanchor, data.site("attachment_site").xpos, tip))
                return dict(box=int(name.split("_")[1]), link=link, point_m=contact.pos.round(6).tolist(),
                            links_m=links.round(6).tolist(),
                            joints_deg=np.degrees(data.qpos).round(6).tolist())
    return None

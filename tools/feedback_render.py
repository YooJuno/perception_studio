"""Render aligned top and camera views for the in-app feedback timeline."""
import cv2
import numpy as np

if __package__:
    from .feedback_observations import rotation
else:
    from feedback_observations import rotation


def render(path, policy, step, ego, boxes, obs, points, front, offset):
    canvas = np.full((440, 936, 3), (28, 23, 19), np.uint8)
    muted = (184, 169, 149)
    white = (226, 230, 234)
    green = (151, 226, 103)
    orange = (55, 170, 249)

    def label(x, y, text, color=white):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)

    def screen(xy):
        return np.rint(np.array([672., 353.]) - xy[..., ::-1]*9.).astype(np.int32)

    def box(center, length, width, angle, color, thick=1):
        corners = np.array([[1., 1.], [1., -1.], [-1., -1.], [-1., 1.]]) * [length/2, width/2]
        corners = corners @ rotation(angle).T + center
        cv2.polylines(canvas, [screen(corners)], True, color, thick, cv2.LINE_AA)

    projected = policy in ("fusion", "blend", "neural") and step["support"] is not None
    recorded = obs.views["CAM_FRONT" if "CAM_FRONT" in obs.views else "image_02"].preview
    height = recorded.shape[0]
    label(14, 22, "Recorded front camera")
    canvas[32:32+height, 14:374] = cv2.cvtColor(recorded, cv2.COLOR_GRAY2BGR)
    if projected:
        label(14, 62+height, "Reprojected   /   %.1f%% rig coverage" % (step["support"] * 100.))
        canvas[70+height:70+2*height, 14:374] = cv2.cvtColor(cv2.resize(front, (360, height)), cv2.COLOR_GRAY2BGR)
        if height < 140:
            label(14, 110+2*height, f"Speed     {step['state'][3]*3.6:.1f} km/h", muted)
            label(14, 138+2*height, f"Heading error     {np.rad2deg(offset[2]):+.1f} deg", muted)
    else:
        label(14, 260, {"motion": "Past motion only", "logged": "Recorded sensors fixed"}.get(
            policy, "Outside replay support"), muted)
    for x in range(-5, 36, 5):
        cv2.line(canvas, (398, 353 - 9*x), (928, 353 - 9*x), (46, 39, 34))
    for y in range(-25, 31, 5):
        cv2.line(canvas, (672 - 9*y, 36), (672 - 9*y, 428), (46, 39, 34))
    if policy != "motion":
        xy = points[:, :2]
        if projected:
            xy = xy @ rotation(offset[2]).T + offset[:2]
        pixels = screen(xy)
        keep = np.all((pixels >= [398, 36]) & (pixels < [928, 429]), axis=1)
        x, y = pixels[keep].T
        canvas[y, x] = np.where((points[keep, 2] > .25)[:, None], [172, 147, 107], [75, 66, 58])
    for x, y, length, width, angle in boxes:
        center = (np.array([x, y]) - ego[:2]) @ rotation(ego[2])
        if abs(center[0]) < 28 and abs(center[1]) < 24:
            box(center, length, width, angle-ego[2], (121, 108, 103))
    if "plan" in step:
        path_xy = np.vstack(([0., 0.], step["plan"])) @ rotation(offset[2]).T + offset[:2]
        cv2.polylines(canvas, [screen(path_xy)], False, green, 2, cv2.LINE_AA)
        for p in screen(path_xy[1:]):
            cv2.circle(canvas, p, 3, green, -1, cv2.LINE_AA)
    box(np.array([1.35, 0]), 4.5, 1.9, 0., orange, 2)
    box(offset[:2] + np.array([1.35, 0]) @ rotation(offset[2]).T, 4.5, 1.9, offset[2], green, 2)
    label(400, 22, "Recorded", orange)
    label(500, 22, "Simulation + plan", green)
    label(806, 22, "5 m grid", muted)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError("Failed to encode the sensor feedback preview")
    path.write_bytes(encoded.tobytes())

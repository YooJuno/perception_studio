"""Receding-horizon ego feedback on timestamped recorded traffic. No vehicle interface."""
from time import perf_counter

import numpy as np

if __package__:
    from .feedback_neural import images, bev
    from .feedback_observations import Observation, relative_pose, rotation
    from .imitate import key, predict_features
    from .planner_benchmark import MOTION_HISTORY_NS, motion_features
    from .planner_sensors import low_speed_blend
else:
    from feedback_neural import images, bev
    from feedback_observations import Observation, relative_pose, rotation
    from imitate import key, predict_features
    from planner_benchmark import MOTION_HISTORY_NS, motion_features
    from planner_sensors import low_speed_blend


POLICIES = ("motion", "logged", "fusion", "blend")
OFFSETS = [500_000_000 * i for i in range(1, 7)]
MAX_SHIFT = 3.
MAX_YAW = np.deg2rad(15.)
MIN_SUPPORT = .7
MAX_GAP_NS = 750_000_000


def active_policies(neural):
    return (*POLICIES, "neural") if neural else POLICIES


def segments(rows):
    """Disjoint control intervals, split on sensor gaps and reset after six seconds."""
    group = []
    for row in rows:
        stamp = row["timestamp_ns"]
        if group and stamp <= group[-1]["timestamp_ns"]:
            raise ValueError("Non-increasing sensor timestamps")
        if group and stamp - group[-1]["timestamp_ns"] > MAX_GAP_NS:
            if group[-1]["timestamp_ns"] - group[0]["timestamp_ns"] >= 2_000_000_000:
                yield group
            group = []
        group.append(row)
        if stamp - group[0]["timestamp_ns"] >= 6_000_000_000:
            yield group
            group = [row]
    if group and group[-1]["timestamp_ns"] - group[0]["timestamp_ns"] >= 2_000_000_000:
        yield group


def planar(frame):
    pose = np.asarray(frame["world_from_ego"])
    return np.r_[pose[:2, 3], np.arctan2(pose[1, 0], pose[0, 0])]


def simulated_input(target, states, times):
    # The first call uses only the measured warm-up. All subsequent history is
    # interpolated from that warm-up and the model's own Waymax states.
    t = np.asarray(times)
    past = np.asarray(states)[:, :3].copy()
    past[:, 2] = np.unwrap(past[:, 2])
    query = t[-1] + np.asarray(MOTION_HISTORY_NS) / 1e9
    if query[0] < t[0] - 1e-6:
        raise ValueError("Missing ego warm-up history")
    poses = np.column_stack([np.interp(query, t, axis) for axis in past.T])
    ego = states[-1]
    history = [relative_pose(ego, p).tolist() for p in poses]
    velocity = ((ego[:2] - states[-2][:2]) @ rotation(ego[2])) / (t[-1] - t[-2])
    if t[-1] == 0.:
        velocity = np.asarray(target["constant_velocity_xy"][0]) * 2.
    return dict(dataset=target["dataset"], scene=target["scene"], frame=target["frame"],
                history_xy_yaw=history, constant_velocity_xy=np.outer(np.array(OFFSETS)/1e9, velocity).tolist(),
                future_offset_ns=OFFSETS)


def plan(model, row, rig, pixels=None, lidar=None, blend=False):
    x = motion_features([row])
    channels = ["ego_history"]
    if pixels is not None:
        x = np.concatenate((x, pixels[None, :], lidar[None, :]), axis=1)
        channels.extend([*rig, "lidar_bev"])
    xy = predict_features(model, [row], (x, channels, OFFSETS))[0]
    if blend:
        xy = np.asarray(low_speed_blend([row], [dict(row, predicted_xy=xy)])[0]["predicted_xy"])
    if xy.shape != (6, 2) or not np.isfinite(xy).all():
        raise ValueError("Invalid sensor policy output")
    return xy


def sensor_effects(model, row, rig, obs, pixels, lidar, blend, xy):
    """Hold the simulated history and the other feature block fixed, without advancing time."""
    def change(camera_input, lidar_input):
        alternative = plan(model, row, rig, camera_input, lidar_input, blend)
        return float(np.linalg.norm(xy - alternative, axis=1).mean())

    return dict(camera_delta_m=change(obs.pixels, lidar), lidar_delta_m=change(pixels, obs.lidar))


def command(speed, xy, dt):
    # Pure pursuit to the 1 s waypoint. Bound longitudinal action to avoid reversing.
    x, y = xy[1]
    accel = np.clip(2. * (x - speed), max(-6., -speed / dt), 6.)
    curvature = np.clip(2. * y / max(4., x*x + y*y), -.3, .3) if x > .25 else 0.
    return [float(accel), float(curvature)]


def traffic_boxes(boxes, origin, ego):
    result = []
    for box in boxes:
        if not box.category_name.startswith(("vehicle.", "human.pedestrian.")):
            continue
        center = (np.array(box.translation[:2]) - origin[:2]) @ rotation(origin[2])
        if np.linalg.norm(center - ego[:2]) > 40.:
            continue
        w, x, y, z = box.rotation
        heading = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)) - origin[2]
        result.append([*center, box.size[1], box.size[0], heading])
    return result


def overlap(query, states, boxes):
    result = np.zeros(len(states), dtype=bool)
    if not boxes:
        return result
    poses = np.asarray(states)
    ego = [[x + 1.35*np.cos(yaw), y + 1.35*np.sin(yaw), 4.5, 1.9, yaw] for x, y, yaw, _ in poses]
    for start in range(0, len(boxes), 64):
        chunk = boxes[start:start+64]
        actors = chunk + [[500., 500., 1., 1., 0.]] * (64 - len(chunk))
        result |= query(ego=ego, actors=actors)[:, :len(chunk)].any(axis=1)
    return result


def run_segment(targets, frames, models, rig, annotations, query, save_view):
    policies = active_policies("neural" in models)
    origin = planar(frames[key(targets[0])])
    first = targets[0]
    times = [n / 1e9 for n in MOTION_HISTORY_NS] + [0.]
    initial = np.r_[np.zeros(3), np.linalg.norm(first["constant_velocity_xy"][0]) * 2.]
    histories = [[np.r_[pose, 0.] for pose in first["history_xy_yaw"]] + [initial] for _ in policies]
    traces = [[] for _ in policies]
    ended = [False] * len(policies)
    reference = []
    for index, target in enumerate(targets):
        frame = frames[key(target)]
        ego = relative_pose(origin, planar(frame))
        states = [history[-1] for history in histories]
        boxes = traffic_boxes(annotations.get(frame.get("sample_token"), []), origin, ego)
        contacts = overlap(query, states, boxes)
        reference.append([times[-1], *ego])
        final = index + 1 == len(targets)
        if not final:
            dt = (targets[index+1]["timestamp_ns"] - target["timestamp_ns"]) / 1e9
            if not 0 < dt <= MAX_GAP_NS/1e9:
                raise ValueError("Invalid feedback interval")
        commands = [[0., 0.] for _ in states]
        begin = perf_counter()
        obs = Observation(frame)
        shared_ms = (perf_counter() - begin) * 1000.
        for i, name in enumerate(policies):
            if ended[i]:
                continue
            start = perf_counter()
            state = states[i]
            offset = relative_pose(ego, state)
            error = np.linalg.norm(offset[:2])
            outcome = "overlap" if contacts[i] else "pose limit" if (
                error > MAX_SHIFT or abs(offset[2]) > MAX_YAW) else ""
            step = dict(state=state.tolist(), error_m=float(error), support=None)
            pixels, lidar = obs.pixels, obs.lidar
            front = obs.views["CAM_FRONT" if "CAM_FRONT" in obs.views else "image_02"].image
            points = obs.points
            if name in ("fusion", "blend", "neural") and not outcome:
                if name == "neural":
                    views = []
                    pixels, lidar, support, front, points = obs.observe(offset, views)
                else:
                    pixels, lidar, support, front, points = obs.observe(offset)
                step.update(support=support, camera_change=float(np.mean(np.abs(pixels - obs.pixels))),
                            lidar_change=float(np.mean(np.abs(lidar - obs.lidar))))
                if support < MIN_SUPPORT:
                    outcome = "view limit"
            if not outcome and not final:
                row = simulated_input(first, histories[i], times)
                if name == "neural":
                    camera_input, lidar_input = images(views), bev(points)
                    xy = models["neural"].predict(row, camera_input, lidar_input)
                elif name == "motion":
                    xy = plan(models["motion"], row, rig)
                else:
                    xy = plan(models["fusion"], row, rig, pixels, lidar, name == "blend")
                commands[i] = command(state[3], xy, dt)
                step.update(plan=xy.tolist(), control=commands[i],
                            policy_ms=(perf_counter()-start)*1000. + (0. if name == "motion" else shared_ms))
                if name == "neural":
                    raw_images = images([view.image for view in obs.views.values()])
                    restore_cam = models["neural"].predict(row, raw_images, lidar_input)
                    restore_bev = models["neural"].predict(row, camera_input, bev(obs.points))
                    step.update(camera_delta_m=float(np.linalg.norm(restore_cam - xy, axis=1).mean()),
                                lidar_delta_m=float(np.linalg.norm(restore_bev - xy, axis=1).mean()))
                elif name in ("fusion", "blend"):
                    step.update(sensor_effects(models["fusion"], row, rig, obs, pixels, lidar, name == "blend", xy))
            else:
                step["outcome"] = outcome or "complete"
                ended[i] = True
            traces[i].append(step)
            save_view(index, i, step, ego, boxes, obs, points, front, offset)
        if all(ended):
            break
        updated = query(states=np.array(states).tolist(), controls=commands, dt=dt)
        if updated.shape != (len(states), 4) or not np.isfinite(updated).all():
            raise ValueError("Invalid Waymax state")
        for history, state in zip(histories, updated):
            history.append(state)
        times.append(times[-1] + dt)
    common = min(map(len, traces)) - 1
    # The first three history timestamps precede t=0. Metrics use only the rollout clock.
    clock = np.asarray(reference)[:, 0]
    summaries = []
    for trace in traces:
        distances = [step["error_m"] for step in trace[1:common+1]]
        accel = np.array([step["control"][0] for step in trace[:-1]])
        jerk = np.diff(accel) / np.diff(clock[:len(accel)])
        latency = [step["policy_ms"] for step in trace[:-1]]
        displacement = np.diff(np.asarray([step["state"][:2] for step in trace]), axis=0)
        logged = np.diff(np.asarray(reference)[:len(trace), 1:3], axis=0)
        distance = np.linalg.norm(logged, axis=1)
        projected = (displacement * logged).sum(1) / np.maximum(distance, 1e-6)
        progress = float(projected.sum() / distance.sum()) if distance.sum() >= 1. else None
        summaries.append(dict(progress=progress, outcome=trace[-1]["outcome"], seconds=float(clock[len(trace)-1]),
                              ade_m=float(np.mean(distances)) if distances else None,
                              final_error_m=trace[-1]["error_m"],
                              jerk_rms=float(np.sqrt(np.mean(jerk**2))) if jerk.size else None,
                              policy_p95_ms=float(np.percentile(latency, 95)) if latency else None))
    return dict(scene=first["scene"], start=first["frame"], reference=reference, traces=traces,
                horizon_s=(targets[-1]["timestamp_ns"] - first["timestamp_ns"]) / 1e9,
                common_s=float(clock[common]), summaries=summaries)

"""Capture visualization data from the original V-Max evaluation environment."""

from time import perf_counter

import jax
import numpy as np


def capture(generator, env, step_fn, seed):
    reset, step = jax.jit(env.reset), jax.jit(step_fn)
    replay = []
    key = jax.random.PRNGKey(seed)
    for batch in generator:
        key, scene_key = jax.random.split(key)
        scene_key = jax.random.split(scene_key, 1)[0]
        scene = jax.tree.map(lambda values: values[0], batch)
        scene_key, reset_key = jax.random.split(scene_key)
        state = reset(scene, jax.random.split(reset_key, 1))
        meta = state.state.object_metadata
        ego_indices = np.flatnonzero(np.asarray(meta.is_sdc)[0])
        if len(ego_indices) != 1:
            raise ValueError("A held-out scene has no unique ego vehicle")
        ego = int(ego_indices[0])
        ids, types = np.asarray(meta.ids)[0], np.asarray(meta.object_types)[0]
        current = state.state.current_sim_trajectory
        origin = np.array([current.x[0, ego, 0], current.y[0, ego, 0]])
        road = state.state.roadgraph_points
        xy = np.asarray(road.xy)[0] - origin
        keep = np.asarray(road.valid)[0] & np.all(np.abs(xy) <= 150., axis=-1)
        version = {"origin": origin.tolist(), "road": xy[keep].round(3).tolist(), "frames": []}
        timings = []
        while True:
            current = state.state.current_sim_trajectory
            boxes = np.array(current.stack_fields(["x", "y", "yaw", "length", "width"])[0, :, 0, :])
            boxes[:, :2] -= origin
            if not bool(current.valid[0, ego, 0]) or not np.isfinite(boxes[ego]).all() or not (boxes[ego, 3:] > 0).all():
                raise ValueError("The held-out simulation lost the ego state")
            valid = np.asarray(current.valid)[0, :, 0] & np.isfinite(boxes).all(axis=-1) & (boxes[:, 3:] > 0).all(axis=-1)
            nearby = valid & np.all(np.abs(boxes[:, :2] - boxes[ego, :2]) <= 90., axis=-1)
            nearby[ego] = False
            events = {name: float(state.metrics[name][0]) for name in ("overlap", "offroad", "run_red_light")}
            version["frames"].append({"ego": np.round(boxes[ego].astype(float), 3).tolist(),
                "traffic": np.c_[ids[nearby], types[nearby], boxes[nearby]].round(3).tolist(), "metrics": events})
            if bool(state.done[0]):
                break
            if len(version["frames"]) > 80:
                raise ValueError("The held-out simulation exceeded the V-Max horizon")
            scene_key, step_key = jax.random.split(scene_key)
            jax.block_until_ready((state, step_key))
            start = perf_counter()
            state, _ = step(state, key=step_key)
            jax.block_until_ready(state)
            timings.append((perf_counter() - start) * 1000)
        # Drop the first step of every scene, including JIT compilation on a fresh process.
        version["warm_step_p95_ms"] = float(np.percentile(timings[1:], 95)) if len(timings) > 1 else None
        replay.append(version)
    return replay

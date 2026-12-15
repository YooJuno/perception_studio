"""Batch ego dynamics and box overlap queries in Studio's isolated Waymax environment."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def serve(upstream):
    from waymax_review import require_original
    require_original(upstream)
    import jax
    import jax.numpy as jnp
    from waymax import datatypes
    from waymax.dynamics import InvertibleBicycleModel
    from waymax.utils import geometry

    @jax.jit
    def step(states, controls, interval):
        x, y, yaw, speed = jnp.split(states, 4, axis=1)
        state = datatypes.Trajectory.zeros(x.shape).replace(
            x=x, y=y, yaw=yaw, vel_x=speed*jnp.cos(yaw), vel_y=speed*jnp.sin(yaw),
            valid=jnp.ones_like(x, dtype=bool))
        command = datatypes.Action(data=controls, valid=state.valid)
        model = InvertibleBicycleModel(dt=interval/8)

        def integrate(_, traj):
            update = model.compute_update(command, traj)
            return traj.replace(x=update.x, y=update.y, yaw=update.yaw, vel_x=update.vel_x, vel_y=update.vel_y)

        end = jax.lax.fori_loop(0, 8, integrate, state)
        return jnp.concatenate([end.x, end.y, end.yaw, jnp.hypot(end.vel_x, end.vel_y)], axis=1)

    @jax.jit
    def contacts(ego, actors):
        return geometry.has_overlap(*jnp.broadcast_arrays(ego[:, None, :], actors[None, :, :]))

    for line in sys.stdin:
        data = json.loads(line)
        if "actors" in data:
            result = contacts(jnp.array(data["ego"], dtype=jnp.float32), jnp.array(data["actors"], dtype=jnp.float32))
        else:
            result = step(jnp.array(data["states"], dtype=jnp.float32),
                          jnp.array(data["controls"], dtype=jnp.float32), data["dt"])
        print(json.dumps(result.tolist(), allow_nan=False), flush=True)


@contextmanager
def dynamics(cache):
    if __package__:
        from .waymax_runtime import runtime_manifest
    else:
        from waymax_runtime import runtime_manifest
    runtime = runtime_manifest(cache)
    if not runtime:
        raise ValueError("Use Closed-loop driving → Prepare Waymax before running feedback")
    worker = subprocess.Popen([str(cache / runtime["python"]), "-u", str(Path(__file__).resolve()),
                               str(cache / runtime["upstream"])], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True, env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONDONTWRITEBYTECODE": "1"})

    def request(**payload):
        worker.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        worker.stdin.flush()
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError("The Waymax dynamics worker stopped unexpectedly")
        return np.asarray(json.loads(line))

    try:
        yield request
    finally:
        try:
            worker.stdin.close()
            worker.wait(timeout=3)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            worker.kill()
            worker.wait()
        worker.stdout.close()


if __name__ == "__main__":
    serve(Path(sys.argv[1]))

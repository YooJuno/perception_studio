"""Compare recorded traffic and reactive traffic using the original Waymax simulator."""

import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import numpy as np

if __package__:
    from .processing_queue import digest, write_json
    from .waymax_runtime import FIXTURE, FIXTURE_SHA256, REVISION
else:
    from processing_queue import digest, write_json
    from waymax_runtime import FIXTURE, FIXTURE_SHA256, REVISION

STEP_S = .1
WARMUP = 11
METRICS = ("overlap", "offroad", "log_divergence", "kinematic_infeasibility")
BRAKE_START = 4
BRAKE_DURATION = 12
BRAKE_M_S2 = 4.

class UnusableScenario(ValueError):
    pass


def require_original(source):
    rev = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.run(["git", "-C", str(source), "diff", "HEAD", "--quiet", "--", "waymax"], check=False)
    if rev != REVISION or status.returncode:
        raise ValueError(f"Use the unchanged Waymax checkout at revision {REVISION}")
    sys.path.insert(0, str(source))


def read_scenarios(records, first, count):
    import jax
    import tensorflow as tf
    from waymax import config
    from waymax.dataloader import womd_dataloader, womd_factories

    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    dataset = tf.data.TFRecordDataset(str(records)).with_options(options)
    for ordinal, serialized in enumerate(dataset.skip(first).take(count), first):
        example = tf.train.Example.FromString(serialized.numpy())
        features = example.features.feature
        # WOMD shards use different roadgraph capacities. The original
        # decoder expects the serialized capacity before selecting a scene.
        config_data = config.DatasetConfig(path=str(records),
            max_num_rg_points=len(features["roadgraph_samples/id"].int64_list.value))
        decoded = womd_dataloader.preprocess_serialized_womd_data(serialized, config=config_data)
        state = womd_factories.simulator_state_from_womd_dict(jax.tree.map(np.asarray, decoded))
        tokens = features["scenario/id"].bytes_list.value
        token = tokens[0].decode("utf-8") if tokens else f"record-{ordinal + 1}"
        yield token, state


class Rollout:
    def __init__(self, object_count, reactive):
        import jax
        import jax.numpy as jnp
        from waymax import config, dynamics
        from waymax.agents import expert, waypoint_following_agent
        from waymax.env import planning_agent_environment

        def traffic_vehicles(state):
            meta = state.object_metadata
            return ~meta.is_sdc & (meta.object_types == 1)

        actors = (waypoint_following_agent.IDMRoutePolicy(traffic_vehicles),) if reactive else ()
        environment = planning_agent_environment.PlanningAgentEnvironment(
            dynamics.InvertibleBicycleModel(dt=STEP_S),
            config.EnvironmentConfig(max_num_objects=object_count, init_steps=WARMUP,
                compute_reward=False, metrics=config.MetricsConfig(metrics_to_run=METRICS)),
            sim_agent_actors=actors, sim_agent_params=(None,) if reactive else (),
        )

        def step(state, brake):
            action = expert.infer_expert_action(state, environment.dynamics)
            current = state.current_sim_trajectory
            speed = jnp.max(jnp.where(state.object_metadata.is_sdc, current.speed[..., 0], 0.))
            acceleration = jnp.maximum(-BRAKE_M_S2, -speed / STEP_S)
            action = action.replace(data=action.data.at[0].set(jnp.where(brake, acceleration, action.data[0])))
            return environment.step(state, action), action.data

        def observe(state):
            current = state.current_sim_trajectory
            boxes = current.stack_fields(["x", "y", "yaw", "length", "width"])[..., 0, :]
            return boxes, current.valid[..., 0], environment.metrics(state)

        self.reset = jax.jit(environment.reset)
        self.step = jax.jit(step)
        self.observe = jax.jit(observe)

    def run(self, scene, steps, intervention):
        state = self.reset(scene)
        rows = []
        for step in range(steps + 1):
            command = self.step(state, intervention and BRAKE_START <= step < BRAKE_START + BRAKE_DURATION) if step < steps else None
            boxes, valid, metrics = self.observe(state)
            rows.append((np.asarray(boxes), np.asarray(valid),
                         {name: float(result.value) if bool(result.valid) else None for name, result in metrics.items()},
                         np.asarray(command[1]).tolist() if command else None))
            if command:
                state = command[0]
        return rows


def analyze_case(token, scene, rollouts, requested_steps):
    objects = scene.object_metadata
    ids, types = np.asarray(objects.ids), np.asarray(objects.object_types)
    ego_indices = np.flatnonzero(objects.is_sdc)
    if len(ego_indices) != 1:
        raise UnusableScenario("No unique ego vehicle")
    ego = ego_indices[0]
    logged = np.asarray(scene.log_trajectory.valid[ego])
    invalid = np.flatnonzero(~logged[WARMUP - 1:])
    available = (int(invalid[0]) if len(invalid) else len(logged) - WARMUP + 1) - 1
    steps = min(requested_steps, available)
    if steps <= BRAKE_START + BRAKE_DURATION:
        raise UnusableScenario("Too few valid ego steps for the braking probe")
    rows = [runner.run(scene, steps, intervention) for runner in rollouts for intervention in (False, True)]
    origin = rows[0][0][0][ego, :2]
    road = scene.roadgraph_points
    xy = np.asarray(road.xy) - origin
    path = np.array([row[0][ego, :2] - origin for mode in rows for row in mode])
    mask = np.asarray(road.valid) & np.all((xy >= path.min(axis=0) - 65.) & (xy <= path.max(axis=0) + 65.), axis=1)
    road_points = np.c_[xy[mask], np.asarray(road.types)[mask]]

    def response(base, probe):
        valid = base[1] & probe[1] & (types == 1) & ~np.asarray(objects.is_sdc)
        moved = np.linalg.norm(probe[0][valid, :2] - base[0][valid, :2], axis=1)
        if not len(moved):
            return {"m": 0., "vehicle": None}
        largest = int(np.argmax(moved))
        return {"m": float(moved[largest]), "vehicle": int(ids[valid][largest]) if moved[largest] > 0 else None}

    def snapshot(row):
        boxes, valid, metrics, action = row
        valid = valid & (boxes[:, 3:5] > 0).all(axis=1)
        selected = valid & np.all(np.abs(boxes[:, :2] - boxes[ego, :2]) <= 90., axis=1)
        selected[ego] = False
        own = boxes[ego].astype(float).copy()
        own[:2] -= origin
        traffic = boxes[selected].astype(float)
        traffic[:, :2] -= origin
        return {"ego": own.tolist(), "traffic": np.c_[ids[selected], types[selected], traffic].tolist(),
                "metrics": metrics, "action": action}

    frames = []
    for index, (log_nominal, log_probe, idm_nominal, idm_probe) in enumerate(zip(*rows)):
        if not all(row[1][ego] for row in (log_nominal, log_probe, idm_nominal, idm_probe)):
            raise ValueError(f"Scenario {token} lost its ego state at step {index}")
        left, right = response(log_nominal, log_probe), response(idm_nominal, idm_probe)
        frames.append({"step": index, "log_response": left, "idm_response": right,
                       "recorded_traffic": snapshot(log_probe), "reactive_traffic": snapshot(idm_probe)})
    if max(row["log_response"]["m"] for row in frames) > 1e-4:
        raise RuntimeError("Recorded traffic moved in response to the ego intervention")
    return {"id": token, "steps": steps, "peak_reactive_response_m": max(row["idm_response"]["m"] for row in frames),
            "roadgraph": road_points.tolist(), "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--records", type=Path, help="Local Waymo Open Motion TFExample shard")
    parser.add_argument("--first", type=int, default=0, help="Zero-based starting record")
    parser.add_argument("--scenes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.first < 0 or not 1 <= args.scenes <= 12 or not 20 <= args.steps <= 80:
            raise ValueError("Use a nonnegative record index, 1–12 scenes and 20–80 steps")
        source = args.upstream.resolve(strict=True)
        require_original(source)
        records = args.records.resolve(strict=True) if args.records else source / FIXTURE
        checksum = digest(records)
        if not args.records and checksum != FIXTURE_SHA256:
            raise ValueError("The original Waymax example shard failed verification")
        cases, skipped, backends = [], [], {}
        for token, scene in read_scenarios(records, args.first, args.scenes):
            object_count = scene.log_trajectory.num_objects
            if object_count not in backends:
                backends[object_count] = [Rollout(object_count, False), Rollout(object_count, True)]
            print(f"{token} · Simulating original Waymax traffic policies", flush=True)
            try:
                cases.append(analyze_case(token, scene, backends[object_count], args.steps))
            except UnusableScenario as error:
                skipped.append({"id": token, "reason": str(error)})
                print(f"{token} · Skipped: {error}", flush=True)
        if not cases or digest(records) != checksum:
            raise ValueError("The dataset is empty at the selected offset or changed during evaluation")
        import jax
        cases.sort(key=lambda case: -case["peak_reactive_response_m"])
        write_json(args.output, {"type": "WaymaxClosedLoopReview", "schema_version": 1,
            "simulator": {"commit": REVISION, "backend": jax.default_backend(), "jax": jax.__version__,
                          "package": version("waymo-waymax")},
            "records": {"sha256": checksum, "example_shard": checksum == FIXTURE_SHA256, "first": args.first},
            "protocol": {"step_s": STEP_S, "warmup_steps": WARMUP, "brake_start": BRAKE_START,
                         "brake_steps": BRAKE_DURATION, "brake_m_s2": BRAKE_M_S2,
                         "nominal_ego": "original expert inverse dynamics", "reactive_traffic": "original IDM vehicles"},
            "cases": cases, "skipped": skipped})
        print(f"Saved {len(cases)} scene(s) to {args.output}", flush=True)
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Waymax: {error}\n")


if __name__ == "__main__":
    main()

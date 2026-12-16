"""Run the virtual UR5e check in a separate, versioned Python environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import venv

REV = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
PACKAGES = ["numpy==2.2.6", "mujoco==3.4.0", "ur-analytic-ik==0.1.0.post3"]


def prepare(cache):
    from nuscenes_download import install_lock
    cache.mkdir(exist_ok=True, parents=True)
    env = cache / "ur5e-ik-v1"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    check = ("import numpy,mujoco,importlib.metadata as md; from ur_analytic_ik import ur5e; "
             f"assert all(md.version(p.split('==')[0]) == p.split('==')[1] for p in {PACKAGES!r})")
    if python.is_file() and not subprocess.run([python, "-c", check], stderr=subprocess.DEVNULL).returncode:
        return python
    with install_lock(cache / ".ur5e.lock"):
        if not python.is_file():
            venv.EnvBuilder(with_pip=True).create(env)
        if subprocess.run([python, "-c", check], stderr=subprocess.DEVNULL).returncode:
            subprocess.run([python, "-m", "pip", "install", "--no-input", *PACKAGES], check=True)
            subprocess.run([python, "-c", check], check=True)
    return python


def read(path, expected=None):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16_000_000:
        raise ValueError("Expected a grasp report under 16 MB")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Source grasp report changed")
    value = json.loads(raw)
    if value["schema_version"] != 1:
        raise ValueError("Unsupported grasp report version")
    return value, digest


def parts(path, value):
    if value["type"] == "RgbdGraspReview":
        yield value
        return
    if value["type"] != "RgbdGraspStudy" or len(value["parts"]) != 21:
        raise ValueError("Open the XYZ-IBD sensor comparison first")
    for index, entry in enumerate(value["parts"]):
        folder = path.parent / f"part-{index}"
        if folder.is_symlink() or entry["instance"] != index or not isinstance(entry["sha256"], str):
            raise ValueError("Invalid part index")
        part, _ = read(folder / "report.json", entry["sha256"])
        if part["instance"] != index or part["sensor_validation"]["summary"] != entry["summary"]:
            raise ValueError("Part does not match the study")
        yield part


def checked_pose(view, pick):
    import numpy as np
    index = pick["candidate"]
    if type(index) is not int or not 0 <= index < len(view["proposals"]):
        raise ValueError("Invalid grasp proposal")
    proposal = view["proposals"][index]
    expected = np.asarray(view["world_from_camera"]) @ proposal["camera_from_grasp"]
    pose = np.array(pick["world_from_grasp"], dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose, expected, rtol=0, atol=1e-7) or
            not np.allclose(pose[3], [0, 0, 0, 1], rtol=0, atol=1e-7) or
            pick["insertion_m"] not in (.01, .02, .03, .04) or not 0 < pick["width_m"] <= .10 or
            not any(abs(pick["width_m"] - proposal["width_m"] - x) < 1e-7 for x in (0, .01, .02))):
        raise ValueError("Grasp geometry no longer matches the proposal")
    # BOP rotations have finite precision. Reject nonrigid or reflected inputs
    # before projecting roundoff onto SO(3) for the analytic solver.
    u, scale, vt = np.linalg.svd(pose[:3, :3])
    if np.linalg.det(u @ vt) < 0 or np.max(abs(scale - 1)) > 1e-5:
        raise ValueError("Expected a rigid grasp pose")
    pose[:3, :3] = u @ vt
    return pose


def check_outcome(pick):
    evidence = pick["evidence"]["test"]
    expected = ("collision" if evidence["collision"] else "empty" if evidence["empty"]
                else "insufficient_target" if evidence["target_voxels"] < 3 else "clear")
    if expected != pick["outcome"] or expected != evidence["outcome"]:
        raise ValueError("Inconsistent held-out result")


def retry_order(view, fold):
    # Validate the stored order using only observations from the two input sensors.
    first = fold["policies"]["paired_opening"]
    alternatives = fold["arm_alternatives"]
    if not isinstance(alternatives, list) or len(alternatives) > 79:
        raise ValueError("Invalid number of approach alternatives")
    if "candidate" not in first:
        if alternatives:
            raise ValueError("Alternatives without an original grasp")
        return []
    seen, previous = set(), None
    for pick in [first, *alternatives]:
        checked_pose(view, pick)
        idx = pick["candidate"]
        identity = idx, pick["insertion_m"]
        proposal = view["proposals"][idx]
        checks = [pick["evidence"][name] for name in ("source", "support")]
        if any(c["collision"] or c["empty"] for c in checks):
            raise ValueError("An approach alternative failed its input sensors")
        rank = (-proposal["score"], idx, pick["width_m"],
                max(c["occupied_fraction"] for c in checks), abs(pick["insertion_m"] - .03), pick["insertion_m"])
        if identity in seen or previous is not None and rank < previous:
            raise ValueError("Duplicate or out-of-order approach alternative")
        seen.add(identity)
        previous = rank
    return alternatives


def first_reachable(alternatives, solve):
    for offset, pick in enumerate(alternatives):
        path_index, path = solve(pick)
        if path["status"] == "reachable":
            return offset, path_index
    return None


def evaluate(arm, reports, base, tool):
    if __package__:
        from .grasp_validation import POLICIES, validate_group
    else:
        from grasp_validation import POLICIES, validate_group
    rows, paths, memo = [], [], {}
    summary = {method: dict(total=0, selected=0, clear=0, endpoint=0, approach=0, both=0) for method in POLICIES}
    retry = dict(blocked=0, alternatives=0, reachable=0, both=0, changed_proposal=0)
    enabled = None
    for data in reports:
        if (data["type"] != "RgbdGraspReview" or data["geometry"]["approach_m"] != .05 or
                len(data["sensor_validation"]["folds"]) != 48 or not 0 <= data["instance"] < 21):
            raise ValueError("Expected the XYZ-IBD sensor comparison")
        views = {(v["id"], v["model"]): v for v in data["views"]}
        seen = set()
        for f in data["sensor_validation"]["folds"]:
            ids = [f[k] for k in ("source", "support", "test")]
            group = [views[key, f["model"]] for key in ids]
            validate_group(group)
            key = (*ids, f["model"])
            if key in seen or group[0]["capture"] != f["capture"]:
                raise ValueError("Inconsistent sensor comparisons")
            seen.add(key)
            if enabled is None:
                enabled = "arm_alternatives" in f
            if enabled != ("arm_alternatives" in f):
                raise ValueError("Incomplete approach alternative data")
            alternatives = retry_order(group[0], f) if enabled else []

            def solve(pick):
                world = checked_pose(group[0], pick)
                lookup = (world.tobytes(), pick["insertion_m"])
                if lookup not in memo:
                    memo[lookup] = len(paths)
                    paths.append(arm.check(base @ world, pick["insertion_m"], tool, .05))
                idx = memo[lookup]
                return idx, paths[idx]

            for method in POLICIES:
                stat = summary[method]
                stat["total"] += 1
                p = f["policies"][method]
                outcome = p["outcome"]
                if outcome == "no_selection" and "candidate" not in p:
                    continue
                check_outcome(p)
                index, path = solve(p)
                reachable = path["status"] == "reachable"
                stat["selected"] += 1
                stat["clear"] += int(outcome == "clear")
                stat["endpoint"] += int(path["passed_samples"] > 0)
                stat["approach"] += int(reachable)
                stat["both"] += int(reachable and outcome == "clear")
                rows.append(dict(part=data["instance"], model=f["model"], capture=f["capture"], policy=method,
                                 sensors=[v["sensor"] for v in group], candidate=p["candidate"], outcome=outcome,
                                 insertion_m=p["insertion_m"], width_m=p["width_m"], path=index))
                if not enabled or method != "paired_opening" or reachable:
                    continue
                retry["blocked"] += 1
                retry["alternatives"] += int(bool(alternatives))
                replacement = first_reachable(alternatives, solve)
                if replacement is None:
                    continue
                offset, path_index = replacement
                alternative = alternatives[offset]
                check_outcome(alternative)
                retry["reachable"] += 1
                retry["both"] += int(alternative["outcome"] == "clear")
                retry["changed_proposal"] += int(alternative["candidate"] != p["candidate"])
                rows[-1]["retry"] = dict(rows[-1], alternative=offset, path=path_index,
                                         **{k: alternative[k] for k in ("candidate", "insertion_m", "width_m", "outcome")})
    result = dict(rows=rows, paths=paths, summary=summary)
    if enabled:
        result["retry_summary"] = retry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixture", nargs=5, type=float, default=[.5, 0., 1., 0., .16],
                        metavar=("X", "Y", "Z", "YAW_DEG", "TOOL_M"))
    parser.add_argument("--carry-part", type=Path, metavar="XYZIBD")
    parser.add_argument("--equipment", nargs=6, action="append", type=float, metavar=("X", "Y", "Z", "SX", "SY", "SZ"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker:
        return subprocess.call([prepare(args.cache), "-u", __file__, *sys.argv[1:], "--worker"])
    from grasp_arm import Arm, mount, MAX_STEP, STEPS, RETREAT_STEPS, SPACING_M
    from research_source import pinned_checkout
    import math
    base = mount(*args.fixture)
    data, digest = read(args.input)
    model = pinned_checkout(args.cache / "menagerie", REPO, REV, ("universal_robots_ur5e",))
    from grasp_workcell import layout
    cell = layout(args.equipment, args.fixture[-1])
    if args.carry_part and not cell:
        raise ValueError("Add an equipment box for the carried part check")
    arm = Arm(model / "universal_robots_ur5e/ur5e.xml", cell)
    result = evaluate(arm, parts(args.input, data), base, args.fixture[-1])
    result.update(type="GraspReachability", schema_version=1, source_sha256=digest, fixture=args.fixture,
                  base_from_world=base.tolist(), robot="UR5e", menagerie_revision=REV, packages=PACKAGES,
                  approach_m=.05, sample_count=STEPS + 1, max_joint_step_deg=math.degrees(MAX_STEP),
                  retreat=dict(axis="base_z", sample_count=RETREAT_STEPS, spacing_m=SPACING_M),
                  joint_limits_rad=arm.limits.tolist())
    if cell:
        from grasp_sweep import PROTOCOL
        result["workcell"] = cell
        result["equipment_sweep"] = PROTOCOL
    if args.carry_part:
        from grasp_payload import check_payload
        print("Checking carried CAD geometry...", flush=True)
        check_payload(result, args.carry_part, parts(args.input, data), base, arm.m, cell)
    raw = json.dumps(result, separators=(",", ":"), allow_nan=False)
    if len(raw) > 16_000_000:
        raise ValueError("Report too large, run a single part")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(raw, encoding="utf-8")
    print(result["summary"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

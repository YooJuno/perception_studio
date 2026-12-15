"""Replay saved joint samples against the original camera-space proposals."""
import argparse
from collections import Counter
import math
from pathlib import Path
import json

import mujoco
import numpy as np

from grasp_reachability import parts, read, REV, REPO
from research_source import pinned_checkout
from grasp_workcell import compile_cell, layout
from grasp_sweep import PROTOCOL


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_contacts(model, data, report):
    counts = Counter()
    for path in report["paths"]:
        for name, segment in (("approach", path), ("retreat", path.get("retreat"))):
            if not segment:
                continue
            require(("equipment" in segment["reasons"]) == ("contact" in segment), "Missing equipment contact")
            if "contact" not in segment:
                continue
            hit = segment["contact"]
            require(segment["status"] == "blocked", "Contact on accepted path")
            data.qpos[:] = np.radians(hit["joints_deg"])
            mujoco.mj_forward(model, data)
            site = data.site("attachment_site")
            tip = site.xpos + site.xmat.reshape(3, 3)[:, 2] * report["fixture"][4]
            require(np.max(np.abs(np.vstack([data.xanchor, site.xpos, tip]) - hit["links_m"])) < 2e-6,
                    "Incorrect rejected pose")
            fixture = model.geom("equipment_" + str(hit["box"])).id
            for contact in data.contact:
                if fixture not in contact.geom:
                    continue
                moving = contact.geom[0] if contact.geom[1] == fixture else contact.geom[1]
                link = "tool" if moving == model.geom("tool_envelope").id else model.body(model.geom_bodyid[moving]).name
                if link == hit["link"] and np.linalg.norm(contact.pos - hit["point_m"]) < 1e-4:
                    counts[name] += 1
                    break
            else:
                raise ValueError("Equipment contact did not reproduce")
    return dict(counts)


def check_intervals(model, data, report):
    """Independent fixed sampling of accepted edges, plus replay of both ends of every interval witness."""
    if "equipment_sweep" not in report:
        return {}
    require(report["equipment_sweep"] == PROTOCOL and "workcell" in report, "Unexpected sweep settings")
    counts = Counter()

    def replay(q):
        data.qpos[:] = np.radians(q)
        mujoco.mj_fwdPosition(model, data)
        require(data.ncon == 0, "Unexpected intermediate contact")

    for path in report["paths"]:
        prev = None
        for phase, segment in (("approach", path), ("retreat", path.get("retreat"))):
            if not segment:
                continue
            for point in segment["samples"]:
                q = np.asarray(point["joints_deg"])
                if prev is not None:
                    for i in range(1, 8):
                        replay(prev + (q - prev) * (i / 8))
                        counts["intermediate_poses"] += 1
                    counts["intervals"] += 1
                prev = q
            if "unresolved_clearance" in segment["reasons"]:
                counts["unresolved"] += 1
            hit = segment.get("contact", {})
            if "interval" not in hit:
                continue
            edge = hit["interval"]
            start, end = (np.asarray(edge[key]) for key in ("start_deg", "end_deg"))
            t = edge["fraction"]
            anchor = segment["samples"][0]["joints_deg"] if phase == "approach" else prev
            require(np.allclose(end if phase == "approach" else start, anchor, atol=1e-6, rtol=0),
                    "Interval does not join the recorded motion")
            require(0 < t < 1 and np.max(np.abs(end - start)) <= 12.00001 and
                    np.allclose(start + t * (end - start), hit["joints_deg"], atol=1e-6, rtol=0),
                    "Invalid interpolated joint pose")
            replay(start)
            replay(end)
            counts["intermediate_contacts"] += 1
    return dict(equipment_sweep=dict(PROTOCOL, **counts))


def audit(xml, source, fingerprint, report):
    require(report["source_sha256"] == fingerprint and report["menagerie_revision"] == REV, "Wrong source")
    x, y, z, yaw, tool = report["fixture"]
    cell = layout(report.get("workcell", {}).get("boxes_m"), tool)
    require(cell == report.get("workcell"), "Invalid equipment setup")
    model = compile_cell(xml, cell)
    data = mujoco.MjData(model)
    contacts = check_contacts(model, data, report)
    sweep = check_intervals(model, data, report)
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    rotation = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
    checks, worst_mm, worst_deg = 0, 0., 0.
    failed = Counter()
    expected, alternatives = {}, {}
    recovered = Counter()
    retreat_checks = 0
    for part in source:
        views = {(v["id"], v["model"]): v for v in part["views"]}
        for fold in part["sensor_validation"]["folds"]:
            cameras = [views[fold[k], fold["model"]] for k in ("source", "support", "test")]
            view = cameras[0]
            for policy, pick in fold["policies"].items():
                if "candidate" not in pick:
                    continue
                key = (part["instance"], fold["capture"], fold["model"], *(v["sensor"] for v in cameras), policy)
                proposal = view["proposals"][pick["candidate"]]
                expected[key] = (np.array(view["world_from_camera"]) @ proposal["camera_from_grasp"], pick)
            for offset, pick in enumerate(fold.get("arm_alternatives", [])):
                proposal = view["proposals"][pick["candidate"]]
                key = (part["instance"], fold["capture"], fold["model"], *(v["sensor"] for v in cameras),
                       "paired_opening", offset)
                alternatives[key] = (np.array(view["world_from_camera"]) @ proposal["camera_from_grasp"], pick)
    rows = []
    for row in report["rows"]:
        rows.append(row)
        if "retry" in row:
            require(report["paths"][row["path"]]["status"] == "blocked", "Retry for reachable pick")
            other = row["retry"]
            require(all(row[k] == other[k] for k in ("part", "capture", "model", "sensors", "policy")),
                    "Retry belongs to a different capture")
            require(report["paths"][other["path"]]["status"] == "reachable", "Unreachable retry")
            recovered["reachable"] += 1
            recovered["both"] += int(other["outcome"] == "clear")
            rows.append(other)
    for row in rows:
        key = (row["part"], row["capture"], row["model"], *row["sensors"], row["policy"])
        if "alternative" in row:
            matrix, pick = alternatives.pop((*key, row["alternative"]))
        else:
            matrix, pick = expected.pop(key)
        require(all(row[k] == pick[k] for k in ("candidate", "width_m", "insertion_m", "outcome")), "Pick mismatch")
        path = report["paths"][row["path"]]
        samples = path["samples"]
        require(len(samples) == path["passed_samples"] and (len(samples) == 6) == (path["status"] == "reachable"),
                "Incorrect path status")
        if row["policy"] == "paired_opening" and row["outcome"] == "clear" and len(samples) < 6:
            failed["approach" if samples else "endpoint"] += 1
        basis = rotation @ matrix[:3, :3]
        origin = rotation @ matrix[:3, 3] + [x, y, z]
        prev = None
        retreat = []
        if report.get("retreat"):
            require(report["retreat"] == dict(axis="base_z", sample_count=10, spacing_m=.01), "Invalid retreat")
            require(("retreat" in path) == (len(samples) == 6), "Unexpected retreat status")
            if "retreat" in path:
                risen = path["retreat"]
                retreat = risen["samples"]
                require(len(retreat) == risen["passed_samples"] <= 10 and
                        (len(retreat) == 10) == (risen["status"] == "reachable"), "Invalid retreat samples")
                retreat_checks += len(retreat)
        for j, sample in enumerate(samples + retreat):
            q = np.radians(sample["joints_deg"])
            require(np.all(q >= model.jnt_range[:, 0]) and np.all(q <= model.jnt_range[:, 1]), "Joint limit")
            if prev is not None:
                require(np.max(abs(q - prev)) <= math.radians(12.00001), "Joint discontinuity")
            prev = q
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            site = data.site("attachment_site")
            require(data.ncon == 0, "Unexpected contact")
            if cell:
                tool_geom = data.geom("tool_envelope")
                actual_tip = tool_geom.xpos + tool_geom.xmat.reshape(3, 3)[:, 2] * tool * .5
                require(np.linalg.norm(actual_tip - data.site("attachment_site").xpos
                                       - data.site("attachment_site").xmat.reshape(3, 3)[:, 2] * tool) < 1e-7,
                        "Incorrect tool envelope")
            axes = site.xmat.reshape(3, 3)
            actual = site.xpos + axes[:, 2] * tool
            displacement = j + 1 - len(samples)
            target = origin + basis[:, 0] * (pick["insertion_m"] + .01 * min(0, displacement))
            target[2] += .01 * max(0, displacement)
            worst_mm = max(worst_mm, 1000 * np.linalg.norm(target - actual))
            for got, want in ((axes[:, 2], basis[:, 0]), (axes[:, 1], basis[:, 1] * (-1 if path["flipped"] else 1))):
                worst_deg = max(worst_deg, math.degrees(math.acos(np.clip(got @ want / np.linalg.norm(want), -1., 1.))))
            checks += 1
    require(not expected and worst_mm < .07 and worst_deg < .006, "Incomplete replay or excessive tip residual")
    if "retry_summary" in report:
        require(all(recovered[k] == report["retry_summary"][k] for k in ("reachable", "both")),
                "Inconsistent approach retry totals")
    paired = {}
    for label in ("first", "with_alternatives"):
        clear = approach = lifted = 0
        for trial in report["rows"]:
            if trial["policy"] != "paired_opening":
                continue
            pick = trial.get("retry", trial) if label == "with_alternatives" else trial
            if pick["outcome"] != "clear":
                continue
            clear += 1
            path = report["paths"][pick["path"]]
            approach += int(path["status"] == "reachable")
            lifted += int(path.get("retreat", {}).get("status") == "reachable")
        paired[label] = dict(sensor=clear, approach=approach, retreat=lifted if report.get("retreat") else None)
    require(paired["first"]["approach"] == report["summary"]["paired_opening"]["both"], "Incorrect count")
    return dict(**sweep, **(dict(workcell=cell, rejected_contacts=contacts) if cell else {}),
                paired_opening_passes=paired, retry=dict(recovered), fixture=report["fixture"],
                counts=report["summary"], paired_opening_clear_blocked=dict(failed),
                checks=checks, retreat_checks=retreat_checks, worst_tip_mm=round(worst_mm, 6), worst_axis_deg=round(worst_deg, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    root = pinned_checkout(args.cache / "menagerie", REPO, REV, ("universal_robots_ur5e",))
    xml = root / "universal_robots_ur5e/ur5e.xml"
    study, digest = read(args.source)
    results = [audit(xml, parts(args.source, study), digest, read(file)[0]) for file in args.reports]
    print(json.dumps(dict(source_sha256=digest, menagerie_revision=REV, results=results), indent=2))

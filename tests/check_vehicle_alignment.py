"""Exercise native PCL alignment and strict held-out separation on deterministic crops."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.object_clouds import write_pcd
from tools.object_alignment_audit import score


def verify_drafts(binary, folder, data):
    manifest = folder / "frames.jsonl"
    index = folder / "objects/index.json"
    revision = folder / "objects/tracks.json"
    picks = folder / "choices.json"
    versions = folder / "alignment-reviews"
    track = copy.deepcopy(data["tracks"][0])
    for row in track["observations"]:
        for key in ("points", "status", "cloud", "source_scan_sha256", "world_from_lidar"):
            del row[key]
    identity = {key: track[key] for key in ("scene", "track_id", "profile")}
    accepted = dict(track["observations"][2], **identity)
    parent = dict(type="ReviewedTracklets", schema_version=1, version=7, recording=str(manifest),
                  source_tracklets=str(folder / "tracklets.jsonl"), units="meters", frame_id="lidar_flu",
                  tracks=[track, dict(track, profile="other")], accepted_labels=[accepted, dict(accepted, profile="other")])
    manifest.write_text("".join(json.dumps(dict(scene="scene", frame=row["frame"], lidar="scan.bin", cameras=[],
                                              timestamp_ns=row["timestamp_ns"], timestamp_domain="clock")) + "\n"
                                for row in track["observations"]), encoding="utf-8")
    data.update(track_revision="objects/tracks.json", source_recording=str(manifest), revision=7,
                source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())

    def write_parent():
        revision.write_text(json.dumps(parent), encoding="utf-8")
        data["track_revision_sha256"] = hashlib.sha256(revision.read_bytes()).hexdigest()
        index.write_text(json.dumps(data), encoding="utf-8")

    def save(rows, failure=None):
        picks.write_text(json.dumps(rows), encoding="utf-8")
        result = subprocess.run([binary, "--draft-vehicle-alignment", folder, picks],
                                capture_output=True, text=True, timeout=45)
        if failure:
            assert result.returncode and failure in result.stderr, result.stderr
            return
        assert result.returncode == 0, result.stderr
        summary = json.loads(result.stdout)
        assert summary["changes"] == len(rows)
        return json.loads(Path(summary["draft"]).read_text(encoding="utf-8"))

    write_parent()
    original = [p.read_bytes() for p in (manifest, index, revision)]
    icp = dict(identity, frame="1", method="icp")
    axis = dict(identity, frame="4", method="oriented")
    first = save([axis, icp])
    assert first["version"] == 1 and first["vehicle_alignment"]["parent_version"] == 7
    assert first["vehicle_alignment"]["parent_sha256"] == data["track_revision_sha256"]
    assert first["tracks"][1] == parent["tracks"][1] and first["accepted_labels"] == parent["accepted_labels"]
    before = track["observations"]
    after = first["tracks"][0]["observations"]
    assert all(before[i] == after[i] for i in (0, 2, 3, 5))
    assert after[1]["state"] == after[4]["state"] == "unreviewed"
    assert np.allclose(after[1]["box_lidar"]["center_m"], [9., 0., 0.], atol=1.e-4)
    assert after[4]["box_lidar"]["center_m"] == before[4]["box_lidar"]["center_m"]
    assert after[4]["box_lidar"]["orientation_xyzw"] != before[4]["box_lidar"]["orientation_xyzw"]
    for edit in first["vehicle_alignment"]["changes"]:
        def pose(box):
            matrix = np.eye(4)
            matrix[:3, :3] = Rotation.from_quat(box["orientation_xyzw"]).as_matrix()
            matrix[:3, 3] = box["center_m"]
            return matrix
        i = int(edit["frame"])
        assert edit["before"] == before[i]["box_lidar"]
        assert np.allclose(pose(after[i]["box_lidar"]) @ edit["corrected_from_crop"], pose(edit["before"]))
    second = save([dict(icp, method="stationary")])
    assert second["version"] == 2 and second["tracks"][0]["observations"][4] == before[4]
    assert original == [p.read_bytes() for p in (manifest, index, revision)]
    assert json.loads((versions / "v1/tracks.json").read_text(encoding="utf-8")) == first
    save([], "at least one")
    save([icp, dict(icp, method="oriented")], "one method")
    save([dict(icp, matrix=np.eye(4).tolist())], "external transforms")
    save([dict(icp, method="custom")], "Choose icp")
    save([dict(icp, frame="5")], "held-out")
    save([dict(icp, frame="2")], "locked")
    save([dict(icp, frame="0")], "locked")
    save([dict(icp, profile="other")], "detector tracks")
    revision.write_bytes(original[2] + b" ")
    save([icp], "revision changed")
    write_parent()
    manifest.write_bytes(original[0] + b" ")
    save([icp], "recording or revision")
    manifest.write_bytes(original[0])
    track["source"] = "ground_truth"
    write_parent()
    save([icp], "detector tracks")
    del track["source"]
    before[1]["state"] = "rejected"
    write_parent()
    save([icp], "disagree")
    before[1]["state"] = "unreviewed"
    before[2].update(evidence="interpolated", anchors=[before[1], before[3]])
    write_parent()
    data["tracks"][0]["observations"][2].update(evidence="interpolated", status="unmeasured")
    index.write_text(json.dumps(data), encoding="utf-8")
    save([icp], "locked")
    assert not (versions / "v3").exists()


def verify(binary, folder):
    root = folder / "objects" / "vehicle"
    root.mkdir(parents=True)
    rng = np.random.default_rng(493)
    points = rng.uniform([-1.8, -.8, -.7], [1.8, .8, .7], (300, 3))
    rows, frames, truth = [], [], {}
    for i in range(6):
        token = str(i)
        dx = .04 if i == 1 else 0.
        stamp = i * 500_000_000
        cloud = root / f"scan-{i:06}.pcd"
        xyz = points[:250 if i else 300] - [dx, 0, 0]
        scan = np.c_[xyz, np.ones(len(xyz))]
        write_pcd(cloud, scan)
        pose = np.eye(4)
        pose[0, 3] = i
        orientation = Rotation.from_euler("z", np.pi if i == 3 else 0.).as_quat().tolist()
        source = dict(frame=token, timestamp_ns=stamp, source_scan_sha256=hashlib.sha256(token.encode()).hexdigest())
        frames.append(dict(source, scene="scene"))
        rows.append(dict(source, status="measured", state="accepted" if i == 2 else "unreviewed",
                         evidence="observed", timestamp_domain="clock", class_name="car", points=len(xyz),
                         cloud=cloud.relative_to(folder).as_posix(), world_from_lidar=pose.tolist(),
                         box_lidar={"center_m": [10. - i + dx, 0., 0.], "size_m": [4., 2., 1.65],
                                    "orientation_xyzw": orientation}))
        truth[token] = [{"class_name": "vehicle.car", "center": [10. - i, 0., 0.],
                         "orientation_xyzw": [0., 0., 0., 1.], "id": "vehicle"}]
    data = dict(type="ObjectClouds", schema_version=1, frame_id="object", units="meters", voxel_m=.03,
                tracks=[dict(scene="scene", profile="studio", track_id="42", observations=rows)])

    def run(expected_failure=None):
        (root.parent / "index.json").write_text(json.dumps(data), encoding="utf-8")
        result = subprocess.run([binary, "--check-object-alignment", folder], capture_output=True, text=True, timeout=45)
        if expected_failure:
            assert result.returncode != 0 and expected_failure in result.stderr, result.stderr
            return
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    fitted = run()
    track = fitted["tracks"][0]
    assert track["anchor"] == "0" and track["held_out"] == "5" and len(track["scans"]) == 5
    assert track["scans"][2]["status"] == "reviewed" and "stationary_from_crop" not in track["scans"][2]
    assert track["scans"][1]["status"] == "adjusted"
    assert np.isclose(track["scans"][1]["anchor_from_crop"][0][3], .04, atol=1.e-4)
    assert np.allclose(track["scans"][3]["oriented_from_crop"], np.eye(4), atol=1.e-6)
    audit = score(data, fitted, frames, truth)
    assert audit["summary"]["center_m"]["adjusted"] < .001
    assert audit["oriented"]["summary"]["opposite_heading"]["original"] == 1
    assert audit["oriented"]["summary"]["axis_deg"]["original"] < 1e-4
    assert audit["stationary"]["summary"]["center_m"]["adjusted"] < .001
    ambiguous = copy.deepcopy(truth)
    ambiguous["1"].append(dict(truth["1"][0], id="other"))
    assert score(data, fitted, frames, ambiguous)["summary"]["skipped"]["no_unique_match"] == 1
    changed = copy.deepcopy(truth)
    changed["1"][0]["id"] = "other"
    assert score(data, fitted, frames, changed)["summary"]["skipped"]["different_instance"] == 1
    review_data = copy.deepcopy(data)
    review_data["tracks"][0]["observations"][4]["box_lidar"]["orientation_xyzw"] = (
        Rotation.from_euler("z", .04).as_quat().tolist())
    verify_drafts(binary, folder, review_data)

    # Even an extreme held-out position must not affect prior corrections or the anchor.
    rows[-1]["box_lidar"]["center_m"] = [90., 0., 0.]
    write_pcd(folder / rows[-1]["cloud"], np.c_[points[:250] + 5., np.ones(250)])
    changed = run()["tracks"][0]
    assert changed["scans"] == track["scans"] and changed["anchor"] == track["anchor"]
    assert changed["adjusted"]["matched"] == 0 < track["adjusted"]["matched"]
    rows[4]["box_lidar"]["center_m"][0] += 2.
    assert "stationary" not in run()["tracks"][0]
    data["tracks"][0]["source"] = "ground_truth"
    assert run()["tracks"] == []
    data["tracks"][0]["source"] = "detector"
    rows[-1]["cloud"] = rows[0]["cloud"]
    run("distinct measured scans")
    rows[-1]["cloud"] = "objects/../escape.pcd"
    run("distinct measured scans")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        verify(Path(sys.argv[1]).resolve(), Path(tmp))

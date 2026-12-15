"""Exercise industrial calibration and pose composition through the native app."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def pose(angles, translation):
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    matrix = np.eye(4)
    matrix[:3, :3] = rz @ ry @ rx
    matrix[:3, 3] = translation
    return matrix


def cloud(path, points):
    with path.open("w", encoding="ascii") as output:
        output.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
                     f"WIDTH {len(points)}\nHEIGHT 1\nPOINTS {len(points)}\nDATA ascii\n")
        np.savetxt(output, points, fmt="%.9f")


def calibrations(camera, target):
    angles = [(0, 0, 0), (.23, 0, 0), (0, -.36, 0), (0, 0, .28), (-.13, .19, -.07),
              (.16, .05, -.19), (.12, -.27, .19), (.17, .31, .24)]
    poses = [pose(rotation, (.1 + .04 * i, -.2 + .008 * i**2, .5 + .03 * i))
             for i, rotation in enumerate(angles)]
    for mount in ("eye_in_hand", "eye_to_hand"):
        fixed = mount == "eye_to_hand"
        samples = []
        for i, gripper in enumerate(poses):
            relative = gripper if fixed else np.linalg.inv(gripper)
            sensor_target = np.linalg.inv(camera) @ relative @ target
            samples.append({"T_base_tool": gripper.tolist(), "T_camera_target": sensor_target.tolist(),
                            "held_out": i >= 6})
        yield fixed, {"mount": mount, "samples": samples}


def check_bop_index(executable, root):
    dataset = root / "recording"
    (dataset / "models").mkdir(parents=True)
    scene = dataset / "val" / "000030"
    scene.mkdir(parents=True)
    for sensor, frames in (("_photoneo", (1, 3)), ("_realsense", (9,))):
        (scene / f"scene_camera{sensor}.json").write_text("{}", encoding="utf-8")
        (scene / f"scene_gt{sensor}.json").write_text("{}", encoding="utf-8")
        mask = scene / f"mask_visib{sensor}"
        depth = scene / f"depth{sensor}"
        mask.mkdir()
        depth.mkdir()
        for image in frames:
            (mask / f"{image:06}_000000.png").touch()
            (depth / f"{image:06}.tif").touch()
        (depth / "000050.tif").touch()
        (mask / "000060_000000.png").touch()
    run = subprocess.run([executable, "--bop", str(dataset)], check=True, text=True, capture_output=True)
    rows = json.loads(run.stdout)
    assert [(row["sensor"], row["image_ids"]) for row in rows] == [("photoneo", [1, 3]), ("realsense", [9])]


def check_automatic_mask(executable, root):
    dataset = root / "automatic"
    models = dataset / "models"
    models.mkdir(parents=True)
    scene = dataset / "val" / "000001"
    depth = scene / "depth"
    masks = scene / "mask_visib"
    depth.mkdir(parents=True)
    masks.mkdir()
    sample = np.full((96, 128), 1000, dtype=np.uint16)
    sample[15:40, 12:43] = 730
    sample[45:70, 70:108] = 810
    Image.fromarray(sample).save(depth / "000007.png")
    mask = np.zeros(sample.shape, dtype=np.uint8)
    mask[15:40, 12:43] = 255
    Image.fromarray(mask).save(masks / "000007_000000.png")
    (scene / "scene_camera.json").write_text(json.dumps({"7": {
        "cam_K": [160, 0, 64, 0, 160, 48, 0, 0, 1], "depth_scale": 1}}), encoding="utf-8")
    (scene / "scene_gt.json").write_text(json.dumps({"7": [{
        "obj_id": 1, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [1, 2, 730]}]}),
        encoding="utf-8")
    (models / "obj_000001.ply").write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
        "property float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0\n25 0 0\n25 25 0\n0 25 0\n3 0 1 2\n3 0 2 3\n", encoding="ascii")
    command = [executable, "--bop", str(dataset), "--image", "7"]
    auto = subprocess.run(command + ["--segmentation", "depth"], capture_output=True, text=True, check=True)
    report = json.loads(auto.stdout)
    assert report["support_plane_removed"], report
    assert {tuple(m["bbox_xywh"]) for m in report["candidates"]} == {(12, 15, 31, 25), (70, 45, 38, 25)}

    compare = command + ["--segmentation", "depth", "--model", "1", "--instance", "0", "--foundationpose"]
    missed = subprocess.run(compare + ["--target-pixel", "0,0"], capture_output=True, text=True, check=True)
    comparison = json.loads(missed.stdout)
    failed_case = root / "failed-pose-report.json"
    failed_case.write_text(json.dumps(comparison), encoding="utf-8")
    reopened = json.loads(subprocess.check_output([executable, "--industrial-job", str(failed_case)], text=True))
    assert reopened == comparison, reopened
    assert "candidate" not in comparison["dataset"] and comparison["mask_iou"] == 0
    for method in (comparison, comparison["pose_comparison"]["pcl"]):
        assert method["object"]["status"] == "no_target_candidate", method
        assert method["within_20mm_15deg"] is False, method
    outside = subprocess.run(compare + ["--target-pixel", "128,96"], capture_output=True, text=True)
    assert outside.returncode and "Target pixel is outside the image" in outside.stderr, outside
    gray = scene / "gray"
    gray.mkdir()
    Image.new("L", (128, 96), 128).save(gray / "000007.png")
    prompt = command + ["--prompt-pixel", "128,96", "--segmentation"]
    outside_prompt = subprocess.run(prompt + ["sam2.1-tiny"], capture_output=True, text=True)
    assert outside_prompt.returncode and "Prompt pixel is outside the image" in outside_prompt.stderr, outside_prompt
    outside_meta = subprocess.run(prompt + ["sam2.1-meta-tiny"], capture_output=True, text=True)
    assert outside_meta.returncode and "Prompt pixel is outside the image" in outside_meta.stderr, outside_meta
    wrong_method = subprocess.run(prompt + ["depth"], capture_output=True, text=True)
    assert wrong_method.returncode and "Use --prompt-pixel with --segmentation sam2.1-tiny" in wrong_method.stderr

    predictions = root / "external-poses.csv"
    predictions.write_text("scene_id,im_id,obj_id,score,R,t,time\n"
                           '1,7,1,0.2,"1 0 0 0 1 0 0 0 1","90 2 730",0.1\n'
                           "1,7,1,0.9,1 0 0 0 1 0 0 0 1,1 2 730,-1\n", encoding="ascii")
    replay = subprocess.run(command + ["--pose-csv", str(predictions)], capture_output=True, text=True, check=True)
    report = json.loads(replay.stdout)
    assert report["prediction"]["count"] == 2 and report["prediction"]["score"] == .9, report
    assert report["reference"]["translation_error_m"] < 1e-9, report

    # Multi-sensor BOP CSVs need an explicit matching camera sidecar.
    for stem in ("scene_camera", "scene_gt", "scene_gt_info"):
        source = scene / f"{stem}.json"
        if source.is_file(): (scene / f"{stem}_photoneo.json").write_bytes(source.read_bytes())
    for stream in ("depth", "mask_visib"):
        target = scene / f"{stream}_photoneo"
        target.mkdir()
        for source in (scene / stream).iterdir():
            (target / source.name).write_bytes(source.read_bytes())
    catalog = json.loads(subprocess.check_output([executable, "--bop", dataset], text=True))
    sensor_view = next(view["view"] for view in catalog if view["sensor"] == "photoneo")
    sensor_command = command + ["--view", str(sensor_view), "--pose-csv", str(predictions)]
    refused = subprocess.run(sensor_command, text=True, capture_output=True)
    assert refused.returncode and ".meta.json" in refused.stderr, refused
    sidecar = Path(str(predictions) + ".meta.json")
    sidecar.write_text(json.dumps({"dataset": dataset.name, "sensor": "realsense", "pose_frame": "selected_sensor_camera"}))
    refused = subprocess.run(sensor_command, text=True, capture_output=True)
    assert refused.returncode and "match the selected" in refused.stderr, refused
    sidecar.write_text(json.dumps({"dataset": dataset.name, "sensor": "photoneo", "pose_frame": "selected_sensor_camera"}))
    sensor_report = json.loads(subprocess.check_output(sensor_command, text=True))
    assert sensor_report["reference"]["translation_error_m"] < 1e-9, sensor_report
    for path in scene.glob("*_photoneo*"):
        if path.is_dir():
            for child in path.iterdir(): child.unlink()
            path.rmdir()
        else:
            path.unlink()

    (scene / "scene_gt.json").unlink()
    (masks / "000007_000000.png").unlink()
    masks.rmdir()
    Image.fromarray(sample).save(depth / "000008.png")
    catalog = subprocess.run(command[:-2], capture_output=True, text=True, check=True)
    assert json.loads(catalog.stdout)[0]["image_ids"] == [7]
    unlabeled = subprocess.run(command + ["--segmentation", "depth"], capture_output=True, text=True, check=True)
    assert len(json.loads(unlabeled.stdout)["candidates"]) == 2


def check_foundationpose_guidance(executable, root, camera, object_pose, capture, tool_offset):
    cached = root / "cached-pose.json"
    cached.write_text(json.dumps({"schema_version": 1, "units": "meters",
                                  "inference": {"method": "foundationpose", "depth_inlier_score": .63},
                                  "object": {"T_camera_object": object_pose.tolist()},
                                  "T_base_tcp_goal": np.eye(4).tolist()}), encoding="utf-8")
    job = root / "guidance.json"
    wrist = {"mount": "eye_in_hand", "T_tool_camera": camera.tolist()}
    fixed = {"mount": "eye_to_hand", "T_base_camera": camera.tolist(), "source": "fixture"}
    time = 1_701_000_000_000_000_000
    instance = {"T_base_tool_at_capture": capture.tolist(), "T_object_tcp": tool_offset.tolist(),
                "camera_timestamp_ns": time, "robot_timestamp_ns": time + 30_000_000}

    def run(calibration, obj, check=True):
        job.write_text(json.dumps({"schema_version": 1, "units": "meters", "pose_report": cached.name,
                                   "calibration": calibration, "object": obj}), encoding="utf-8")
        return subprocess.run([executable, "--industrial-job", str(job)], check=check, text=True,
                              capture_output=True)

    for calibration, base_camera in ((fixed, camera), (wrist, capture @ camera)):
        report = json.loads(run(calibration, instance).stdout)
        assert report["calibration"]["method"] == "provided", report
        assert report["guidance"]["status"] == "tcp_goal_ready", report
        np.testing.assert_allclose(report["T_base_camera_at_capture"], base_camera, atol=1e-12)
        np.testing.assert_allclose(report["T_base_object"], base_camera @ object_pose, atol=1e-12)
        np.testing.assert_allclose(report["T_base_tcp_goal"], base_camera @ object_pose @ tool_offset, atol=1e-12)
        assert report["object"]["T_camera_object"] == object_pose.tolist()
    assert report["guidance"]["capture_timestamp_skew_ms"] == 30
    for calibration in (fixed, wrist):
        misaligned = json.loads(run(calibration, {**instance, "robot_timestamp_ns": time + 30_000_001}).stdout)
        assert misaligned["guidance"]["status"] == "capture_time_mismatch", misaligned
        assert "T_base_object" not in misaligned and "T_base_tcp_goal" not in misaligned

    for obj, status in (({"T_object_tcp": tool_offset.tolist()}, "missing_tool_pose_at_capture"),
                        ({**instance, "robot_timestamp_ns": time + 30_000_001}, "capture_time_mismatch"),
                        ({**instance, "min_depth_inlier_score": .8}, "pose_outside_limits")):
        report = json.loads(run(wrist, obj).stdout)
        assert report["guidance"]["status"] == status, report
        assert "T_base_object" not in report and "T_base_tcp_goal" not in report

    report = json.loads(run({**wrist, "accepted": False}, instance).stdout)
    assert report["guidance"]["status"] == "calibration_outside_limits", report
    assert "T_base_object" not in report and "T_base_tcp_goal" not in report

    expected_tcp = capture @ camera @ object_pose @ tool_offset
    validation = {"T_base_tcp_reference": expected_tcp.tolist(), "max_position_error_m": .01,
                  "max_rotation_error_deg": 15.}
    report = json.loads(run(wrist, {**instance, "tcp_validation": validation}).stdout)
    assert report["guidance"]["status"] == "tcp_goal_ready", report
    assert report["guidance"]["tcp_validation"]["accepted"], report
    far_reference = expected_tcp @ pose((0., 0., np.pi / 2), (.02, 0., 0.))
    validation["T_base_tcp_reference"] = far_reference.tolist()
    report = json.loads(run(wrist, {**instance, "tcp_validation": validation}).stdout)
    assert report["guidance"]["status"] == "tcp_reference_mismatch", report
    check = report["guidance"]["tcp_validation"]
    assert not check["accepted"] and "T_base_tcp_goal" not in report, report
    np.testing.assert_allclose([check["position_error_m"], check["rotation_error_deg"]], [.02, 90.], atol=1e-12)
    np.testing.assert_allclose(report["T_base_tcp_candidate"], expected_tcp, atol=1e-12)

    source = json.loads(cached.read_text())
    tcp = np.eye(4)
    tcp[:3, 3] = [.03, .04, .005]
    discrete = np.diag([-1., -1., 1., 1.])
    discrete[0, 3] = 20.  # BOP uses millimeters for symmetry translations.
    expected_shift = 2 * np.hypot(.03 - .01, .04)
    for model_info in ({"symmetries_discrete": [discrete.ravel().tolist()]},
                       {"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [10, 0, 0]}]}):
        cached.write_text(json.dumps({**source, "cad_symmetry": model_info}), encoding="utf-8")
        result = json.loads(run(fixed, {"T_object_tcp": tcp.tolist()}).stdout)
        symmetry = result["guidance"]["cad_symmetry"]
        assert result["guidance"]["status"] == "tcp_goal_ready"
        np.testing.assert_allclose([symmetry["max_tcp_displacement_m"], symmetry["max_tcp_rotation_deg"]],
                                   [expected_shift, 180.], atol=1e-12)
        alternate = np.asarray(symmetry["T_object_tcp_alternative"])
        np.testing.assert_allclose(alternate[:3, 3], [-.01, -.04, .005], atol=1e-12)
        np.testing.assert_allclose(result["T_base_tcp_goal"], camera @ object_pose @ tcp, atol=1e-12)
    cached.write_text(json.dumps(source), encoding="utf-8")

    incomplete = dict(instance)
    del incomplete["robot_timestamp_ns"]
    invalid = run(wrist, incomplete, check=False)
    assert invalid.returncode and "Supply both camera_timestamp_ns and robot_timestamp_ns" in invalid.stderr


def check_pose_consistency(executable, root):
    def make_report(name, offset, rotation=0., capture_id=None, base="cell-a", calibrated=True):
        camera = pose((.41, -.2, offset), (.32, -.26 + offset, .48))
        base_object = pose((0., 0., rotation), (.45 + offset, .1, .74))
        path = root / f"{name}.json"
        report = {"schema_version": 1, "units": "meters", "calibration": {"accepted": calibrated},
                  "recording": {"name": name, "capture_id": capture_id or name, "robot_base": base,
                                "object_instance": "part-1"},
                  "inference": {"method": "foundationpose", "depth_inlier_score": .95},
                  "object": {"T_camera_object": (np.linalg.inv(camera) @ base_object).tolist(),
                             "accepted": True, "model": "part.ply"},
                  "T_base_camera_at_capture": camera.tolist(), "T_base_object": base_object.tolist()}
        path.write_text(json.dumps(report), encoding="utf-8")
        return path.name

    def compare(*reports):
        job = root / "consistency-job.json"
        job.write_text(json.dumps({"schema_version": 1, "units": "meters", "pose_consistency": {
            "reports": reports, "max_position_difference_m": .02, "max_rotation_difference_deg": 15.
        }}), encoding="utf-8")
        result = subprocess.run([executable, "--industrial-job", str(job)], check=True, text=True, capture_output=True)
        report = json.loads(result.stdout)
        assert "T_base_tcp_goal" not in report, report
        return report["pose_consistency"]

    first = make_report("view-1", 0.)
    second = make_report("view-2", .012, np.deg2rad(4.))
    flipped = make_report("flipped", .002, np.deg2rad(120.))
    duplicate = make_report("same-frame-new-result", .004, capture_id="view-2")
    other_base = make_report("other-base", .004, base="cell-b")
    rejected = make_report("rejected-calibration", .007, calibrated=False)
    stale = make_report("stale-matrices", .008)
    stale_file = root / stale
    stale_report = json.loads(stale_file.read_text())
    stale_report["T_base_object"][0][3] += .1
    stale_file.write_text(json.dumps(stale_report), encoding="utf-8")

    agreed = compare(first, second)
    assert agreed["status"] == "consistent" and agreed["agreement_group"] == [0, 1], agreed
    pair, = agreed["pairs"]
    np.testing.assert_allclose([pair["position_difference_m"], pair["rotation_difference_deg"]], [.012, 4.], atol=1e-10)

    mixed = compare(first, flipped, second, duplicate, other_base, rejected, stale, first)
    assert mixed["status"] == "majority_agreement" and mixed["agreement_group"] == [0, 2], mixed
    assert mixed["views"][1]["agreeing_views"] == 0 and len(mixed["pairs"]) == 3, mixed
    assert all(row["status"] == "excluded" for row in mixed["views"][3:]), mixed
    assert "Duplicate capture" in mixed["views"][3]["reason"], mixed
    assert "Robot base" in mixed["views"][4]["reason"], mixed
    assert "Stored object pose" in mixed["views"][6]["reason"], mixed
    assert compare(second, duplicate)["status"] == "insufficient_views"
    assert compare(first, flipped)["status"] == "inconsistent"
    chained = make_report("chained", .024)
    chain = compare(first, second, chained)
    assert chain["status"] == "inconsistent" and not chain["agreement_group"], chain

    # Complementary measured surfaces must fuse using camera trajectories, preserving
    # the robot frame rather than independently snapping every view onto the CAD pose.
    surface = np.array([[0, 0, 0], [.02, 0, 0], [0, .02, 0], [.02, .02, 0]])
    anchor = json.loads((root / first).read_text())
    base_object = np.asarray(anchor["T_base_object"])
    offset = pose((0, 0, 0), (.1, 0, 0))
    for index, filename in enumerate((first, second)):
        report_file = root / filename
        report = json.loads(report_file.read_text())
        base_camera = np.asarray(report["T_base_camera_at_capture"])
        report["T_base_object"] = base_object.tolist()
        report["object"]["T_camera_object"] = (np.linalg.inv(base_camera) @ base_object).tolist()
        report["T_base_tcp_goal"] = (base_object @ offset).tolist()
        report["guidance"] = {"T_object_tcp": offset.tolist()}
        transform = np.linalg.inv(base_camera) @ base_object
        selected = surface[index * 2:index * 2 + 2]
        camera_points = selected @ transform[:3, :3].T + transform[:3, 3]
        report["observation"] = {"frame": "camera", "model": "/fixed/part.ply", "model_scale_m": 1.,
                                 "points_m": camera_points.tolist(), "cad_points_m": surface.tolist()}
        report_file.write_text(json.dumps(report))
        restored = json.loads(subprocess.check_output([executable, "--industrial-job", report_file], text=True))
        assert restored == report
    compare(first, second, flipped)
    job = root / "consistency-job.json"
    completed = json.loads(subprocess.check_output([executable, "--industrial-job", job], text=True))
    fusion = completed["fusion"]
    assert fusion["status"] == "ready" and fusion["used_views"] == 2 and fusion["points"] == 4, fusion
    np.testing.assert_allclose([fusion["best_single_view_coverage"], fusion["cad_sample_coverage"], fusion["coverage_gain"]],
                               [.5, 1., .5], atol=1e-12)
    assert fusion["residual"]["cad_sample_rmse_m"] < 1e-6, fusion
    assert completed["pose_consistency"]["pairs"][0]["tcp_position_difference_m"] < 1e-12, completed
    expected = surface @ base_object[:3, :3].T + base_object[:3, 3]
    for point in fusion["points_m"]:
        assert np.linalg.norm(expected - point, axis=1).min() < 1e-6, fusion
    saved = root / "saved-fusion.json"
    saved.write_text(json.dumps(completed))
    replay = json.loads(subprocess.check_output([executable, "--industrial-job", saved], text=True))
    assert replay == completed
    unavailable = json.loads((root / second).read_text())
    del unavailable["observation"]
    (root / second).write_text(json.dumps(unavailable))
    compare(first, second)
    limited = json.loads(subprocess.check_output([executable, "--industrial-job", job], text=True))
    assert limited["fusion"]["status"] == "insufficient_observations", limited

    # Withhold both the depth and pose of each validation view. A changed validation
    # capture may affect its measured error but must leave the fitted transform identical.
    cad = np.stack(np.meshgrid([-.04, -.01, .025, .07], [-.06, -.015, .02], [-.025, .02, .08]), -1).reshape(-1, 3)
    reference = pose((0, 0, 0), (.45, .1, .74))
    names = [make_report(f"refinement-{i}", offset) for i, offset in enumerate((.002, -.003, .004))]
    for i, name in enumerate(names):
        file = root / name
        report = json.loads(file.read_text())
        base_camera = np.asarray(report["T_base_camera_at_capture"])
        camera_object = np.linalg.inv(base_camera) @ reference
        points = cad @ camera_object[:3, :3].T + camera_object[:3, 3]
        report["observation"] = {"frame": "camera", "model": "/fixed/part.ply", "model_scale_m": 1.,
                                 "points_m": points.tolist(), "cad_points_m": cad.tolist()}
        report["inference"]["inputs"] = {"files": {"depth": {"sha256": f"depth-{i}"}}}
        file.write_text(json.dumps(report))

    def validate(files):
        job.write_text(json.dumps({"schema_version": 1, "units": "meters", "pose_consistency": {
            "reports": files, "fusion": {"check_held_out": True}
        }}))
        return json.loads(subprocess.check_output([executable, "--industrial-job", job], text=True))

    study = validate(names)
    validation = study["held_out_pose_validation"]
    assert validation["measured_folds"] == 3 and "T_base_tcp_goal" not in study
    for fold in validation["folds"]:
        assert len(fold["fit_views"]) == 2 and fold["held_out_view"] not in fold["fit_views"]
        np.testing.assert_allclose(fold["refined"]["T_base_object"], reference, atol=1e-5)
        assert fold["refined"]["held_out"]["cad_sample_rmse_m"] < 1e-6

    changed = root / names[0]
    replacement = json.loads(changed.read_text())
    base_camera = np.asarray(replacement["T_base_camera_at_capture"])
    other_pose = pose((0, 0, .5), (.52, .1, .74))
    replacement["T_base_object"] = other_pose.tolist()
    replacement["object"]["T_camera_object"] = (np.linalg.inv(base_camera) @ other_pose).tolist()
    replacement["observation"]["points_m"] = (np.array(replacement["observation"]["points_m"]) + .015).tolist()
    changed.write_text(json.dumps(replacement))
    new_folds = validate(names)["held_out_pose_validation"]["folds"]
    assert [fold["status"] for fold in new_folds] == ["measured", "fit_views_disagree", "fit_views_disagree"]
    old_fit = validation["folds"][0]["refined"]
    new_fit = new_folds[0]["refined"]
    assert old_fit["T_base_object"] == new_fit["T_base_object"] and old_fit["fitting"] == new_fit["fitting"]
    assert new_fit["held_out"]["cad_sample_rmse_m"] > .01
    replacement["inference"]["inputs"]["files"]["depth"]["sha256"] = "depth-1"
    changed.write_text(json.dumps(replacement))
    duplicate = validate(names)["held_out_pose_validation"]
    assert duplicate["status"] == "insufficient_observations" and duplicate["excluded"][0]["reason"] == "Duplicate depth image"
    assert limited["fusion"]["used_views"] == 1 and "points_m" not in limited["fusion"], limited


def main(executable):
    camera = pose((.12, -.18, .23), (.054, -.022, .08))
    target = pose((-.25, .3, .24), (.3, .1, .8))
    object_pose = pose((.17, .3, -.32), (.03, .05, .65))
    capture = pose((-.1, -.15, .33), (.1, -.19, .45))
    tool_offset = pose((0., np.pi / 2, 0.), (0., 0., .008))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        job = root / "robot.json"
        cad = np.random.default_rng(42).uniform(0, 1, (700, 3)) * [.08, .06, .04]
        observed = (object_pose[:3, :3] @ cad.T).T + object_pose[:3, 3]
        cloud(root / "model.pcd", cad)
        cloud(root / "measured.pcd", observed)
        initial = object_pose.copy()
        initial[:3, 3] += [.0004, .0003, -.0005]
        instance = {"model": "model.pcd", "model_scale_m": 1, "point_cloud": "measured.pcd",
                    "T_camera_object_initial": initial.tolist(), "T_base_tool_at_capture": capture.tolist(),
                    "T_object_tcp": tool_offset.tolist(), "voxel_m": .001}

        def run(calibration, obj=instance, check=True):
            config = {"schema_version": 1, "units": "meters", "calibration": calibration}
            if obj is not None:
                config["object"] = obj
            job.write_text(json.dumps(config), encoding="utf-8")
            return subprocess.run([executable, "--industrial-job", str(job)], check=check, text=True,
                                  capture_output=True)

        for fixed, calibration in calibrations(camera, target):
            report = json.loads(run(calibration).stdout)
            result = report["calibration"]
            assert result["accepted"] and result["held_out"]["samples"] == 2, result
            assert result["validation_scope"] == "fit_and_held_out", result
            motion = result["fitting_motion"]
            assert motion["samples"] == 6, motion
            for energy in (motion["robot_rotation_energy_rad2"], motion["target_rotation_energy_rad2"]):
                assert energy[0] >= energy[1] >= energy[2] >= 0, motion
                assert energy[1] >= motion["second_axis_threshold_rad2"], motion
            np.testing.assert_allclose(result["T_base_camera" if fixed else "T_tool_camera"], camera, atol=1e-6)
            assert report["object"]["accepted"], report["object"]
            expected = (camera if fixed else capture @ camera) @ object_pose
            np.testing.assert_allclose(report["T_base_object"], expected, atol=3e-5)
            np.testing.assert_allclose(report["T_base_tcp_goal"], expected @ tool_offset, atol=3e-5)
            if not fixed:
                deferred = {key: value for key, value in instance.items() if key != "T_base_tool_at_capture"}
                assert "T_base_object" not in json.loads(run(calibration, deferred).stdout)

            fitting = [row for row in calibration["samples"] if not row["held_out"]]
            fit_only = json.loads(run({**calibration, "samples": fitting}, obj=None).stdout)["calibration"]
            assert fit_only["accepted"] and fit_only["validation_scope"] == "fit_only", fit_only
            assert fit_only["held_out"] == {"samples": 0} and fit_only["fitting_motion"] == motion, fit_only
            for axis_step in (0., .16):
                degenerate = []
                for i, row in enumerate(calibration["samples"]):
                    if row["held_out"]:
                        degenerate.append(row)
                        continue
                    translation = np.asarray(row["T_camera_target"])[:3, 3]
                    single_axis = pose((0., 0., i * axis_step), translation).tolist()
                    degenerate.append({**row, "T_camera_target": single_axis})
                invalid = run({**calibration, "samples": degenerate}, obj=None, check=False)
                assert invalid.returncode and "camera-target rotations around at least two independent axes" in invalid.stderr, invalid.stderr
        sample = calibration["samples"][0]
        sample.update(camera_timestamp_ns=100_000_000, robot_timestamp_ns=0)
        invalid = run(calibration, obj=None, check=False)
        assert invalid.returncode and "time tolerance" in invalid.stderr, invalid.stderr
        check_foundationpose_guidance(executable, root, camera, object_pose, capture, tool_offset)
        check_pose_consistency(executable, root)
        check_bop_index(executable, root)
        check_automatic_mask(executable, root)


if __name__ == "__main__":
    main(sys.argv[1])

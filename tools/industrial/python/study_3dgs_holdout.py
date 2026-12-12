"""Prepare an original 3DGS evaluation scene and score its external RGB renders."""

import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from study_data import read_json
from study_neural import digest, evaluate_render
from study_progress import checkpoint
from study_tsdf_holdout import export_asset, open_depth_export


REPOSITORY = "https://github.com/graphdeco-inria/gaussian-splatting"
REVISION = "54c035f7834b564019656c3e3fcc3646292f727d"
RASTERIZER_REVISION = "9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0"
PLAN_TYPE = "Dataset3dgsRenderPlan"
PLAN_FILE = "3dgs-render-plan.json"
SCENE_FOLDER = "heldout-scene"
IMAGES_FOLDER = "3dgs-renders"
RENDER_GRID = "centered_colmap"
MAX_SEED_BYTES = 128 * 1024 * 1024
MAX_PLAN_BYTES = 256 * 1024


def checked_export(manifest_path, expected_hash=None):
    path, root, groups, train_ids, test_ids, transforms_sha256, manifest_sha256 = open_depth_export(manifest_path, expected_hash)
    manifest = read_json(path)
    if digest(path) != manifest_sha256:
        raise ValueError("The neural export manifest changed while opening")
    provenance = manifest.get("format_references", {}).get("gaussian_splatting", {})
    if (manifest.get("colmap_raster_pixel_convention") != "integer_pixel_centers" or
            provenance.get("reader_revision") != REVISION or provenance.get("rasterizer_revision") != RASTERIZER_REVISION):
        raise ValueError("Prepare a fresh neural export with original 3DGS integer pixel centers")
    cameras = []
    for frame, intrinsics, pose, height, width in groups["test"]:
        filename = Path(frame["file_path"]).name
        if (not re.fullmatch(r"[0-9]{6}\.png", filename) or frame["file_path"] != f"images/{filename}" or
                frame["colmap_file_path"] != f"gs_images/{filename}"):
            raise ValueError("Expected canonical 3DGS camera filenames from Dataset lab")
        centered = intrinsics.copy()
        centered[0, 2] = (width - 1) / 2
        centered[1, 2] = (height - 1) / 2
        homography = centered @ np.linalg.inv(intrinsics)
        for key, expected in (("colmap_camera_matrix", centered), ("source_to_colmap_homography", homography)):
            recorded = np.asarray(frame[key], dtype=float)
            if recorded.shape != (3, 3) or not np.allclose(recorded, expected, atol=1e-8, rtol=0):
                raise ValueError("Centered 3DGS calibration differs from the saved camera model")
        row = {"camera_name": filename, "canonical_file": filename, "view": frame["source"],
               "width": width, "height": height, "capture_id": frame["capture_id"]}
        cameras.append((row, centered, pose))
    cameras.sort(key=lambda camera: camera[0]["camera_name"])
    for index, (row, _, _) in enumerate(cameras):
        row["original_render_file"] = f"{index:05d}.png"
    return path, root, manifest, cameras, train_ids, test_ids, transforms_sha256, manifest_sha256


def write_scene(scene, seed, cameras):
    sparse = scene / "sparse/0"
    sparse.mkdir(parents=True)
    pictures = scene / "images"
    pictures.mkdir()
    camera_lines, image_lines = [], []
    for index, (row, intrinsics, pose) in enumerate(cameras, 1):
        filename, width, height = (row[key] for key in ("camera_name", "width", "height"))
        checkpoint(f"Preparing held-out 3DGS camera {index}/{len(cameras)}")
        placeholder = np.zeros((height, width, 3), dtype=np.uint8)
        if not cv2.imwrite(str(pictures / filename), placeholder):
            raise ValueError(f"Could not write the 3DGS placeholder for {filename}")
        # COLMAP camera text puts the first pixel center at .5, unlike the raster array.
        camera_lines.append(f"{index} PINHOLE {width} {height} {intrinsics[0, 0]} {intrinsics[1, 1]} {width / 2} {height / 2}")
        camera_world = np.linalg.inv(pose)
        x, y, z, w = Rotation.from_matrix(camera_world[:3, :3]).as_quat()
        transform = " ".join(map(str, (w, x, y, z, *camera_world[:3, 3])))
        image_lines.extend((f"{index} {transform} {index} {filename}", ""))
    (sparse / "cameras.txt").write_text("\n".join(camera_lines) + "\n", encoding="ascii")
    (sparse / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="ascii")
    shutil.copyfile(seed, sparse / "points3D.ply")


def prepare_3dgs_holdout(options, output):
    path, root, manifest, cameras, train_ids, test_ids, transforms_hash, export_hash = checked_export(options["export_manifest"])
    seed = export_asset(root, "sparse/0/points3D.ply")
    if not 0 < seed.stat().st_size <= MAX_SEED_BYTES or digest(seed) != manifest.get("seed_pointcloud_sha256"):
        raise ValueError("The training-only seed PLY is missing, changed, or exceeds 128 MiB")
    output = Path(output).resolve(strict=True)
    scene = output / SCENE_FOLDER
    plan_path = output / PLAN_FILE
    if scene.exists() or plan_path.exists():
        raise ValueError("Choose a new output folder for the 3DGS render plan")
    command = ["python", "render.py", "--source_path", f"<PLAN_DIRECTORY>/{SCENE_FOLDER}", "--model_path", "<MODEL_DIRECTORY>",
               "--iteration", "<ITERATION>", "--images", "images", "--depths", "", "--resolution", "1", "--skip_test"]
    plan = {
        "type": PLAN_TYPE, "schema_version": 1, "dataset_only": True,
        "source_repository": REPOSITORY, "source_revision": REVISION, "rasterizer_revision": RASTERIZER_REVISION,
        "export_manifest": str(path), "export_manifest_sha256": export_hash, "transforms_sha256": transforms_hash,
        "seed_pointcloud_sha256": manifest["seed_pointcloud_sha256"], "render_grid": RENDER_GRID,
        "scene_directory": SCENE_FOLDER, "training_capture_ids": train_ids, "heldout_capture_ids": test_ids,
        "render_command": command, "expected_renders_directory": "<MODEL_DIRECTORY>/train/ours_<ITERATION>/renders",
        "required_model_cfg": {"eval": False, "train_test_exp": False},
        "scope": "Render a model trained externally on this export's training cameras. The held-out scene uses blank RGB placeholders and the training-only seed PLY.",
        "model_directory_policy": "Use a fresh directory with your trusted cfg_args and trained point-cloud checkpoint. Render there to preserve any earlier renders and leave no stale files in this sequence.",
        "render_order": "Original reader sorts camera names lexically. render.py enumerates the cameras without shuffling.",
        "views": [row for row, _, _ in cameras],
    }
    with TemporaryDirectory(prefix=".3dgs-plan-", dir=output) as temporary:
        stage = Path(temporary)
        write_scene(stage / SCENE_FOLDER, seed, cameras)
        scene_seed = stage / SCENE_FOLDER / "sparse/0/points3D.ply"
        if digest(scene_seed) != plan["seed_pointcloud_sha256"]:
            raise ValueError("The seed PLY changed while preparing the holdout scene")
        plan["scene_files_sha256"] = {file.relative_to(stage / SCENE_FOLDER).as_posix(): digest(file)
                                      for file in sorted((stage / SCENE_FOLDER).rglob("*")) if file.is_file()}
        (stage / PLAN_FILE).write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        checkpoint("Saving 3DGS held-out render plan")
        (stage / SCENE_FOLDER).rename(scene)
        (stage / PLAN_FILE).rename(plan_path)
    metrics = {
        "status": "prepared", "method": "Original 3D Gaussian Splatting held-out render plan",
        "render_plan": PLAN_FILE, "render_plan_sha256": digest(plan_path), "scene_directory": SCENE_FOLDER,
        "evaluation_views": len(cameras), "training_capture_ids": train_ids, "heldout_capture_ids": test_ids,
    }
    for key in ("export_manifest", "export_manifest_sha256", "source_revision", "render_command", "expected_renders_directory", "required_model_cfg"):
        metrics[key] = plan[key]
    metrics["render_command"] = [str(scene) if argument == f"<PLAN_DIRECTORY>/{SCENE_FOLDER}" else argument for argument in command]
    return metrics, np.empty((0, 3)), np.empty((0, 3))


def copy_render(source, destination, width, height):
    """Copy the exact RGB PNG bytes with a size budget and expected image grid."""
    maximum = 4 * width * height + 65536
    checksum = hashlib.sha256()
    with source.open("rb") as incoming:
        header = incoming.read(24)
        if not header.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR") or len(header) != 24:
            raise ValueError("Expected a rendered PNG")
        if struct.unpack(">II", header[16:]) != (width, height):
            raise ValueError("Rendered PNG dimensions differ from the plan. Use --resolution 1 and disable exposure split")
        with destination.open("xb") as saved:
            total = len(header)
            saved.write(header)
            checksum.update(header)
            while (block := incoming.read(1_000_000)):
                total += len(block)
                if total > maximum:
                    raise ValueError("Rendered PNG exceeds the size budget for this image grid")
                checkpoint()
                saved.write(block)
                checksum.update(block)
    return checksum.hexdigest()


def import_3dgs_renders(options, output):
    plan_path = Path(options["render_plan"]).resolve(strict=True)
    with plan_path.open("rb") as stream:
        plan_bytes = stream.read(MAX_PLAN_BYTES + 1)
    if len(plan_bytes) > MAX_PLAN_BYTES:
        raise ValueError("The 3DGS render plan exceeds 256 KiB")
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    if "render_plan_sha256" in options and options["render_plan_sha256"] != plan_hash:
        raise ValueError("The 3DGS render plan file changed after preparation")
    plan = json.loads(plan_bytes)
    if (plan.get("type"), plan.get("schema_version"), plan.get("source_repository"), plan.get("source_revision"),
            plan.get("rasterizer_revision"), plan.get("render_grid")) != (PLAN_TYPE, 1, REPOSITORY, REVISION, RASTERIZER_REVISION, RENDER_GRID):
        raise ValueError("Choose a 3DGS render plan generated by Dataset lab for the pinned source")
    path, root, _, cameras, train_ids, test_ids, transforms_hash, export_hash = checked_export(
        options.get("export_manifest", plan["export_manifest"]), plan["export_manifest_sha256"])
    if (plan["views"] != [row for row, _, _ in cameras] or plan["training_capture_ids"] != train_ids or
            plan["heldout_capture_ids"] != test_ids or plan["transforms_sha256"] != transforms_hash):
        raise ValueError("The 3DGS plan's camera sequence or split differs from the validated export")
    renders = Path(options["render_directory"]).resolve(strict=True)
    if not renders.is_dir() or renders == root or any(renders.is_relative_to(root / folder) for folder in ("images", "gs_images")):
        raise ValueError("Choose the original 3DGS renders directory")
    output = Path(output).resolve(strict=True)
    canonical = output / IMAGES_FOLDER
    if canonical.exists():
        raise ValueError("Choose a new output folder for imported 3DGS renders")
    imported = {}
    with TemporaryDirectory(prefix=".3dgs-import-", dir=output) as temporary:
        stage = Path(temporary) / IMAGES_FOLDER
        stage.mkdir()
        for row, _, _ in cameras:
            checkpoint(f"Importing original 3DGS view {row['view']}")
            source = renders / row["original_render_file"]
            record = {"original_render_file": source.name, "import_status": "missing"}
            if source.is_symlink():
                raise ValueError("Original render files must be regular files in the selected directory")
            if source.exists() and not source.is_file():
                raise ValueError("Original render files must be regular files in the selected directory")
            if source.is_file():
                destination = stage / row["canonical_file"]
                try:
                    checksum = copy_render(source, destination, row["width"], row["height"])
                except ValueError as error:
                    destination.unlink(missing_ok=True)
                    record.update(import_status="invalid", import_reason=str(error))
                else:
                    record.update(import_status="imported", original_render_sha256=checksum)
            imported[row["canonical_file"]] = record
        stage.rename(canonical)
    evaluation, cloud, comparison = evaluate_render({"export_manifest": str(path), "render_directory": str(canonical),
                                                      "render_grid": RENDER_GRID}, output)
    for row in evaluation["views"]:
        status = imported[row["file"]]
        row.update(status)
        if status["import_status"] == "missing":
            row.update(status="missing", reason=f"Missing original 3DGS render {status['original_render_file']}")
        elif status["import_status"] == "invalid":
            row.update(status="failed", reason=status["import_reason"])
    return {
        "status": evaluation["status"], "method": "External 3DGS-format held-out RGB evaluation",
        "evaluation": evaluation, "render_plan": str(plan_path), "render_plan_sha256": plan_hash,
        "export_manifest_sha256": export_hash, "source_revision": REVISION,
        "imported_renders": sum(row["import_status"] == "imported" for row in imported.values()),
        "missing_renders": sum(row["import_status"] == "missing" for row in imported.values()),
        "invalid_renders": sum(row["import_status"] == "invalid" for row in imported.values()),
        "model_type": "externally supplied RGB renders; model training and execution provenance are not verified",
    }, cloud, comparison

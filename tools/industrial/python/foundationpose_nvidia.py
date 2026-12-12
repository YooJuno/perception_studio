"""Configure or run the pinned NVIDIA FoundationPose in a separate CUDA environment."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from foundationpose_inputs import digest, load_inputs

REVISION = "a1b694b83e633c2cb6115b9063d940a687759392"
REPOSITORY = "https://github.com/NVlabs/FoundationPose"
WEIGHTS = ("2023-10-28-18-33-37", "2024-01-11-20-02-45")


def source_info(repository):
    revision = subprocess.check_output(["git", "-C", repository, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Use NVIDIA FoundationPose revision {REVISION}; found {revision}")
    subprocess.run(["git", "-C", repository, "diff", "--quiet", "HEAD", "--"], check=True)
    files = [repository / "weights" / run / name for run in WEIGHTS for name in ("model_best.pth", "config.yml")]
    return {"repository": REPOSITORY, "revision": revision,
            "weights": {str(file.relative_to(repository)): digest(file) for file in files}}


def probe(repository):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA FoundationPose requires a working CUDA GPU in its separate Python environment")
    sys.path.insert(0, str(repository))
    import estimater  # noqa: F401 -- also checks the compiled original extensions
    import nvdiffrast.torch as dr
    dr.RasterizeCudaContext()
    return {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0)}


def configure(args):
    repository = args.repository.resolve(strict=True)
    python = args.python.absolute()
    source = source_info(repository)
    environment = json.loads(subprocess.check_output([
        python, Path(__file__).resolve(), "--probe", repository], text=True))
    directory = args.cache / "foundationpose-nvidia"
    directory.mkdir(parents=True, exist_ok=True)
    config = {"schema_version": 1, "repository": str(repository), "python": str(python),
              "source": source, "environment": environment}
    pending = directory / "RUNTIME.json.pending"
    pending.write_text(json.dumps(config, indent=2) + "\n")
    pending.replace(directory / "RUNTIME.json")
    print(json.dumps(config, indent=2))


def register(config, directory, mask_png=b""):
    started = time.perf_counter()
    runtime = json.loads((directory / "RUNTIME.json").read_text())
    repository = Path(runtime["repository"])
    source = source_info(repository)
    if source != runtime["source"]:
        raise ValueError("NVIDIA weights changed after configuration; configure the runtime again")
    environment = probe(repository)
    import numpy as np
    import torch
    import trimesh
    from scipy.spatial import cKDTree
    from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
    import nvdiffrast.torch as dr

    rgb, depth, mask, camera, inputs = load_inputs(config, mask_png)
    mesh = trimesh.load(config["model"], force="mesh", process=False)
    mesh.apply_scale(float(config["model_scale_m"]))
    torch.manual_seed(0)
    np.random.seed(0)
    with tempfile.TemporaryDirectory(prefix="foundationpose-", dir=directory) as debug:
        estimator = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
            scorer=ScorePredictor(), refiner=PoseRefinePredictor(), debug=0, debug_dir=debug,
            glctx=dr.RasterizeCudaContext())
        torch.cuda.synchronize()
        inference_started = time.perf_counter()
        pose = estimator.register(K=camera, rgb=rgb, depth=depth, ob_mask=mask, iteration=5)
        torch.cuda.synchronize()
        register_ms = (time.perf_counter() - inference_started) * 1000
        pose = np.asarray(pose, dtype=np.float64)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0, 0, 0, 1]) or
                not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-4)):
            raise ValueError("NVIDIA FoundationPose returned an invalid rigid pose")
        # The network's ranking logits are not probabilities. Report a separate geometric
        # inlier fraction in [0,1] for the existing robot-guidance quality gate.
        # Independent seeded area-weighted sampling works with the original trimesh
        # version as well as newer versions without changing global random state.
        random = np.random.default_rng(0)
        faces = random.choice(len(mesh.faces), 40000, p=mesh.area_faces / mesh.area_faces.sum())
        triangles = mesh.triangles[faces]
        u = np.sqrt(random.random((40000, 1)))
        v = random.random((40000, 1))
        surface = (1 - u) * triangles[:, 0] + u * (1 - v) * triangles[:, 1] + u * v * triangles[:, 2]
        surface = surface @ pose[:3, :3].T + pose[:3, 3]
        y, x = np.nonzero(mask & (depth > 0))
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(camera).T
        observed = rays * depth[y, x, None]
        distances, _ = cKDTree(surface).query(observed)
        return {"T_camera_object": pose.tolist(), "method": "foundationpose",
                "backend": "NVIDIA FoundationPose · PyTorch CUDA", "inputs": inputs,
                "provenance": {**source, "environment": environment},
                "network_score": float(estimator.scores[0].item()),
                "depth_inlier_score": float(np.mean(distances <= .005)),
                "depth_inlier_definition": "observed points within 5 mm of 40000 sampled CAD surface points",
                "register_ms": register_ms, "refinement_iterations": 5,
                "elapsed_ms": (time.perf_counter() - started) * 1000}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):
            result = probe(Path(sys.argv[2]))
        print(json.dumps(result))
    elif len(sys.argv) == 2 and not sys.argv[1].startswith("-"):
        from foundationpose_worker import main as serve
        serve(register)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--repository", type=Path, required=True)
        parser.add_argument("--python", type=Path, required=True)
        parser.add_argument("--cache", type=Path, required=True)
        args = parser.parse_args()
        try:
            configure(args)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            parser.exit(1, f"NVIDIA runtime is not ready: {error}\n")


if __name__ == "__main__":
    main()

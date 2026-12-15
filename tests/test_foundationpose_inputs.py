"""Guard the identical pixel-grid input contract used by both pose backends."""

import json
from pathlib import Path
import subprocess
import sys
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from foundationpose_inputs import bop_texture, digest, load_inputs
import foundationpose_nvidia as nvidia


class FoundationPoseInputs(unittest.TestCase):
    def test_cuda_environment_registration_and_failed_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = root / "CUDA environment"
            interpreter = env / "bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.touch(mode=0o755)
            args = SimpleNamespace(repository=root, environment=env, python=None, cache=root)
            config = root / "foundationpose-nvidia/RUNTIME.json"
            with patch.object(nvidia, "source_info", return_value={"revision": nvidia.REVISION}), \
                    patch.object(nvidia.subprocess, "run") as launch:
                launch.return_value = subprocess.CompletedProcess([], 0, 'init\n{"gpu":"test","cuda":"12"}\n', '')
                with patch("builtins.print"):
                    nvidia.configure(args)
                original = config.read_bytes()
                self.assertEqual(json.loads(original)["python"], str(interpreter))
                self.assertEqual(launch.call_args.args[0][0], interpreter)
                for code, output, err in ((1, "", "CUDA initialization failed"), (0, "{}", ""), (0, "", "")):
                    launch.return_value = subprocess.CompletedProcess([], code, output, err)
                    with self.assertRaises(ValueError):
                        nvidia.configure(args)
                    self.assertEqual(config.read_bytes(), original)

    def test_setup_rejects_wrong_source_and_environment_folders(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, "estimater.py"):
                nvidia.source_info(root)
            with self.assertRaisesRegex(ValueError, "environment folder"):
                nvidia.environment_python(root)
            result = subprocess.run([sys.executable, nvidia.__file__, "--repository", root,
                                     "--environment", root, "--cache", root], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("environment folder", result.stderr)
            self.assertFalse((root / "foundationpose-nvidia/RUNTIME.json").exists())

    def test_unconfigured_cuda_worker_returns_a_framed_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            script = Path(__file__).resolve().parents[1] / "tools/industrial/python/foundationpose_nvidia.py"
            request = json.dumps({"mask_png_bytes": 0}).encode()
            result = subprocess.run([sys.executable, script, temporary], input=struct.pack("<I", len(request)) + request,
                                    capture_output=True, check=True, timeout=15)
            size, = struct.unpack("<I", result.stdout[:4])
            self.assertEqual(size, len(result.stdout) - 4)
            self.assertIn("RUNTIME.json", json.loads(result.stdout[4:])["error"])

    def test_bop_texture_missing_and_restored(self):
        with tempfile.TemporaryDirectory() as temporary:
            mesh = Path(temporary) / "obj_000020.ply"
            texture = mesh.with_suffix(".png")
            mesh.write_bytes(b"ply\ncomment TextureFile obj_000020.png\nend_header\n")
            self.assertIsNone(bop_texture(mesh)["sha256"])
            texture.write_bytes(b"texture")
            self.assertEqual(bop_texture(mesh)["sha256"], digest(texture))
            mesh.write_bytes(b"ply\ncomment TextureFile ../obj_000020.png\nend_header\n")
            self.assertIsNone(bop_texture(mesh))

    def test_inputs_and_selected_mask_are_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (8, 6), (10, 20, 30)).save(root / "color.png")
            Image.fromarray(np.full((6, 8), 750, dtype=np.uint16)).save(root / "depth.png")
            Image.new("L", (8, 6), 255).save(root / "mask.png")
            (root / "model.ply").write_text("fixed CAD")
            config = {key: str(root / filename) for key, filename in
                      (("color", "color.png"), ("depth", "depth.png"), ("mask", "mask.png"), ("model", "model.ply"))}
            config.update(camera_matrix=[[100, 0, 4], [0, 100, 3], [0, 0, 1]], depth_scale_m=.001, model_scale_m=.001)
            rgb, depth, mask, camera, provenance = load_inputs(config)
            np.testing.assert_array_equal(rgb[0, 0], [10, 20, 30])
            np.testing.assert_allclose(depth, .75)
            self.assertEqual(mask.sum(), 48)
            self.assertEqual(provenance, load_inputs(config, (root / "mask.png").read_bytes())[-1])
            Image.new("L", (8, 6), 0).save(root / "mask.png")
            with self.assertRaisesRegex(ValueError, "Too few valid"):
                load_inputs(config)
            Image.new("L", (7, 6), 255).save(root / "mask.png")
            with self.assertRaisesRegex(ValueError, "registered RGB-D"):
                load_inputs(config)

    def test_missing_cases_are_counted_as_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            script = Path(__file__).resolve().parents[1] / "tools/industrial/python/benchmark_foundationpose.py"
            executable = Path(__file__).resolve().parents[1] / "build/perception_studio"
            if sys.platform == "darwin" and not executable.is_file():
                executable = executable.parent / "Perception Studio.app/Contents/MacOS/Perception Studio"
            if not executable.is_file():
                self.skipTest("native application has not been built")
            result = subprocess.run([sys.executable, script, executable, root / "missing", root / "result"],
                                    text=True, capture_output=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            report = json.loads((root / "result/summary.json").read_text())
            self.assertEqual(len(report["cases"]), 14)
            self.assertEqual(report["summary"]["foundationpose"]["failed"], 14)
            self.assertEqual(report["summary"]["pcl"]["measured"], 0)


if __name__ == "__main__":
    unittest.main()

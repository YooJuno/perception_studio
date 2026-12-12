"""Guard the identical pixel-grid input contract used by both pose backends."""

import json
from pathlib import Path
import subprocess
import sys
import struct
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/industrial/python"))
from foundationpose_inputs import load_inputs


class FoundationPoseInputs(unittest.TestCase):
    def test_unconfigured_cuda_worker_returns_a_framed_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            script = Path(__file__).resolve().parents[1] / "tools/industrial/python/foundationpose_nvidia.py"
            request = json.dumps({"mask_png_bytes": 0}).encode()
            result = subprocess.run([sys.executable, script, temporary], input=struct.pack("<I", len(request)) + request,
                                    capture_output=True, check=True, timeout=15)
            size, = struct.unpack("<I", result.stdout[:4])
            self.assertEqual(size, len(result.stdout) - 4)
            self.assertIn("RUNTIME.json", json.loads(result.stdout[4:])["error"])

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

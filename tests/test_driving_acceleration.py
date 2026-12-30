import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.driving_acceleration import LiveGPU, live_gpu, shared_yolox
from tools.driving_inference_cache import InferenceCache
from tools.driving_perception import LidarWorker, RecordingLidar, infer_camera_inputs, playback_resources


class LiveAccelerationTest(unittest.TestCase):
    def test_transfusion_offloads_yolox_without_claiming_a_tensorrt_lidar_engine(self):
        with patch("tools.driving_perception.live_gpu") as select, patch("os.cpu_count", return_value=4):
            for model in ("transfusion_yolox_s", "mobius_transfusion"):
                with self.subTest(model=model):
                    gpu, threads = playback_resources(model, "auto", 0, live=True)
                    self.assertIs(gpu, select.return_value)
                    self.assertEqual(threads, 3)
                    with self.assertRaisesRegex(ValueError, "CenterPoint"):
                        playback_resources(model, "tensorrt", 0, live=True)
            self.assertEqual(select.call_count, 2)
            self.assertEqual(playback_resources("transfusion_only", "auto", 0, live=True), (None, 3))
            self.assertEqual(playback_resources("transfusion_yolox_s", "auto", 1, live=False), (None, 1))
            self.assertEqual(select.call_count, 2)

    def test_transfusion_cpu_budget_and_overrides(self):
        with patch("os.cpu_count", return_value=4):
            for threads, expected in ((0, 3), (1, 1), (5, 5)):
                self.assertEqual(playback_resources("transfusion_yolox_s", "cpu", threads, live=True),
                                 (None, expected))
            self.assertEqual(playback_resources("yolox_s", "cpu", 0, live=True), (None, 1))
        with patch("os.cpu_count", return_value=1):
            self.assertEqual(playback_resources("transfusion_only", "auto", 0, live=True), (None, 1))

    def test_only_playback_skips_dummy_scan(self):
        root = Path(__file__).resolve().parents[1] / "modules/lidar/python"
        with patch.object(sys, "path", [str(root), *sys.path]), \
                patch("tools.driving_perception.subprocess.Popen") as launch, \
                patch.object(LidarWorker, "reply", return_value=([], 0, "CPUExecutionProvider")):
            for live in (False, True):
                worker = LidarWorker(root, ("python", "model", True, False), ".", 1, "tiny", live=live)
                self.assertEqual("--skip-warmup" in launch.call_args.args[0], live)
                worker.close()

    def test_live_worker_startup_is_counted_once_and_each_scan_is_inferred(self):
        frame = dict(detector_from_lidar=np.eye(4), dataset="nuscenes", cloud=Path("lidar.bin"))
        with patch("tools.driving_perception.lidar_settings"), \
                patch("tools.driving_perception.lidar_identity", return_value={}), \
                patch("tools.driving_perception.perf_counter", side_effect=[1., 1.25]), \
                patch("tools.driving_perception.LidarWorker") as worker:
            lidar = RecordingLidar(None, None, None, 3, "transfusion", .15, InferenceCache(None), live=True)
            for revision, setup in ((1, 250.), (2, 0.)):
                _, hit = lidar.infer(frame, revision)
                self.assertFalse(hit)
                self.assertEqual(lidar.startup_ms, setup)
                worker.return_value.infer.assert_called_with(frame, revision, None)
            worker.assert_called_once()
            self.assertTrue(worker.call_args.kwargs["live"])
            lidar.close()

    def test_optional_runtime(self):
        with patch.dict(os.environ, PERCEPTION_STUDIO_OPENVINO="0"):
            self.assertIsNone(live_gpu())
        with patch.dict(os.environ, PERCEPTION_STUDIO_OPENVINO="1"):
            with patch.dict(sys.modules, openvino=None):
                self.assertIsNone(live_gpu())
            module = Mock()
            module.Core.return_value.available_devices = ["CPU"]
            with patch.dict(sys.modules, openvino=module):
                self.assertIsNone(live_gpu())

    def test_compiles_once_but_recomputes_every_frame(self):
        gpu = LiveGPU(Mock(), Mock())
        request = Mock()
        request.infer.side_effect = [{"mask": 1}, {"mask": 2}]
        gpu.compile = Mock(return_value=request)
        cpu = Mock()
        session = gpu.session("access_lane", "weights", cpu)
        for value in [1, 2]:
            gpu.used.clear()
            tensor = np.full((1, 3, 384, 640), value, dtype=np.float32)
            self.assertEqual(session.run(["mask"], {"pixels": tensor}), [value])
            self.assertEqual(gpu.used, {"access_lane"})
            self.assertIs(request.infer.call_args.args[0][0], tensor)
            self.assertFalse(request.infer.call_args.kwargs["share_outputs"])
        gpu.compile.assert_called_once_with("weights", "access_lane", tensor.shape)
        cpu.assert_not_called()

    def test_failed_gpu_run_retries_same_frame_and_stays_on_cpu(self):
        gpu = LiveGPU(Mock(), Mock())
        gpu.compile = Mock()
        gpu.compile.return_value.infer.side_effect = RuntimeError("device lost")
        cpu = Mock()
        cpu.return_value.run.side_effect = [["first"], ["second"]]
        session = gpu.session("cone", "weights", cpu)
        with patch("builtins.print"):
            for value in ("first", "second"):
                pixels = {"image": np.zeros(1)}
                self.assertEqual(session.run(["boxes"], pixels), [value])
                self.assertIs(cpu.return_value.run.call_args.args[1], pixels)
        cpu.assert_called_once()
        gpu.compile.return_value.infer.assert_called_once()
        self.assertFalse(gpu.used)

    def test_sign_and_light_outputs_keep_the_cpu_backend(self):
        gpu = LiveGPU(Mock(), Mock())
        for name in ["road", "lamp", "text_v6", "ocr_v6", "ko"]:
            cpu = Mock()
            self.assertIs(gpu.session(name, "weights", cpu), cpu.return_value)
            cpu.assert_called_once()

    def test_camera_gpu_compile_failure_keeps_original_opencv_forward(self):
        gpu = LiveGPU(Mock(), Mock())
        gpu.compile = Mock(side_effect=RuntimeError("unsupported graph"))
        detector = Mock()
        original = detector.net
        original.forward.return_value = np.array([7])

        def predict(blob):
            detector.net.setInput(blob)
            return detector.net.forward()

        detector.predict.side_effect = predict
        infer = shared_yolox(gpu, "weights", detector)
        pixels = np.zeros((1, 3, 4, 4))
        with patch("builtins.print"):
            self.assertIs(infer(pixels), original.forward.return_value)
        self.assertIs(original.setInput.call_args.args[0], pixels)
        self.assertFalse(gpu.used)

    def test_forward_camera_uses_already_decoded_road_pixels(self):
        camera = dict(image="front.jpg", image_size=[4, 3])
        detector = Mock(return_value=["car"])
        pixels = np.zeros((3, 4, 3), dtype=np.uint8)
        result = infer_camera_inputs(camera, InferenceCache(None), {}, detector, None, pixels)
        self.assertIs(detector.call_args.kwargs["image"], pixels)
        self.assertEqual(result.detections, ["car"])
        self.assertFalse(result.cached)

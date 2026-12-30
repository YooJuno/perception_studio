import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.driving_acceleration import LiveGPU, live_gpu, shared_yolox
from tools.driving_inference_cache import InferenceCache
from tools.driving_perception import LidarWorker, RecordingLidar, infer_camera_inputs, lidar_identity, playback_resources


class LiveAccelerationTest(unittest.TestCase):
    def test_live_scan_keeps_sensor_coordinates_and_reflectivity_for_other_consumers(self):
        pose = np.eye(4)
        pose[:3, 3] = [2., -1., 1.5]
        scan = np.array([[1., 4., 0., 173.]], dtype=np.float32)
        scan.flags.writeable = False
        with patch("tools.driving_perception.lidar_settings"), \
                patch("tools.driving_perception.lidar_identity", return_value={}), \
                patch("tools.driving_perception.read_points") as read, \
                patch("tools.driving_perception.LidarWorker") as worker:
            lidar = RecordingLidar(None, None, None, 3, "transfusion", .15, InferenceCache(None), live=True)
            _, hit = lidar.infer(dict(detector_from_lidar=pose), 1, scan=scan)
            self.assertFalse(hit)
            read.assert_not_called()
            aligned, revision = worker.return_value.predict_points.call_args.args
            self.assertEqual(revision, 1)
            np.testing.assert_equal(aligned, [[3., 3., 1.5, 173.]])
            np.testing.assert_equal(scan, [[1., 4., 0., 173.]])
            lidar.close()
            with self.assertRaisesRegex(ValueError, "detection cache"):
                RecordingLidar(None, None, None, 3, "tiny", .15, InferenceCache(Path("cache")), live=True)

    def test_live_loader_verifies_weights_without_extra_cache_key_reads(self):
        root = Path(__file__).resolve().parents[1] / "modules/lidar/python"
        settings = (Path("python"), Path("weights"), True, False)
        with patch.object(sys, "path", [str(root), *sys.path]), \
                patch("tools.driving_perception.file_sha256", return_value="measured") as digest:
            from lidar_detection.models import MODELS
            for model in ("tiny", "transfusion"):
                digest.reset_mock()
                key = lidar_identity(settings, root, 3, model, live=True)
                digest.assert_not_called()
                expected = {k: v for k, _, v in MODELS[model].files if k.endswith(".onnx")}
                self.assertTrue(expected)
                self.assertEqual(key["weights_sha256"], expected)
                key = lidar_identity(settings, root, 3, model)
                self.assertEqual(key["weights_sha256"], dict.fromkeys(expected, "measured"))
                self.assertEqual(digest.call_count, len(expected) + 1)

    def test_offline_sweep_pair_aligns_prior_scan_before_detector_mount(self):
        from tools.fusion_sweeps import PreviousSweep
        previous_pose = np.eye(4)
        previous_pose[0, 3] = -2.
        mount = np.eye(4)
        mount[2, 3] = 1.5
        previous = PreviousSweep(Path(__file__), 50_000_000, previous_pose)
        frame = dict(detector_from_lidar=mount, dataset="nuscenes", cloud=Path("current.bin"))
        inputs = [np.array([[4., 1., 0.]], np.float32), np.array([[5., 2., 0.]], np.float32)]
        with patch("tools.driving_perception.lidar_settings"), \
                patch("tools.driving_perception.lidar_identity", return_value={}), \
                patch("tools.driving_perception.read_points", side_effect=inputs), \
                patch("tools.driving_perception.LidarWorker") as worker:
            lidar = RecordingLidar(None, None, None, 1, "tiny", .15, InferenceCache(None))
            lidar.infer(frame, 1, previous)
            points, _ = worker.return_value.predict_points.call_args.args
            np.testing.assert_array_equal(points, [[4., 1., 1.5], [3., 2., 1.5]])
            self.assertEqual(points.dtype, np.dtype("<f4"))
            lidar.close()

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
                patch("tools.driving_perception.read_points", return_value=np.zeros((1, 4), np.float32)) as read, \
                patch("tools.driving_perception.LidarWorker") as worker:
            lidar = RecordingLidar(None, None, None, 3, "transfusion", .15, InferenceCache(None), live=True)
            for revision, setup in ((1, 250.), (2, 0.)):
                _, hit = lidar.infer(frame, revision)
                self.assertFalse(hit)
                self.assertEqual(lidar.startup_ms, setup)
                read.assert_called_with(frame, True)
                self.assertEqual(worker.return_value.predict_points.call_args.args[1], revision)
            self.assertEqual(read.call_count, 2)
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

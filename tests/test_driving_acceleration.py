import os
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.driving_acceleration import LiveGPU, live_gpu, shared_yolox
from tools.driving_inference_cache import InferenceCache
from tools.driving_perception import infer_camera_inputs


class LiveAccelerationTest(unittest.TestCase):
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

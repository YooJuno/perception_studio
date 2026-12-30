import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools import driving_tensorrt as trt
from tools.benchmark_orin import compare, summarize
from tools.driving_acceleration import live_gpu, shared_yolox
from tools.driving_inference_cache import InferenceCache
from tools.driving_perception import RecordingLidar


def backend(strict=False):
    obj = trt.TensorRTBackend.__new__(trt.TensorRTBackend)
    obj.strict = strict
    obj.engines = {}
    obj.setup = {}
    obj.failed = set()
    obj.used = set()
    return obj


class OrinTests(unittest.TestCase):
    def test_auto_is_optional_and_explicit_acceleration_is_strict(self):
        with patch("tools.driving_acceleration.on_orin", return_value=True), \
                patch("tools.driving_acceleration.TensorRTBackend", side_effect=ImportError("bindings")) as create, \
                patch("builtins.print"):
            self.assertIsNone(live_gpu("cpu"))
            create.assert_not_called()
            self.assertIsNone(live_gpu())
            with self.assertRaisesRegex(RuntimeError, "requested but unavailable"):
                live_gpu("tensorrt")

    def test_dynamic_profile_and_serialized_plan_cache(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, XDG_CACHE_HOME=folder):
            path = Path(folder) / "test.onnx"
            path.write_bytes(b"first")
            module, runtime = Mock(), Mock()
            module.__version__ = "10.3"
            builder = module.Builder.return_value
            config = builder.create_builder_config.return_value
            config.add_optimization_profile.return_value = 0
            setter = builder.create_optimization_profile.return_value.set_shape
            setter.return_value = None
            builder.build_serialized_network.return_value = b"plan"
            bounds = [(1, 3), (16, 3), (40, 3)]

            def load():
                return trt._load_engine(runtime, module, Mock(), path, {"xyz": bounds}, ["orin"])

            with patch("builtins.print"):
                self.assertFalse(load()[1])
                self.assertTrue(load()[1])
                setter.assert_called_once_with("xyz", *bounds)
                config.set_flag.assert_called_once_with(module.BuilderFlag.FP16)
                self.assertEqual(builder.build_serialized_network.call_count, 1)
                path.write_bytes(b"new weights")
                load()
                self.assertEqual(builder.build_serialized_network.call_count, 2)
                runtime.deserialize_cuda_engine.side_effect = [None, Mock()]
                load()
                self.assertEqual(builder.build_serialized_network.call_count, 3)

    def test_shapes_device_buffers_and_cleanup_on_execution_failure(self):
        module = Mock()
        module.nptype.side_effect = lambda dtype: dtype
        cuda = Mock()
        cuda.cudaStreamCreate.return_value = (0, 21)
        cuda.cudaStreamSynchronize.return_value = (0,)
        cuda.cudaMalloc.side_effect = [(0, 10), (0, 11), (0, 12)]
        cuda.cudaFree.return_value = (0,)
        cuda.cudaMemcpyAsync.return_value = (0,)
        engine = Mock(num_io_tensors=2)
        engine.get_tensor_name.side_effect = ["xyz", "heatmap"]
        engine.get_tensor_mode.side_effect = [module.TensorIOMode.INPUT, module.TensorIOMode.OUTPUT]
        engine.get_tensor_dtype.return_value = np.float32
        context = engine.create_execution_context.return_value
        context.infer_shapes.return_value = []
        context.get_tensor_shape.return_value = (1, 5, 2, 2)
        gpu = SimpleNamespace(trt=module, cuda=cuda, runtime=None, logger=None, device=None)
        with patch.object(trt, "_load_engine", return_value=(engine, False)):
            session = trt.Engine(gpu, None, {})
        for n in (4, 80, 8000):
            result = session.run({"xyz": np.zeros((n, 3), np.float32)})
            self.assertEqual(result["heatmap"].shape, (1, 5, 2, 2))
        self.assertEqual(cuda.cudaMalloc.call_count, 3)
        self.assertEqual(context.execute_async_v3.call_count, 3)
        self.assertEqual(cuda.cudaMemcpyAsync.call_count, 6)
        context.execute_async_v3.return_value = False
        with self.assertRaisesRegex(RuntimeError, "execution failed"):
            session.run({"xyz": np.zeros((4, 3), np.float32)})
        self.assertEqual(cuda.cudaStreamSynchronize.call_count, 4)
        session.close()
        session.close()
        self.assertEqual(cuda.cudaFree.call_count, 3)
        cuda.cudaStreamDestroy.assert_called_once_with(21)

    def test_yolox_reuses_preprocessing_and_falls_back_on_same_pixels(self):
        gpu, detector = backend(), Mock()
        original = detector.net
        original.forward.return_value = np.array([1])
        model = Mock()
        model.run.side_effect = [{"output": np.zeros((1, 8400, 85))}, RuntimeError("unavailable")]

        def predict(blob):
            detector.net.setInput(blob)
            return detector.net.forward()

        detector.predict.side_effect = predict
        with patch.object(trt, "Engine", return_value=model):
            infer = shared_yolox(gpu, Path("camera.onnx"), detector)
        pixels = np.zeros((1, 3, 640, 640), np.float32)
        self.assertEqual(infer(pixels).shape, (1, 8400, 85))
        self.assertEqual(gpu.used, {"yolox_s"})
        gpu.used.clear()
        with patch("builtins.print"):
            self.assertIs(infer(pixels), original.forward.return_value)
            self.assertIs(infer(pixels), original.forward.return_value)
        self.assertNotIn("yolox_s", gpu.used)
        self.assertEqual(gpu.failed, {"yolox_s"})
        self.assertEqual(model.run.call_count, 2)
        model.close.assert_called_once()
        self.assertIs(original.setInput.call_args.args[0], pixels)

    def test_fallback_uses_same_aligned_scan_and_never_reads_cached_boxes(self):
        gpu = backend()
        gpu.prepare_lidar = Mock()
        gpu.lidar = Mock(return_value=None)
        frame = dict(detector_from_lidar=np.eye(4), dataset="nuscenes", cloud=Path("scan.bin"))
        frame["detector_from_lidar"][2, 3] = 1.7
        settings = (Path("python"), Path("weights"), True, False)
        with patch("tools.driving_perception.lidar_settings", return_value=settings), \
                patch("tools.driving_perception.lidar_identity", return_value={}), \
                patch("tools.driving_perception.read_points", return_value=np.array([[1., 2., 0.]])) as read, \
                patch("tools.driving_perception.LidarWorker") as worker:
            with self.assertRaisesRegex(ValueError, "without a detection cache"):
                RecordingLidar(None, None, None, 1, "tiny", .15, InferenceCache(Path("cache")), gpu=gpu)
            lidar = RecordingLidar(None, None, None, 1, "tiny", .15, InferenceCache(None), gpu=gpu)
            _, cached = lidar.infer(frame, 3)
            self.assertFalse(cached)
            read.assert_called_once()
            points = worker.return_value.predict_points.call_args.args[0]
            self.assertIs(points, gpu.lidar.call_args.args[0])
            np.testing.assert_allclose(points, [[1., 2., 1.7]])
            lidar.close()

    def test_strict_error_does_not_return_cpu_detections(self):
        gpu = backend(strict=True)
        with patch.object(trt, "Engine", side_effect=RuntimeError("bad model")):
            with self.assertRaisesRegex(RuntimeError, "bad model"):
                gpu.prepare("centerpoint", Path("model"))

    def test_benchmark_requires_uncached_complete_matching_frames(self):
        frame = dict(scene="s", frame="a", frame_index=1, timestamp_ns=1, objects=[], lidar_points=10,
                     live_inference=True, camera_views=2, camera_views_skipped=0, gpu_backend="TensorRT",
                     gpu_models=["centerpoint", "yolox_s"], lidar_provider="TensorRT", gpu_fallback=[],
                     lidar_cached=False, camera_cache_hits=0, processing_ms=100, lidar_ms=70,
                     pipeline_timing=dict(sensor_ms=80, camera_ms=40, fusion_tracking_ms=20))
        first = dict(frame, processing_ms=500, pipeline_timing=dict(frame["pipeline_timing"], lidar_startup_ms=250))
        summary = summarize([first, frame], "tensorrt", 1)
        self.assertEqual(summary["compute_fps"], 10.)
        self.assertEqual(summary["first_frame_ms"], 500)
        self.assertEqual(summary["first_lidar_startup_ms"], 250)
        self.assertEqual(summary["road_wait_ms"]["mean"], 0.)
        for changed in [dict(lidar_cached=True), dict(camera_cache_hits=2), dict(camera_views_skipped=1),
                        dict(lidar_provider="CPUExecutionProvider"), dict(gpu_models=["centerpoint"]),
                        dict(gpu_fallback=["yolox_s"])]:
            with self.assertRaises(ValueError):
                summarize([dict(frame, **changed)], "tensorrt", 0)
        with self.assertRaisesRegex(ValueError, "different sensor frames"):
            compare([frame], [dict(frame, timestamp_ns=2)])
        item = dict(class_name="car", ego_xy=[1., 0.])
        result = compare([dict(frame, objects=[item, item])], [dict(frame, objects=[item])])
        self.assertEqual((result["matched"], result["cpu_only"], result["tensorrt_only"]), (1, 1, 0))
        auto = dict(frame, objects=[item], lidar_provider="CPUExecutionProvider",
                    gpu_backend="OpenVINO", gpu_models=["yolox_s"])
        result = compare([frame], [auto], "auto")
        self.assertEqual(result["auto_only"], 1)
        self.assertNotIn("tensorrt_only", result)
        summary = summarize([auto], "auto", 0)
        self.assertEqual(summary["lidar_frames"], {"CPUExecutionProvider": 1})
        self.assertEqual(summary["camera_batches"], {"OpenVINO": 1})
        with self.assertRaisesRegex(ValueError, "CPU-only"):
            summarize([auto], "cpu", 0)

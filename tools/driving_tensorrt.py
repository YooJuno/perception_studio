"""Optional JetPack 6 / TensorRT 10 execution for live driving inference."""

from contextlib import suppress
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np


def on_orin():
    if platform.system() != "Linux" or platform.machine() not in ("aarch64", "arm64"):
        return False
    try:
        return b"orin" in Path("/proc/device-tree/model").read_bytes().lower()
    except OSError:
        return False


def _cuda(reply):
    status, *values = reply
    if int(status) != 0:
        raise RuntimeError(f"CUDA runtime error {status}")
    return values[0] if values else None


def _build(trt, logger, path, profiles):
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError("TensorRT ONNX parser: " + str(parser.get_error(0)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
    config.set_flag(trt.BuilderFlag.FP16)
    if profiles:
        profile = builder.create_optimization_profile()
        for name, bounds in profiles.items():
            profile.set_shape(name, *bounds)
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("Invalid TensorRT optimization profile")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build {path.name}")
    return bytes(plan)


def _load_engine(runtime, trt, logger, path, profiles, device):
    # A plan belongs to this runtime, device and exact ONNX graph. No sensor
    # data, detections or tracker state are stored here.
    options = [trt.__version__, device, profiles, "fp16-v1"]
    digest = sha256(json.dumps(options, sort_keys=True).encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "perception-studio/tensorrt"
    target = root / (digest.hexdigest() + ".plan")
    if target.is_file():
        with suppress(OSError, RuntimeError):
            engine = runtime.deserialize_cuda_engine(target.read_bytes())
            if engine is not None:
                return engine, True
    print(f"Building TensorRT engine on this device: {path.name}", flush=True)
    plan = _build(trt, logger, path, profiles)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError(f"Cannot load TensorRT engine for {path.name}")
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(plan)
                stream.close()
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    except OSError as error:
        print(f"Cannot cache TensorRT engine: {error}", flush=True)
    return engine, False


class Engine:
    """One execution context and stream per model, reused across frames."""

    def __init__(self, backend, path, profiles):
        trt = backend.trt
        self.cuda = backend.cuda
        self.engine, self.cache_hit = _load_engine(backend.runtime, trt, backend.logger, path, profiles, backend.device)
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot allocate TensorRT execution context")
        self.inputs, self.outputs = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            target = self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
            target[name] = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
        self.buffers = {}
        self.stream = _cuda(self.cuda.cudaStreamCreate())

    def close(self):
        if self.stream is not None:
            self.cuda.cudaStreamSynchronize(self.stream)
            for ptr, _ in self.buffers.values():
                self.cuda.cudaFree(ptr)
            self.buffers.clear()
            self.cuda.cudaStreamDestroy(self.stream)
            self.stream = None

    def _bind(self, name, nbytes):
        ptr, capacity = self.buffers.get(name, (None, 0))
        if nbytes > capacity:
            if ptr is not None:
                _cuda(self.cuda.cudaFree(ptr))
                del self.buffers[name]
            # Round the growing pillar inputs up so small scan variations do
            # not cause a device allocation on every frame.
            capacity = (nbytes + 65535) // 65536 * 65536
            ptr = _cuda(self.cuda.cudaMalloc(capacity))
            self.buffers[name] = ptr, capacity
        if not self.context.set_tensor_address(name, int(ptr)):
            raise RuntimeError(f"Cannot bind {name}")
        return ptr

    def run(self, inputs):
        if inputs.keys() != self.inputs.keys():
            raise ValueError("Unexpected TensorRT input names")
        arrays = {}
        for name, dtype in self.inputs.items():
            value = np.ascontiguousarray(inputs[name], dtype=dtype)
            if not value.size or not self.context.set_input_shape(name, value.shape):
                raise ValueError(f"Invalid shape for {name}: {value.shape}")
            arrays[name] = value
        missing = self.context.infer_shapes()
        if missing:
            raise ValueError(f"Unresolved TensorRT inputs: {missing}")
        results = {}
        for name, dtype in self.outputs.items():
            shape = tuple(self.context.get_tensor_shape(name))
            if not shape or min(shape) <= 0:
                raise ValueError(f"Unresolved TensorRT output: {name}")
            results[name] = np.empty(shape, dtype=dtype)
        addresses = {k: self._bind(k, a.nbytes) for k, a in {**arrays, **results}.items()}
        cuda = self.cuda
        try:
            for key, a in arrays.items():
                _cuda(cuda.cudaMemcpyAsync(addresses[key], a.ctypes.data, a.nbytes,
                                           cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
            if not self.context.execute_async_v3(stream_handle=int(self.stream)):
                raise RuntimeError("TensorRT execution failed")
            for key, a in results.items():
                _cuda(cuda.cudaMemcpyAsync(a.ctypes.data, addresses[key], a.nbytes,
                                           cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        finally:
            # Keep all host buffers alive through the last asynchronous copy.
            _cuda(cuda.cudaStreamSynchronize(self.stream))
        return results


class TensorRTBackend:
    label = "TensorRT"

    def __init__(self, strict):
        import tensorrt as trt
        from cuda import cudart

        if trt.__version__.split(".")[0] != "10":
            raise RuntimeError(f"Expected TensorRT 10, found {trt.__version__}")
        gpu = _cuda(cudart.cudaGetDeviceProperties(_cuda(cudart.cudaGetDevice())))
        self.device = [str(gpu.name), gpu.major, gpu.minor, _cuda(cudart.cudaDriverGetVersion())]
        self.trt, self.cuda, self.strict = trt, cudart, strict
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engines = {}
        self.setup = {}
        self.used = set()
        self.failed = set()

    def close(self):
        for engine in self.engines.values():
            engine.close()
        self.engines.clear()

    def _failed(self, name, error):
        self.failed.add(name)
        if name in self.engines:
            self.engines.pop(name).close()
        if self.strict:
            raise RuntimeError(f"TensorRT {name}: {error}") from error
        print(f"TensorRT {name} unavailable, using original detector: {error}", flush=True)

    def prepare(self, name, path, profiles=None):
        started = perf_counter()
        try:
            engine = Engine(self, path, profiles or {})
            self.engines[name] = engine
            self.setup[name] = dict(prepare_ms=(perf_counter() - started) * 1000., cache_hit=engine.cache_hit)
        except Exception as error:
            self._failed(name, error)

    def session(self, name, path, cpu):
        # Road networks retain their existing CPU sessions.
        if name != "yolox_s":
            return cpu()
        self.prepare(name, path)
        return YoloSession(self, cpu())

    def prepare_lidar(self, folder, native_dir):
        from lidar_detection.adapters import centerpoint as cp
        os.environ.setdefault("LIDAR_VIEWER_NATIVE_DIR", str(native_dir))
        cp.verify_weights(folder, "tiny")
        spec = cp.get_model("tiny")
        limits = (1, min(16000, spec.max_voxels), spec.max_voxels)
        profiles = {"vfe/input_features": [(n, cp.MAX_POINTS, spec.features) for n in limits],
                    "voxel_indices": [(n, 3) for n in limits]}
        self.prepare("centerpoint", folder / cp.FUSED_NAME, profiles)

    def lidar(self, points, threshold):
        from lidar_detection.adapters import centerpoint as cp
        if "centerpoint" not in self.engines:
            return None
        started = perf_counter()
        features, indices, _ = cp.pillarize(points, "tiny")
        if not len(indices):
            return dict(raw=[], point_count=len(points), model_ms=(perf_counter() - started) * 1000., provider="EmptyScan")
        try:
            output = self.engines["centerpoint"].run({"vfe/input_features": features, "voxel_indices": indices})
            if not all(np.isfinite(a).all() for a in output.values()):
                raise ValueError("Non-finite CenterPoint output")
            boxes = cp.decode(output, threshold, "tiny")
        except Exception as error:
            self._failed("centerpoint", error)
            return None
        self.used.add("centerpoint")
        return dict(raw=boxes.tolist(), point_count=len(points), model_ms=(perf_counter() - started) * 1000., provider=self.label)


class YoloSession:
    def __init__(self, backend, cpu):
        self.backend, self.cpu = backend, cpu

    def run(self, outputs, inputs):
        backend = self.backend
        if "yolox_s" in backend.engines:
            try:
                result, = backend.engines["yolox_s"].run(inputs).values()
                if result.shape != (1, 8400, 85) or not np.isfinite(result).all():
                    raise ValueError("Invalid YOLOX-s output")
                backend.used.add("yolox_s")
                return [result]
            except Exception as error:
                backend._failed("yolox_s", error)
        return self.cpu.run(outputs, inputs)

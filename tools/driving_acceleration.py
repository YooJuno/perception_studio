"""Optional live acceleration on Intel GPUs and Jetson Orin."""

import os
from pathlib import Path
import sys
from threading import Lock


if __package__:
    from .driving_tensorrt import TensorRTBackend, on_orin
else:
    from driving_tensorrt import TensorRTBackend, on_orin


def live_gpu(mode="auto"):
    if mode == "cpu":
        return None
    if mode == "tensorrt" or on_orin():
        try:
            return TensorRTBackend(strict=mode == "tensorrt")
        except Exception as error:
            if mode == "tensorrt":
                raise RuntimeError(f"TensorRT requested but unavailable: {error}") from error
            print(f"Jetson acceleration unavailable, using original detectors: {error}", flush=True)
            return None
    if os.environ.get("PERCEPTION_STUDIO_OPENVINO") == "0":
        return None
    try:
        os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
        import openvino as ov
        # A project-local Linux compute runtime can coexist with a system install.
        vendors = Path(sys.prefix) / "opt/intel-opencl/vendors"
        if sys.platform.startswith("linux") and (vendors / "intel.icd").is_file():
            os.environ.setdefault("OCL_ICD_VENDORS", str(vendors))
        core = ov.Core()
        if not any(device.split(".")[0] == "GPU" for device in core.available_devices):
            return None
        base = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
        cache = Path(base or Path.home() / ".cache") / "perception-studio/openvino"
        cache.mkdir(parents=True, exist_ok=True)
        # Only compiled networks go here. Every call still runs on fresh pixels.
        core.set_property({"CACHE_DIR": str(cache)})
        return LiveGPU(ov, core)
    except ImportError:
        return None
    except Exception as error:
        print(f"OpenVINO unavailable, using CPU: {error}", flush=True)
        return None


class LiveGPU:
    label = "OpenVINO"

    def __init__(self, ov, core):
        self.ov = ov
        self.core = core
        self.used = set()

    def session(self, name, path, cpu):
        # Keep D-FINE on its original backend. Near-threshold signs can change
        # membership across runtimes, which also changes the OCR crops.
        if name not in {"lane", "cone", "access_lane", "yolox_s"}:
            return cpu()
        return GPUSession(self, name, path, cpu)

    def compile(self, path, name, shape):
        model = self.core.read_model(path)
        if name == "lane":
            # YOLOP's object head is unused in this pipeline.
            outputs = [model.output(k) for k in ("drive_area_seg", "lane_line_seg")]
            model = self.ov.Model(outputs, model.get_parameters())
        if not model.input().partial_shape.is_static:
            model.reshape(list(shape))
        compiled = self.core.compile_model(model, "GPU", {"INFERENCE_PRECISION_HINT": self.ov.Type.f32})
        return compiled.create_infer_request()


class GPUSession:
    """One single-input model. Retry on CPU with the same input on the first failure."""

    def __init__(self, gpu, name, path, cpu):
        self.gpu = gpu
        self.name = name
        self.path = path
        self.make_cpu = cpu
        self.cpu = None
        self.request = None

    def run(self, outputs, inputs):
        if self.gpu is not None:
            tensor, = inputs.values()
            try:
                if self.request is None:
                    self.request = self.gpu.compile(self.path, self.name, tensor.shape)
                values = self.request.infer([tensor], share_inputs=True, share_outputs=False)
                result = [values[k] for k in outputs]
                self.gpu.used.add(self.name)
                return result
            except Exception as error:
                print(f"OpenVINO {self.name} failed, switching to CPU: {error}", flush=True)
                self.request = self.gpu = None
        if self.cpu is None:
            self.cpu = self.make_cpu()
        return self.cpu.run(outputs, inputs)


class _YoloNet:
    """Use the studio detector's exact letterboxing, decoding and NMS on both devices."""

    def __init__(self, gpu, path, net):
        self.net = net
        self.session = gpu.session("yolox_s", path, lambda: self)

    def setInput(self, blob):
        self.blob = blob

    def forward(self):
        return self.session.run([0], {"images": self.blob})[0]

    def run(self, outputs, inputs):
        self.net.setInput(inputs["images"])
        return [self.net.forward()]


def shared_yolox(gpu, path, detector):
    # Several camera tasks can overlap. setInput + forward must remain atomic.
    detector.net = _YoloNet(gpu, path, detector.net)
    lock = Lock()

    def predict(image):
        with lock:
            return detector.predict(image)

    return predict

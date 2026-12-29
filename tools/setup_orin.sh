#!/usr/bin/env bash
# Prepare the live driving runtime on the Jetson itself. No root access required.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -m) != aarch64 || ! -r /proc/device-tree/model ]] || ! grep -aiq orin /proc/device-tree/model; then
    echo "Run this setup on the Jetson Orin board." >&2
    exit 1
fi
if [[ ! -f modules/lidar/tools/setup_detector.py || ! -f modules/vision/python/studio_models.py ]]; then
    echo "Initialize the lidar and vision submodules first." >&2
    exit 1
fi
/usr/bin/python3 - <<'PY'
import sys
import tensorrt as trt
if sys.version_info[:2] != (3, 10) or trt.__version__.split(".")[0] != "10":
    raise SystemExit("Use JetPack 6.2 with Python 3.10 and TensorRT 10.")
print("TensorRT", trt.__version__)
PY
runtime="$PWD/build-orin/runtime"
if [[ ! -f "$runtime/pyvenv.cfg" ]]; then
    /usr/bin/python3 -m venv --system-site-packages "$runtime"
fi
python="$runtime/bin/python"
"$python" -m pip install -r tools/requirements/jetson-orin.txt
"$python" - <<'PY'
import sys
from tools.driving_acceleration import live_gpu
gpu = live_gpu("tensorrt")
print("CUDA device", gpu.device)
gpu.close()
sys.path.insert(0, "modules/vision/python")
import studio_models
studio_models.install_model("yolox_s")
PY
"$python" modules/lidar/tools/setup_detector.py --model tiny --runtime-python "$python"
"$python" - <<'PY'
from pathlib import Path
import sys
from tools.driving_acceleration import live_gpu
from tools.driving_perception import camera_detector, lidar_settings
sys.path.insert(0, "modules/lidar/tools")
from setup_detector import directories

root = Path("modules/lidar/python").resolve()
config, _ = directories()
_, weights, _, _ = lidar_settings(config / "detector.cfg", root, "tiny")
gpu = live_gpu("tensorrt")
try:
    gpu.prepare_lidar(weights, Path("build-orin/ui").resolve())
    camera_detector("yolox_s", gpu=gpu)
    for name, info in gpu.setup.items():
        state = "loaded" if info["cache_hit"] else "built"
        print(f"{name} {state} in {info['prepare_ms'] / 1000:.1f} s")
finally:
    gpu.close()
PY
echo "Ready. Use $python tools/benchmark_orin.py --help to measure a recording."

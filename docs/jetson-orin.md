# Jetson Orin Nano

**Scene → Analysis**에서 **Camera**는 **YOLOX-s**, **LiDAR**는 **CenterPoint tiny**, **Fusion**은 **Standard** 또는 **Mobius temporal**을 고르고 **Run models during playback**을 켠다. Orin 보드에서는 YOLOX-s와 CenterPoint tiny의 신경망을 TensorRT 10으로 실행한다. FP16을 허용하되 레이어마다 실제 연산 정밀도는 TensorRT가 결정한다. 점군 전처리, 박스 디코딩, 도로 인식, 퓨전과 추적은 기존 CPU 경로를 유지한다.

**TransFusion**을 선택하면 YOLOX-s만 TensorRT를 사용한다. TransFusion은 설정된 ONNX Runtime에서 실행한다. **Inference details**의 LiDAR 항목에서 실제 사용한 CPU 또는 CUDA를 확인한다.

## 보드 준비

[JetPack 6.2.1](https://docs.nvidia.com/jetson/jetpack/6.2.1/release-notes/index.html)의 CUDA 12.6, TensorRT 10.3과 Ubuntu 시스템 Python 3.10을 대상으로 한다. 보드에서 `/usr/bin/python3 -c "import tensorrt"`가 실행되어야 한다. Python venv와 Git 서브모듈이 필요하다.

저장소 루트에서 아래 명령을 실행한다. 설치 도구는 `build-orin/runtime`에 Python 환경을 만들고 GPU를 확인한 뒤 YOLOX-s와 CenterPoint tiny의 엔진을 미리 생성한다. LiDAR 스튜디오와 공유하는 사용자 설정 `lidar_viewer/detector.cfg`에 이 환경과 가중치 경로가 등록된다. 다른 LiDAR 모델도 같은 Python 환경을 사용하므로 이 폴더를 지우면 런타임을 다시 설정해야 한다.

```bash
git submodule update --init modules/lidar modules/vision
bash tools/setup_orin.sh
```

## 같은 녹화로 비교

GUI 빌드 없이 실행할 수 있다. 녹화의 `frames.jsonl`과 이 파일에서 참조하는 카메라·LiDAR 파일이 보드에서 열려야 한다. 아래 예시는 AV2 녹화를 사용한다.

```bash
scene=02678d04-cc9f-3148-9f95-1ba66347dff9
recording="$HOME/.local/share/perception-studio/datasets/argoverse2/recordings/$scene/frames.jsonl"
build-orin/runtime/bin/python tools/benchmark_orin.py "$recording" \
  --scene "$scene" --mode compare --warmup 3 --frames 20 \
  --output "build-orin/results/$(date +%Y%m%d-%H%M%S)"
```

- **compare**는 TensorRT와 CPU 순으로 같은 장면의 같은 프레임을 새로 추론한다. `--start`는 장면 안에서 0부터 센다. 준비 프레임도 추적 이력에 들어간다. 현재 LiDAR 시각보다 늦은 영상과 정답은 추론에 사용하지 않는다.
- **compare-auto**는 자동 가속과 CPU 전용 실행을 비교한다. `--pipeline`은 CenterPoint의 경우 `yolox_s` 또는 `mobius_temporal`(기본값), TransFusion의 경우 `transfusion_yolox_s` 또는 `mobius_transfusion`을 사용한다. 양쪽 모두 LiDAR 스레드 3개를 요청하고 CPU 카메라 작업은 최대 3개를 병렬 처리한다. 자동 실행도 CPU만 사용할 수 있어 `camera_batches`와 `lidar_frames`에서 실제 장치를 확인한다. 자동 실행에만 대응된 박스 수는 `auto_only`에 기록한다.
- **tensorrt**와 **cpu**는 한 경로만 측정한다. TensorRT 전용 측정은 엔진 오류, CPU 대체 실행, 누락된 영상, 검출 캐시 사용 시 중단한다. **auto**는 Scene처럼 사용 가능한 장치를 선택하며 실행 도중 실패한 모델은 동일한 입력으로 기존 경로에서 다시 처리한다.
- **benchmark.json**에 준비 구간 이후 처리 FPS, 단계별 평균·중앙값·95백분위 지연, 사용 장치와 엔진 준비 시간이 기록된다. 설치 시 보드 전용 엔진을 만들며, 캐시가 없으면 첫 실행에서 다시 생성한다. 이후에는 모델, 실행 환경, 입력 프로필이 같은 경우에만 `~/.cache/perception-studio/tensorrt`에서 재사용한다. 이 캐시에 센서 결과는 저장하지 않는다.
- **processing_ms**는 프레임 처리 시간이다. 카메라와 LiDAR가 병렬로 실행되므로 두 시간을 더하면 안 된다. GUI 렌더링과 파일 저장은 처리 FPS에서 제외된다. 도로 인식은 `--road-models`로 모델 폴더를 지정해야 포함된다. 이때 모든 프레임에 현재 시점의 전방 영상과 새 도로 추론 결과가 필요하다.
- **first_frame_ms**는 준비 구간을 제외하기 전 첫 프레임 처리 시간이다. 이 중 ONNX 검출기 시작 시간은 `first_lidar_startup_ms`로 확인한다. 전체 프로세스 시간에는 프레임 처리 전 초기화와 파일 저장도 포함된다.
- **box_agreement**는 두 경로의 출력 중 같은 클래스이며 수평 중심 간 거리가 2m 이내인 박스를 일대일로 대응시킨다. `cpu_only`와 `tensorrt_only`는 두 출력이 다른 건수다. 정확도는 정답이 있는 전체 녹화를 따로 평가해야 한다.

## Scene에서 확인

[데스크톱 빌드 의존성](workbench-guide.md#새-컴퓨터에서-빌드와-cuda-확인)을 준비한 뒤 같은 Python을 지정한다. 메모리가 부족하면 병렬 빌드 수를 1로 줄인다.

```bash
cmake -S . -B build-orin/ui -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/build-orin/runtime/bin/python"
cmake --build build-orin/ui --target perception_studio --parallel 2
./build-orin/ui/perception_studio
```

**View → Sensor details**를 켜고 **Analysis**에서 프레임별 GPU 모델과 LiDAR 실행 장치, 처리 시간을 확인한다. **TensorRT fallback**이 보이면 표시된 모델이 기존 검출기로 전환된 상태다. 오프라인 분석과 저장 결과 비교는 기존 실행 경로를 유지한다.

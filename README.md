# Möbius

주행 녹화에서 **카메라와 LiDAR를 융합해 3D 객체를 검출하고**, 놓치거나 잘못 검출한 물체를 같은 프레임에서 검수하는 데스크톱 앱입니다. nuScenes, Argoverse 2, KITTI 등 공개 주행 데이터를 재생하고, 승인한 3D 라벨을 학습 데이터로 내보낼 수 있습니다.

## 검출과 검수

| 작업 | 앱에서 열기 |
| --- | --- |
| 카메라·LiDAR 재생과 프레임별 추론 | **Scene** |
| 같은 프레임의 모델 비교와 라벨 수정 | **Analysis → Models / Labels** |
| 오검출·미검출·ID 변경과 센서 장애 시험 | **Analysis → Failures / Compare** |
| 카메라와 LiDAR 보정 | **Scene → Calibrate** |
| 녹화 전체의 모델 성능 평가 | **Analysis → Evaluation** |
| 점군 표시, ROI, 지면 분할, 검출 및 클러스터 | **Scene → LiDAR** |
| LiDAR·IMU 매핑 | **Scene → Map** |

**Ctrl+K**로 명령을 검색하고 **Ctrl+B**로 사이드바를 접거나 펼칩니다.

nuScenes Mini 10개 씬의 404프레임에서 YOLOX-s 카메라 검출로 CenterPoint의 약한 3D 후보를 확인했습니다. 정답과 대응한 검출은 **2,882 → 3,574건**, 오검출은 **441 → 485건**이었습니다. 같은 클래스의 수평 중심 거리 2 m 기준으로 비교했습니다. [장면별 결과](docs/experiments/nuscenes-camera-lidar-recovery.json)

보행자 검출은 같은 81프레임에서 CenterPoint, Autoware TransFusion, 카메라·LiDAR 융합을 비교했습니다. 거리·반사점 수·가시성별 성능과 복원 및 오검출 프레임을 확인할 수 있습니다. [비교 결과와 재현 방법](docs/pedestrian-detection.md)

## 시작하기

[시스템 빌드 의존성](docs/workbench-guide.md#새-컴퓨터에서-빌드와-cuda-확인)을 설치한 뒤 실행합니다.

```sh
git clone --recurse-submodules https://github.com/YooJuno/perception_studio.git
cd perception_studio
python3 -m venv .venv
.venv/bin/python -m pip install -r modules/vision/requirements.txt \
  ijson Pillow scipy shapely matplotlib safetensors evo==1.38.3
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --target perception_studio --parallel 4
./build/perception_studio
```

**Datasets**에서 카메라, LiDAR, 카메라 + LiDAR 중 하나를 고릅니다. 저장된 데이터는 클릭하면 **Scene**에서 열립니다. 공개 데이터는 **Download and open**, 로컬 파일과 폴더는 **Import…**를 사용합니다. [사용법과 설치](docs/workbench-guide.md#빌드)

## 문서

- [기능별 사용법과 실험 재현](docs/workbench-guide.md)
- [카메라·LiDAR 융합과 추적 실험](docs/fusion-replay.md)
- [Jetson Orin Nano 설치와 추론 성능 비교](docs/jetson-orin.md)
- [차선·신호등·표지판 검수](docs/road-review.md)
- [산업용 3D 비전과 데이터셋 실험](docs/DATASET_LAB.md)
- [개발 로드맵](docs/ROADMAP.md)

[MIT License](LICENSE)

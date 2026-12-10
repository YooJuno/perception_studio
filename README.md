# Perception Studio

카메라와 LiDAR의 데이터 준비, 인식, 매핑을 한 앱에서 수행하는 자율주행 인식 연구 도구.

[개발 로드맵과 현재 상태](docs/ROADMAP.md)

- **Vision**의 영상 인식, 스테레오, 서라운드 뷰, 카메라 궤적, RGB-D 지도, 3D 결과 검토
- **LiDAR**의 점군 재생, 지면 분리, 객체 검출·추적, ROI, LiDAR/IMU 매핑
- **멀티센서 라벨 파이프라인**의 동기화 녹화 준비, LiDAR teacher 추론, 각 카메라 영상의 라벨 후보 생성

두 작업 공간은 하나의 실행 파일에서 상단 메뉴로 전환한다. **Open prepared session…**에서 준비한 주행의 `frames.jsonl`을 고르고 프레임을 선택하면, Vision과 LiDAR를 오갈 때 해당 프레임의 전방 영상과 스캔이 각각 열린다. **Choose session frame…**에서 다른 프레임으로 이동할 수 있다. 지도와 편집 결과는 전환 전에 내보낸다. 기존 설치 앱의 사용자 설정 경로를 공유한다. Vision 소스 빌드의 캐시를 쓰려면 `VISION_STUDIO_STATE_DIR`로 기존 소스 폴더를 지정한다.

## 빌드

```sh
git clone --recurse-submodules https://github.com/YooJuno/perception_studio.git
cd perception_studio
python3 -m venv .venv
.venv/bin/python -m pip install -r modules/vision/requirements.txt ijson Pillow
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --target perception_studio --parallel
ctest --test-dir build -R '^(perception_|vision_runtime|lidar_runtime)' --output-on-failure
```

macOS에서 GLFW, GLEW, nlohmann-json, PCL, Boost, Eigen, Ceres, TBB, libarchive, SQLite와 OpenSSL을 설치한다. CMake가 keg-only 패키지를 찾지 못하면 아래 경로를 configure에 추가한다.

```sh
-DCMAKE_PREFIX_PATH="$(brew --prefix libarchive);$(brew --prefix hdf5);$(brew --prefix)" \
-DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"
```

macOS에서는 `open "build/Perception Studio.app"`으로 실행한다. Ubuntu·Windows는 각 모듈의 [LiDAR 빌드 안내](https://github.com/YooJuno/lidar_studio/blob/dev/docs/guide.md)와 [Vision 빌드 안내](https://github.com/YooJuno/vision_studio/blob/main/docs/building.md)의 시스템 의존성을 참고한다. 이 통합 리비전은 macOS arm64에서 빌드했다.

## 녹화와 teacher 라벨 후보

| 데이터셋 | 연결 범위 |
| --- | --- |
| [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) | 공식 **synced + rectified** 드라이브. 최대 4개 카메라와 Velodyne을 연속 프레임으로 가져온다. 여러 주행 폴더를 한 번에 선택하거나 원하는 구간만 내려받을 수 있다. |
| [nuScenes](https://www.nuscenes.org/data-format) | mini, trainval, test에서 여러 씬을 선택. LiDAR와 6개 카메라 키프레임, 센서별 보정과 ego pose를 사용한다. 1000개 씬은 약 20초씩이며 씬 경계를 보존한다. 공식 배포를 내려받아 로컬 경로를 지정한다. |

macOS에서는 아래처럼 앱의 실행 파일을 지정한다. 그 외 플랫폼에서는 빌드 디렉터리의 `perception_studio` 또는 `perception_studio.exe`를 사용한다.

```sh
app="$PWD/build/Perception Studio.app/Contents/MacOS/Perception Studio"
python=.venv/bin/python
data=tools/perception_data.py

"$python" "$data" fetch-kitti 2011_09_26_drive_0005 --frames 16 \
  --output "$HOME/Datasets/kitti"
"$python" "$data" kitti "$HOME/Datasets/kitti/2011_09_26/2011_09_26_drive_0005_sync" \
  --lidar-height 1.73 --output "$HOME/Datasets/kitti-prepared"

# nuScenes는 압축을 푼 공식 데이터 루트와 씬을 지정한다.
"$python" "$data" nuscenes "$HOME/Datasets/nuScenes" --version v1.0-mini \
  --scene scene-0103 --scene scene-0916 --output "$HOME/Datasets/nuscenes-prepared"
```

KITTI 다운로드는 `--start`, `--frames`, `--max-mb`로 조절한다. 추가 구간은 같은 데이터 경로를 사용한다. 준비와 추론에는 새 출력 경로를 사용한다. LiDAR 작업 공간에서 teacher 모델을 설치한 뒤 아래 순서로 실행한다. 투영 이미지의 JPG를 Vision에서 열고, `scene.json`으로 해당 프레임의 3D 박스를 확인할 수 있다.

도심 주행은 `2011_09_26_drive_0005`, 주거 도로의 연속 주행은 `2011_09_30_drive_0027`을 사용할 수 있다. 예를 들어 0027의 처음 620프레임을 받으려면 `--frames 620 --max-mb 4000`을 지정한다. KITTI의 [전체 주행 목록](https://www.cvlibs.net/datasets/kitti/raw_data.php)에서도 다른 환경을 선택할 수 있다.

```sh
prepared="$HOME/Datasets/kitti-prepared"
run="$HOME/Datasets/kitti-centerpoint"
labels="$HOME/Datasets/kitti-label-review"

"$app" lidar --benchmark-backend --manifest "$prepared/scans.tsv" --output "$run" --detector tiny
"$python" "$data" project "$prepared" "$run" --model tiny --output "$labels" --previews

# 한 프레임 폴더를 골라 Vision에서 투영 이미지와 3D 장면을 연다.
"$app" vision --input /path/to/frame-folder --scene /path/to/frame-folder/scene.json
```

출력에는 센서 원점 기준 3D 박스와 카메라별 2D 후보, 모델 ID, 원본 시각, 시각 차이와 보정이 포함된다. 설정한 시각 범위 밖의 카메라는 건너뛴다. 후보는 **unreviewed** 상태로 저장한다. 박스 투영은 이미지 밖으로 나가는 부분을 잘라내며, 가려진 물체 판정은 별도로 필요하다.

KITTI 투영에 `--compensate-ego-motion`을 추가하면 OXTS pose로 LiDAR와 카메라의 기록 시각 사이 센서 이동을 보정한다. 해당 시각을 감싸는 pose가 없거나 샘플 간격이 `--max-pose-gap-ms`를 넘으면 해당 영상을 건너뛴다. nuScenes는 기록에 포함된 센서별 촬영 시각의 pose를 사용한다.

**Open prepared session…**에서 `frames.jsonl`을 열고 프레임을 선택한다. **Open LiDAR scene**을 누르면 선택한 씬 전체를 Scans에서 재생하고 Mapping에 사용할 수 있다. Vision으로 전환하면 LiDAR에서 보고 있던 프레임의 카메라 영상을 연다. 실행 파일에서 같은 씬을 바로 열려면 `"$app" lidar --session "$prepared" --session-frame 57 --session-scene`처럼 실행한다.

준비된 세션에서 **Open candidate labels folder…**로 위 `project` 출력 폴더를 선택하면 Vision의 **Mapping**에서 같은 프레임의 3D 박스를 연다. 촬영 시각이 일치하는 투영 미리보기가 있으면 **Camera Viewer**에서 영상 위의 후보를 볼 수 있다.

## 외부 연구 모델과 비교

Vision의 3D 작업 공간에서 연구 모델의 결과를 검토할 수 있게, 준비된 nuScenes의 **sample token**으로 모델 결과와 원본 프레임을 매칭한다.

| 작업 | 입력과 적용 방식 |
| --- | --- |
| 멀티뷰 3D 검출 | BEVFormer 계열의 nuScenes 검출 결과 JSON. 월드 좌표 박스를 LiDAR 좌표로 변환해 확인. [공식 결과 형식](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md#results-format) |
| BEV 벡터 지도 | MapTRv2의 `nuscmap_results.json`. 차선 구분선·경계·횡단보도 폴리라인을 표시. [MapTRv2](https://github.com/hustvl/MapTR/tree/maptrv2) · [CVPR 2026 공간 검색 기반 확장](https://github.com/SpatialRetrievalAD/Online-Mapping) |
| 3D occupancy | Occ3D-nuScenes XYZ 정수 voxel `.npy`. 카메라 관측 영역에 한해 per-class IoU와 mIoU를 계산. 화면 표시용 데이터만 성기게 추림. [Occ3D 사양](https://github.com/Tsinghua-MARS-Lab/Occ3D) |
| E2E Planning | KITTI OXTS 또는 nuScenes ego pose에서 기록된 미래 경로를 추출. 등속·모방학습 기준선과 외부 E2E·VLA 궤적의 ADE/FDE 비교. Alpamayo 2 Edge의 `output.safetensors` 가져오기. [UniDriveVLA](https://github.com/xiaomi-research/UniDriveVLA) · [Alpamayo 2 Edge](https://github.com/NVlabs/alpamayo2-edge) |

```sh
research=tools/research_results.py
recording="$HOME/Datasets/nuscenes-prepared"

"$python" "$research" detection "$recording" results_nusc.json \
  --sample SAMPLE_TOKEN --model BEVFormer --output detector-scene.json
"$python" "$research" map "$recording" nuscmap_results.json \
  --sample SAMPLE_TOKEN --model MapTRv2 --output map-scene.json
"$python" "$research" occupancy "$recording" prediction.npy --ground-truth labels.npz \
  --sample SAMPLE_TOKEN --model occupancy-model --output occupancy-scene.json
"$app" vision --scene /path/to/detector-scene.json

"$python" "$research" trajectories "$recording" --steps 6 --interval-ms 500 --output targets.jsonl
"$python" "$research" trajectory-metrics targets.jsonl
"$python" "$research" trajectory-metrics targets.jsonl --predictions outputs.jsonl --model UniDriveVLA
```

예측 궤적 JSONL에는 각 target의 `scene`, `frame`, `timestamp_ns`, `timestamp_domain`, `frame_id`, `units`, `future_offset_ns`와 모델의 `predicted_xy`를 넣는다. 좌표 단위는 미터이며 해당 프레임의 차량 전방·왼쪽이 각각 X·Y 양의 방향이다. 입력 씬 경계와 긴 샘플 공백을 넘는 궤적은 제외한다. 등속 기준선은 직전 위치가 없는 첫 시점에서 정지 궤적을 사용한다.

CPU로 실행할 수 있는 [멀티카메라 모방학습 기준선](tools/imitate.py)도 있다. 각 카메라의 저해상도 밝기 특징에서 전체 미래 경로를 회귀한다. 주행 씬을 통째로 나눠 학습·평가하며, 학습과 평가에 같은 씬을 넣으면 실행을 중단한다.

```sh
"$python" tools/imitate.py fit /path/to/train-recording /path/to/train-targets.jsonl \
  --output camera-ridge.npz
"$python" tools/imitate.py predict /path/to/test-recording /path/to/test-targets.jsonl \
  --checkpoint camera-ridge.npz --output outputs.jsonl
```

`fit`에 `--joint-epochs 200`을 추가하면 카메라마다 공유하는 작은 인코더와 궤적 예측 헤드를 함께 학습한다. `--velocity-residual`을 추가하면 이전 두 위치로 계산한 등속 궤적을 기준으로 보정값을 학습한다. 평가 도구는 같은 프레임의 모델별 오차와 등속 대비 회귀가 큰 프레임을 씬과 속도 구간별로 기록한다.

```sh
"$python" tools/planner_diagnostics.py /path/to/test-targets.jsonl \
  --predictions direct=outputs.jsonl --predictions residual=outputs-residual.jsonl \
  --output planner-comparison.json
```

Alpamayo 2 Edge에서 추론한 결과는 `safetensors`를 설치한 뒤 가져온다. 매칭 파일 JSONL에 `scene`, `frame`, `timestamp_ns`, `timestamp_domain`, `output`을 한 줄씩 기록한다. `output`은 해당 t0의 공식 `output.safetensors` 경로다. `--step-ms`에는 사용한 모델의 예측 간격을 지정한다. 다중 후보의 `--trajectory-set`과 `--sample`은 평가 전에 정한다.

```sh
"$python" -m pip install safetensors
"$python" "$research" alpamayo targets.jsonl vla-manifest.jsonl \
  --step-ms 100 --output vla-predictions.jsonl
"$python" "$research" trajectory-metrics targets.jsonl \
  --predictions vla-predictions.jsonl --model Alpamayo2-Edge
```

외부 연구 모델의 추론·학습은 각 공식 환경에서 실행하고 결과를 가져온다. 이 앱에서 직접 실행하는 학습 모델은 기존 Vision·LiDAR 모듈이 제공하는 모델이며, CenterPoint를 이용한 카메라 라벨 후보 생성을 실제 KITTI에서 확인했다. ADE/FDE는 기록 기반 오프라인 궤적 오차다.

## NAVSIM v2 평가

NAVSIM v2의 두 단계 평가에 모델 예측을 연결한다. 앱과 분리된 Python 3.9 환경에서 고정된 서브모듈의 의존성을 설치하고, 같은 환경에서 metric cache를 생성한다. `warmup_two_stage`로 시작하고 같은 형식을 `navhard_two_stage`에 사용할 수 있다. [공식 설치와 데이터](https://github.com/autonomousvision/navsim/blob/main/docs/install.md) · [평가용 캐시 준비](https://github.com/autonomousvision/navsim/blob/main/docs/submission.md#run-warmup-score-locally)

```sh
git submodule update --init modules/navsim
python tools/navsim_evaluation.py --split warmup_two_stage tokens

export OPENSCENE_DATA_ROOT=/path/to/dataset
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
cache=/path/to/metric_cache
python modules/navsim/navsim/planning/script/run_metric_caching.py \
  train_test_split=warmup_two_stage worker=sequential metric_cache_path="$cache" \
  synthetic_scenes_path="$OPENSCENE_DATA_ROOT/warmup_two_stage/synthetic_scene_pickles"
python tools/navsim_evaluation.py constant-velocity "$OPENSCENE_DATA_ROOT" --output warmup-cv
python tools/navsim_evaluation.py validate warmup-cv/first.jsonl warmup-cv/second.jsonl
python tools/navsim_evaluation.py score warmup-cv/first.jsonl warmup-cv/second.jsonl \
  --metric-cache "$cache" --output warmup-scores
python tools/navsim_evaluation.py smoke-tracking
```

공식 등속 기준선과 캐시에는 `navsim_logs/test`의 OpenScene 메타데이터, `warmup_two_stage/synthetic_scene_pickles`, nuPlan 지도가 필요하다. 모델을 비교할 때는 같은 단계의 모델 예측 JSONL 두 개를 `score`에 넘긴다.

`constant-turn-rate`는 현재 속도와 과거 ego pose의 회전율로 원호 궤적을 만드는 비교 기준선이다. 위의 `constant-velocity` 명령을 `constant-turn-rate`로 바꾸어 새 출력 경로에 예측을 저장한 뒤 같은 캐시로 평가한다.

`python tools/navsim_evaluation.py compare reference.csv candidate.csv --output comparison.json`은 두 평가 CSV의 시나리오 집합을 대조하고, 단계별로 개선·악화된 토큰과 가장 큰 점수 차이를 저장한다.

학습된 공식 agent는 `predict`로 실행한다. EgoStatusMLP는 차량 상태와 주행 명령, Latent TransFuser는 전방 카메라 세 대와 차량 상태, TransFuser는 카메라와 LiDAR를 사용한다. 신뢰하는 각 모델의 체크포인트를 지정한다. [NAVSIM 모델 구현](https://github.com/autonomousvision/navsim/blob/main/docs/agents.md#baselines) · [공식 체크포인트](https://huggingface.co/autonomousvision/navsim_baselines)

```sh
python tools/navsim_evaluation.py predict "$OPENSCENE_DATA_ROOT" \
  --agent latent-transfuser --checkpoint /path/to/ltf_seed_0.ckpt --output warmup-ltf
python tools/navsim_evaluation.py score warmup-ltf/first.jsonl warmup-ltf/second.jsonl \
  --metric-cache "$cache" --output warmup-ltf-scores
```

원본 영상은 `sensor_blobs/test`, 합성 영상은 `warmup_two_stage/sensor_blobs`에서 읽는다. 한 단계만 추론할 때는 `--stage first` 또는 `--stage second`를 사용한다. 종합 점수에는 두 단계의 결과가 필요하다. [OpenScene 다운로드](https://github.com/OpenDriveLab/OpenScene/blob/main/docs/getting_started.md#download-data)

`python tools/navsim_cameras.py "$OPENSCENE_DATA_ROOT"`는 지정한 split의 원본 전방 영상 누락 개수와 아카이브 번호를 출력한다. `--fetch`를 추가하면 필요한 아카이브를 스트리밍하고 해당 영상만 `sensor_blobs/test`에 저장한다. LiDAR 데이터가 필요한 TransFuser에는 공식 test LiDAR 파일도 필요하다. [OpenScene test 데이터](https://huggingface.co/datasets/OpenDriveLab/OpenScene/tree/main/openscene-v1.1)

각 JSONL에는 해당 단계의 모든 토큰을 한 번씩 넣는다. 필드는 `token`, `frame_id` (`navsim_rear_axle`), `units` (`meters_radians`), `future_offset_ns`, `predicted_xyh`다. `predicted_xyh`는 현재 rear axle 기준 전방 X·왼쪽 Y·heading이며, 궤적은 4초 이상에 걸쳐 최대 0.5초 간격으로 입력한다. 현재 위치는 어댑터가 원점으로 넣고, 미래 위치는 공식 형식에 맞춰 0.5초 간격으로 변환한다.

`score`는 공식 metric cache의 원래 절대 경로에서 원본 평가기를 실행한다. 출력은 공식 CSV와 EPDMS·단계별 점수·하위 토큰을 담은 `summary.json`이다. `smoke-tracking`은 합성 경로로 원본 추종 제어기를 확인하는 명령이다. [NAVSIM v2 지표](https://github.com/autonomousvision/navsim/blob/main/docs/metrics.md)

평가 후 점수가 크게 떨어진 장면은 같은 토큰의 카메라 영상, BEV 지도와 두 모델의 궤적을 한 장으로 비교할 수 있다. `--token`을 추가하면 특정 장면을 고른다.

```sh
"$python" tools/navsim_review.py "$OPENSCENE_DATA_ROOT" --maps "$NUPLAN_MAPS_ROOT" --stage first \
  --baseline baseline/first.jsonl --candidate learned/first.jsonl \
  --baseline-scores baseline/scores.csv --candidate-scores learned/scores.csv \
  --selection regressions --count 3 --output navsim-review
```

각 장면의 `metrics.json`에는 공식 하위 점수가 있다. `front.png`와 `scene.json`을 Vision에서 열어 원본 영상과 두 모델의 궤적을 확인할 수 있다. 원본 주행의 기록 궤적은 `reference.json`으로 저장한다.

## 주행 세션 품질과 재처리

준비된 기록의 센서 파일, 타임스탬프, 보정, ego pose를 세션별 SHA-256으로 기록한다. `--versions`에는 `mapping_profile`, `detector_model`, `tracking_profile`, `label_profile` 버전을, `--artifact SCENE/KIND=PATH`에는 검출 결과·검토된 라벨·기준 지도의 경로를 추가할 수 있다. 인벤토리에는 프레임 수, 기간, 카메라별 시각 차이 P95와 허용치 초과 수, 최대 LiDAR 프레임 공백이 포함된다.

```sh
sessions=tools/session_runs.py
"$python" "$sessions" snapshot "$prepared" --output before.json
# 보정, pose 또는 모델 버전을 바꾼 뒤 새 인벤토리를 남긴다.
"$python" "$sessions" snapshot "$prepared" --output after.json
"$python" "$sessions" changed before.json after.json \
  --recording "$prepared" --stage camera_labels --subset affected
"$python" "$sessions" tracks "$prepared" "$run/tracks.tsv" --output tracklets.jsonl
```

`changed`는 필요한 단계와 해당 씬만 돌려준다. 카메라 내부 보정만 바꾸면 카메라 라벨과 학습 export가 재처리 대상이 된다. 모델을 바꾸면 검출·추적과 downstream 라벨이 포함된다. `tracks`는 정합된 LiDAR pose가 있는 기록에서 확인된 궤적을 월드 좌표로 변환하고, 관측 위치와 관측 누락을 채운 예측 위치를 구분한다.

KITTI에서는 `tracks --align-scan-time`으로 스캔 시각의 ego pose를 보간할 수 있다. 이를 뒷받침하는 pose가 없는 관측은 건너뛰고 개수를 출력한다. 내보낸 관측에 원본 박스 크기와 방향이 있으면 LiDAR 좌표의 박스도 함께 저장한다.

## 움직이는 객체를 제외한 점군

스캔 시각에 맞춘 트랙과 KITTI 또는 nuScenes 녹화를 사용해 배경 스캔을 만든다. 여러 시각의 관측 위치가 같은 방향으로 움직이는 구간을 찾아 해당 객체의 3D 박스 내부 점만 제외한다. 정차한 물체와 움직임 근거가 부족한 구간은 보존한다.

```sh
"$python" tools/session_runs.py tracks "$prepared" "$run/tracks.tsv" \
  --align-scan-time --output tracklets.jsonl
"$python" tools/static_scene.py "$prepared" tracklets.jsonl --output /tmp/static-drive
"$app" lidar --session /tmp/static-drive --session-scene
```

`motion.jsonl`에서 관측마다 추정 속도와 상태를 확인한다. 출력 세션에는 같은 프레임 ID, 영상, 보정과 시각이 유지되므로 원본과 지도 결과를 비교할 수 있다.

## LiDAR 오도메트리 정량 평가

준비한 주행을 앱 실행 파일로 열어 ICP, GICP, NDT에서 같은 스캔을 처리한다. 각 결과의 `trajectory.csv`에는 스캔 번호와 타임스탬프가 포함된다. `--first`와 `--last`로 선택한 씬 안에서 1부터 시작하는 스캔 구간을 지정할 수 있다.

준비된 기록의 LiDAR 기준 pose와 추정 결과를 스캔 시각으로 매칭한다. 여러 방식이 모두 추정한 프레임으로 강체 정렬 APE와 5m 구간의 이동·회전 RPE를 계산하고, 각 방식의 등록 성공 프레임과 상태 수를 함께 저장한다. [evo 평가 지표](https://github.com/MichaelGrupp/evo/wiki/Metrics)

```sh
"$python" -m pip install evo==1.38.3
"$app" lidar --map-session "$prepared" --output /tmp/odometry-maps \
  --method ICP --method GICP
"$python" tools/mapping_evaluation.py "$prepared" \
  --trajectory ICP=/tmp/odometry-maps/Mapping-ICP-1/trajectory.csv \
  --trajectory GICP=/tmp/odometry-maps/Mapping-GICP-1/trajectory.csv \
  --evo-bin "$PWD/.venv/bin" --output odometry-comparison
```

스캔 시각이 없는 내보내기에는 `--associate-by-frame`을 사용한다. 이 모드에서는 준비된 기록과 Mapping 입력의 원본 프레임 순서가 같아야 한다. `--scene`은 여러 주행이 한 기록에 들어 있을 때 사용한다.

각 방식의 `*-frames.csv`에서 정합 상태, 점군 중첩률, inlier RMSE, 처리 시간과 기준 pose 대비 위치 오차를 확인할 수 있다. 준비된 세션에서 **Open odometry report…**로 `summary.json`을 열면 방식별로 위치 오차가 큰 프레임 5개를 확인하고 해당 스캔이나 카메라 영상으로 이동할 수 있다.

## 재방문 후보 찾기

InLiER v1.2.1의 원본 실행기로 준비된 녹화에서 재방문 후보를 찾는다. 입력에는 LiDAR 원본 스캔과 앱 Mapping에서 얻은 시각 있는 오도메트리를 사용한다. 출력에는 후보의 양쪽 프레임, 시각, 점수와 query LiDAR 좌표를 anchor LiDAR 좌표로 옮기는 6DoF 변환을 담는다. [InLiER](https://github.com/LTU-RAI/InLiER/tree/v1.2.1)

```sh
git submodule update --init modules/inlier
python3 -m venv .venv-inlier
.venv-inlier/bin/python -m pip install cmake==3.29.6 scikit-build-core pybind11
PATH="$PWD/.venv-inlier/bin:$PATH" .venv-inlier/bin/python -m pip install \
  --no-build-isolation --config-settings cmake.define.CMAKE_DISABLE_FIND_PACKAGE_nanoflann=TRUE \
  ./modules/inlier tqdm

"$python" tools/loop_closures.py "$prepared" \
  --trajectory /tmp/odometry-maps/Mapping-GICP-1/trajectory.csv \
  --inlier .venv-inlier/bin/inlier --threshold .35 --output /tmp/loop-closures
```

한 녹화에서 최근 구간을 제외할 때는 `--exclusion-seconds`를 사용한다. 별도 녹화를 기준으로 검색하려면 `--prior-recording`과 `--prior-trajectory`를 함께 지정한다. PCD 입력에는 InLiER 환경의 Open3D가 필요하다. `closures.jsonl`은 후보 검토와 정합에 사용할 수 있다.

스캔 시각의 기준 pose가 있는 같은 녹화에서는 `"$python" tools/loop_validation.py /tmp/loop-closures/closures.jsonl --output loop-review.json`으로 후보를 점검한다. 두 위치의 기준 거리와 6DoF 변환의 이동·회전 오차를 저장한다. 기준 좌표가 서로 다르거나 두 스캔 중 하나의 정확한 기준 pose를 구할 수 없으면 비교 불가로 표시한다.

앱의 작업 공간 메뉴에서 **Open loop review…**로 `loop-review.json`을 열면 기준 스캔과 변환된 재방문 스캔을 한 화면에 겹쳐 볼 수 있다. 색상별 스캔을 켜고 끄면서 주변 구조를 비교한다.

MIT 라이선스. 원본 [Vision Studio](https://github.com/YooJuno/vision_studio)와 [LiDAR Studio](https://github.com/YooJuno/lidar_studio)는 커밋을 고정한 서브모듈로 가져온다. 모델과 데이터는 각 제공자의 조건을 따른다.

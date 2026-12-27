# Camera–LiDAR pedestrian detection

## Scene에서 재생 추론

**Analysis → Fusion + RF-DETR pedestrian masks**는 현재 카메라와 LiDAR에 마지막 220 ms 이내의 LiDAR 스캔을 더해 보행자를 검출하고 추적한다. 같은 모델 설정으로 세 녹화를 캐시 없이 재추론했다. 자차 30m 이내에서 수평 중심 거리 2m로 매칭했고, 아래 표는 현재 센서 관측으로 갱신한 박스의 집계다.

| nuScenes 녹화 | 반사점 1–3개 보행자 직접 검출 | 전체 미검출 | 전체 오검출 | ID 변경 |
| --- | ---: | ---: | ---: | ---: |
| `scene-0061` · 39프레임 | 0 → 6 / 221 | 604 → 548 | 24 → 24 | 5 → 3 |
| `scene-0103` · 40프레임 | 2 → 5 / 105 | 504 → 458 | 20 → 20 | 12 → 9 |
| `scene-1094` · 40프레임 · 야간 | 0 → 7 / 138 | 593 → 519 | 50 → 59 | 16 → 21 |

위 비교의 두 모델은 YOLOX-s·CenterPoint 가중치와 기본 추적기를 공유한다. **Labels & checks → Detection failures → Pedestrian comparison**에서 같은 프레임의 두 결과와 공식 라벨을 대조한다. **Measured only**를 켜면 표와 같은 방식으로 집계한 사례를 연다. `scene-0061`의 20번째 프레임에서 반사점 2개인 보행자를 확인했다. [Scene에서 실행하고 비교하는 방법](workbench-guide.md)

**Sensor details**를 켜고 마스크로 복원한 객체를 선택하면 현재 LiDAR 반사점 수와 이전 스캔에서 보탠 반사점 수를 확인할 수 있다.

야간 씬에서 새로 집계된 직접 관측 오검출 9건 중 4건은 평가 대상 클래스에 없는 개인형 이동수단 주석과 중심 거리 0.44m 이내였다. 가까운 미채점 주석은 **Unscored**로 표시하고 오검출 집계에 포함한다.

Boreas의 별도 녹화 50프레임에 같은 모델과 시각 제한을 적용했다. 직접 관측 기준 미검출은 416→412건, 오검출은 418→420건, ID 변경은 39→36건이었다. 현재 시각까지 도착한 보정 영상은 24프레임에 있었다. 공식 3D 박스 내부의 현재 LiDAR 반사점을 직접 세었으며, 이 구간에는 반사점이 1–3개인 보행자 관측이 없었다. 추가로 직접 검출한 보행자 네 건의 반사점은 87–363개였다.

### 배경 평면 검사

카메라 한 대에서 복원한 박스에 현재 LiDAR 반사점이 4개 이하일 때, 자차 자세로 정렬한 현재와 직전 스캔을 확인한다. 후보 안팎으로 이어지는 넓은 수직 평면에 반사점이 집중되면 해당 마스크 후보를 제외한다. 같은 센서 추론 결과와 추적 설정으로 융합을 다시 실행해 비교했다.

| 녹화 | 프레임 | 미검출 | 오검출 | ID 변경 | 반사점 1–3개 직접 검출 |
| --- | ---: | ---: | ---: | ---: | ---: |
| nuScenes `scene-1094` · 야간 | 40 | 519 | 59 → 56 | 20 | 7 / 138 |
| nuScenes `scene-0103` | 40 | 458 | 20 | 9 | 6 / 105 |
| nuScenes `scene-0061` | 39 | 548 | 24 | 3 | 6 / 221 |
| nuScenes `scene-0757` | 41 | 117 | 55 | 5 | 1 / 17 |
| Boreas | 50 | 412 | 420 | 36 | 해당 관측 없음 |

`scene-1094`를 검사 조건 개발에 사용했다. 다른 네 녹화에서도 같은 조건으로 재생했다. 단일 수치는 적용 전후가 같았다는 뜻이다.

### 보행자 추적

운동 기반 매칭 비용 차이가 0.20 이내인 보행자 후보에 현재 카메라 박스에서 가져온 HSV 히스토그램을 사용한다. 센서 추론 결과를 고정하고 모비우스 추적기만 바꿔 nuScenes 네 녹화 160프레임을 비교했다. 야간 `scene-1094`에서 직접 관측 ID 변경은 21→20건이었고, `scene-0103`에서 반사점 1–3개 보행자 직접 검출은 5→6건이었다. 네 녹화 모두 전체 미검출과 오검출 건수는 같았다.

### 보정 상태

카메라와 LiDAR가 각각 검출한 차량의 중심 방향을 최근 다섯 스캔에서 비교한다. 여러 카메라에 같은 방향의 차이가 이어지면 Scene의 카메라에 **Check camera alignment**가 표시된다. **Sensor details**에서 카메라별 수평·수직 편차와 비교에 사용한 차량 쌍 수를 본다. 편차는 보정, 시간차, 검출 박스 오차를 함께 반영한다.

RF-DETR 모드에서는 현재 프레임과 최근 스캔의 차량 쌍에서 한 카메라의 수평 편차가 반복되면 해당 카메라를 표시한다. `scene-0103`의 전방 카메라에만 +2°를 넣었을 때 14–15번째 프레임에서 전방 카메라의 편차를 감지했다. 차량 쌍이 충분하지 않으면 카메라별 판단을 보류한다.

**Labels & checks → Compare and test → Sensor fault A/B**에서 같은 녹화로 정상, 카메라 누락, yaw 오차를 비교한다. 두 녹화 모두 10–15번째 프레임의 전체 카메라에 같은 조건을 적용했다. yaw 오차는 +2°였으며, 현재 센서 관측으로 갱신한 박스를 채점했다.

| 녹화 | 조건 | 미검출 | 오검출 | ID 변경 |
| --- | --- | ---: | ---: | ---: |
| nuScenes `scene-0103` · 40프레임 | 정상 / 누락 / yaw | 458 / 482 / 474 | 20 / 20 / 26 | 9 / 8 / 10 |
| Boreas · 50프레임 | 정상 / 누락 / yaw | 412 / 415 / 414 | 420 / 417 / 418 | 36 / 37 / 37 |

**Open saved findings**에서 사례를 선택하면 같은 Scene에 각 조건의 박스와 공식 라벨이 표시된다. Boreas에서는 카메라가 현재 시각까지 도착한 프레임이 24개였고, 장애 구간에는 4개였다.

**Sensor details**를 켜면 Analysis에서 센서 처리와 융합·추적에 걸린 시간이 각각 표시된다. 카메라 배치는 LiDAR 추론과 겹쳐 진행될 수 있다.

## 오프라인 검출 실험

카메라 모델을 바꿨을 때의 효과와 LiDAR 검증에서 얻은 효과를 따로 비교한 오프라인 3D 검출 실험이다. 모든 방법에 같은 nuScenes 키프레임, 보정, CenterPoint tiny 출력을 사용했다. 추적 전 검출을 채점했다.

| 방법 | 입력과 처리 |
| --- | --- |
| **YOLOX-s + CenterPoint** | 기존 Adaptive fusion의 검출 단계. 카메라 박스와 현재 LiDAR 스캔으로 3D 후보를 보완한다. |
| **RF-DETR 박스 교체** | 보행자의 2D 박스를 RF-DETR Seg Nano에서 가져온다. 기존 융합 점수와 희소점 복구 조건을 유지한다. |
| **RF-DETR 마스크 + LiDAR 검증** | 기준선의 강한 검출을 유지하면서 RF-DETR 마스크, 현재 스캔의 반사점과 광선으로 추가 후보를 확인한다. 작게 보이는 약한 CenterPoint 후보는 프레임당 최대 두 곳을 확대해 검사한다. |

RF-DETR의 COCO 사전학습 가중치를 사용했다. 모비우스는 마스크 내부의 반사점으로 거리와 3D 박스의 근거를 확인하고, 실제 반사점보다 박스를 통과하는 광선이 많으면 후보를 제외한다. 같은 물체의 후보는 3D 거리와 공유한 LiDAR 점으로 정리한다. [RF-DETR 논문](https://arxiv.org/abs/2511.09554) · [고정한 ONNX 내보내기](https://huggingface.co/10sai-studio/rf-detr-seg-nano-onnx/tree/c1519ade55213bfb35c8d3bf265430d247e0e341)

## nuScenes Mini-val

두 씬의 81키프레임에서 자차 30 m 이내 보행자 주석 936건을 대상으로 했다. 같은 프레임에서 수평 중심 거리 1 m 이내의 박스를 일대일 매칭했다.

| 방법 | 정검출 | 미검출 | 오검출 | 재현율 |
| --- | ---: | ---: | ---: | ---: |
| YOLOX-s + CenterPoint | 490 | 446 | 50 | 52.35% |
| RF-DETR 박스 교체 | 509 | 427 | 57 | 54.38% |
| RF-DETR 마스크 + LiDAR 검증 | 512 | 424 | 53 | 54.70% |

`scene-0103`으로 융합 조건을 개발했다. 별도로 확인한 `scene-0916`에서 마스크 검증 방식은 기준선 대비 정검출 180→198건, 오검출 8→8건이었다. 박스 교체 방식은 같은 씬에서 정검출 193건, 오검출 6건이었다. 전체 두 씬에서 확대를 끄면 정검출 511건, 오검출 53건으로 집계됐다. 확대가 추가로 복원한 `scene-0103`의 33번째 프레임은 후방 카메라 마스크와 LiDAR 반사점 4개가 일치했고, 수평 중심 오차는 0.24 m였다. [거리별 지표와 복원·오검출 사례](experiments/rfdetr-pedestrian-mini-val.json)

Intel N150에서 6개 카메라를 순서대로 읽고 RF-DETR CPU 추론을 실행해 캐시에 기록하는 데 키프레임당 중앙값 4.25초가 걸렸다. 같은 프레임의 센서 추론 결과를 재사용한 융합 비교 시간은 JSON에 별도로 기록했다.

## LiDAR 후보가 없는 보행자

1. 카메라 마스크에 들어오는 LiDAR 점을 깊이별로 나누고 각 후보에 지면 기준 3D 박스를 맞춘다. 깊이 후보를 따로 평가하는 방식은 [AutoExpert 3D §3](https://arxiv.org/abs/2506.02914)을 참고했다.
2. 현재 스캔에서 반사점을 하나 이상 찾는다. 최대 220 ms 이내의 직전 스캔 3개에 자차 자세와 국소 표면 이동을 보정한다. 서로 다른 스캔 3개 이상에서 같은 표면을 확인할 때 누적점을 사용한다.
3. 박스의 영상 재투영과 현재 스캔의 반사·통과 광선을 확인한다. 비슷한 점수의 후보가 서로 다른 깊이에 있거나 CenterPoint 원시 후보와 겹치면 보류한다.
4. Mini-train의 `scene-0061` 39프레임에서 마스크 기준선의 오검출 예산 15건을 유지하는 임계값 `0.66`을 골랐다. 정검출은 169→172건이었다. 같은 임계값을 Mini-val 두 씬에 적용했다. 앞선 마스크 실험에서는 `scene-0103`을 개발에 사용했으며, 이번 깊이 후보의 임계값을 고를 때는 두 검증 씬을 모두 제외했다.

| 같은 81프레임, 30 m 이내, 중심 거리 1 m | 정검출 | 오검출 | 재현율 |
| --- | ---: | ---: | ---: |
| CenterPoint Tiny · LiDAR | 172 | 7 | 18.38% |
| Autoware TransFusion · LiDAR | 159 | 15 | 16.99% |
| RF-DETR 마스크 + LiDAR | 512 | 53 | 54.70% |
| RF-DETR 마스크 + LiDAR + 깊이 후보 | 516 | 58 | 55.13% |

두 LiDAR 단독 모델의 출력 임계값은 각각 `0.35`와 `0.25`다. Autoware TransFusion은 TIER IV 학습 가중치를 사용하는 LiDAR 전용 배포판이다. 표는 고정 임계값의 녹화 재생 결과이며 학습 데이터 차이와 품질·속도 차이가 함께 반영된다. [Autoware 체크포인트](https://huggingface.co/AutowareFoundation/lidar_transfusion)

깊이 후보가 추가로 검출한 4건은 모두 CenterPoint 원시 후보가 정답 위치에서 매칭되지 않은 경우였다. 동시에 오검출이 5건 늘어 깊이 후보는 실험 옵션으로 뒀다. LiDAR 반사점이 1–3개인 160건은 두 방식 모두 10건을 검출했다. `scene-0103`의 17번째 키프레임에서는 현재 반사점 3개와 이전 스캔의 반사점을 합친 16개로 보행자를 복원했다. 수평 중심 오차는 0.30 m였다. [개발·검증 지표와 실패 프레임](experiments/pedestrian-depth-mini.json)

## 결과 열기

[고정한 ONNX 파일](https://huggingface.co/10sai-studio/rf-detr-seg-nano-onnx/blob/c1519ade55213bfb35c8d3bf265430d247e0e341/rfdetr-seg-nano.onnx)을 내려받는다. 스크립트에서 파일 크기와 SHA-256을 확인한다. 준비한 nuScenes Mini-val의 `frames.jsonl`을 지정한다.

```sh
.venv/bin/python -m pip install onnxruntime==1.23.2
recording=/path/to/frames.jsonl
weights=/path/to/rfdetr-seg-nano.onnx
output=./pedestrian-detection-results
.venv/bin/python tools/benchmark_pedestrian_detection.py "$recording" \
  --scene scene-0103 --scene scene-0916 --weights "$weights" --crop-limit 2 \
  --python-root ./modules/lidar/python --native-dir ./build \
  --detector-config "$HOME/.config/lidar_viewer/detector.cfg" \
  --inference-cache "$HOME/.local/share/perception-studio/driving-inference" --output "$output"

.venv/bin/python tools/fusion_comparison.py "$recording" \
  --scene scene-0103 --scene scene-0916 --score .35 \
  --submission "$output/yolox_fusion.json" \
  --submission "$output/rfdetr_mask_lidar.json" \
  --output ./pedestrian-detection-review
```

앱의 **Camera + LiDAR → Open results…**에서 비교 폴더의 `report.json`을 열고 **Report summary → pedestrian**에서 미검출과 오검출을 확인한다. 뷰어의 중심 거리 기준은 2 m다. 위 표의 1 m 지표는 벤치마크의 `benchmark.json`에 저장된다.

다른 오픈소스 검출기의 표준 nuScenes 결과 JSON도 같은 화면에서 두 개씩 비교할 수 있다. `--submission`에 해당 결과를 지정한다. 결과에는 같은 녹화의 샘플 토큰이 있어야 한다. [TransFusion·BEVFormer 등 외부 모델 연결](workbench-guide.md#외부-연구-모델과-비교)

깊이 후보를 재현하려면 위 벤치마크 명령에 `--depth-hypotheses --depth-sweeps 3`을 추가한다. 먼저 Mini-train의 `scene-0061`만 실행하고, Mini-val을 실행할 때 `--depth-calibration /path/to/development/benchmark.json`을 지정한다. `.venv/bin/python modules/lidar/tools/setup_detector.py --model transfusion`으로 TransFusion을 설치한 뒤 Mini-val 명령에 `--include-transfusion`을 추가하면 두 LiDAR 모델도 함께 평가한다.

출력의 `depth-review.json`과 `lidar-review.json`을 **Camera + LiDAR → Open results…**에서 열면 표와 같은 30 m 범위와 1 m 매칭 기준으로 프레임을 검수할 수 있다. `lidar-review.json`은 두 LiDAR 모델을 실행했을 때 생성된다.

## 전경 가림과 희소점 검증

앞선 실험에서 추가된 오검출 5건 모두 같은 사람 마스크 안에 더 가까운 LiDAR 표면이 있었다. 이전에 선택한 점은 앞 표면보다 1.2–2.3 m 뒤에 있었고, 수평 3D 중심은 가장 가까운 주석에서 1.11–1.93 m 떨어졌다.

| 씬 / 키프레임 | 가까운 LiDAR 표면 | 이전에 선택한 깊이 |
| --- | ---: | ---: |
| 0103 / 2 | 6.01 m | 8.36 m |
| 0103 / 4 | 10.02 m | 11.76 m |
| 0916 / 11 | 6.68 m | 8.80 m |
| 0916 / 14 | 8.12 m | 9.34 m |
| 0916 / 16 | 6.49 m | 7.99 m |

같은 마스크의 가운데를 가로지르는 가까운 표면이 확인되면 뒤쪽 후보를 보류한다. 다른 카메라가 현재 반사점으로 뒤쪽 후보를 확인하면 예외로 둔다. 희소 후보는 현재 마스크에서 얻은 원시 반사점 1–3개로 깊이를 정한다. 발 위치와 LiDAR 지면의 차이, 현재 반사·통과 광선, 직전 스캔 두 개 이상에서 확인한 몸체 반사점으로 검증한다.

| 같은 Mini-val 81프레임 | 정검출 | 오검출 | 반사점 1–3개 정검출 |
| --- | ---: | ---: | ---: |
| 이전 깊이 후보 | 516 | 58 | 10 / 160 |
| 전경 검사 추가 | 515 | 53 | 10 / 160 |
| 전경 검사 + 희소점 검증 | 525 | 56 | 11 / 160 |

전경 검사로 기존 오검출 5건과 정검출 1건이 제외됐다. 희소점 검증에서 정검출 10건과 오검출 3건이 추가됐다. `scene-0103`의 4번째 키프레임에서는 기존의 잘못된 깊이 후보를 제외했고, 이번에 찾은 희소점 보행자의 중심 오차는 0.21 m였다.

`scene-0061`과 `scene-0757`에서 전경 검사 방식의 오검출 21건을 유지하면서 희소점 정검출이 가장 많은 임계값 `0.45`를 골랐다. 기존 81프레임은 오검출 진단에 사용한 녹화의 재검증이다. 별도로 `scene-0553`의 첫 16프레임에 같은 설정을 적용했을 때 정검출은 81→82건이었고 오검출은 11건이었다. 반사점 1–3개 구간은 1/12→2/12건이었다. [프레임별 근거와 비교 지표](experiments/pedestrian-sparse-mini.json)

벤치마크 명령에 `--depth-hypotheses --depth-sweeps 3 --sparse-depth`를 지정한다. 개발 씬을 먼저 실행하고, 다른 씬을 평가할 때 `--sparse-calibration /path/to/development/benchmark.json`을 추가한다. 앱의 **Camera + LiDAR → Open results…**에서 출력의 `sparse-review.json`을 열면 기존 깊이 후보와 개선 결과를 비교할 수 있다.

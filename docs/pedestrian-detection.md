# Camera–LiDAR pedestrian detection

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

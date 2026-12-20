# 차선과 신호등, 표지판 검수

주행 녹화를 연 뒤 **Driving → Perception**에서 카메라를 고른다. **Road layers**를 켜고 **Analyze road**를 누르면 현재 프레임부터 선택한 장면을 한 바퀴 분석한다. **Run perception**으로 차량과 보행자 추적을 먼저 돌릴 필요는 없다. 아래 단계에서 선택한 항목만 메인 화면에 보인다.

- **Lane paint**는 전방 카메라에서 차선으로 추정한 부분의 윤곽을 파란색으로 표시한다. 카메라에서 밝게 보이는 점과 오른쪽 평면도의 파란 점은 같은 라이다 측정이다. 횡단보도와 연석도 후보가 될 수 있다. **HD map**의 차선 경계는 별도 자료다.
- **Signals**는 신호등 후보에 색을 표시한다. 분류 점수가 0.70 미만이거나, 짧은 변이 8픽셀 미만이거나, 주변 픽셀에서 같은 색이 확인되지 않으면 **Signal ?**로 남긴다. 화살표와 원형 신호가 조합된 분류도 보류한다. 어느 차로에 해당하는지는 판단하지 않는다.
- **Signs**의 **Sign ?**는 표지판이 있을 법한 위치다. 표지판 종류나 제한속도 숫자를 읽지는 않는다.
- 박스에 마우스를 올리면 검출 점수와 거리 추정에 사용한 점 수가 나온다. 분석 후 **Next signal**과 **Next sign**으로 해당 후보가 있는 다음 프레임을 연다. 맨 끝에서는 처음으로 돌아온다.

## 설치와 저장 위치

기본 Python 환경에 ONNX Runtime이 없다면 저장소 루트에서 다음 명령을 한 번 실행한다. 이 PC에서 확인한 환경은 Python 3.12와 CPU다.

```bash
.venv/bin/python -m pip install -r tools/requirements/road-cpu.txt
```

모델이 없는 경우 버튼은 **Get models & analyze (63 MB)**로 표시된다. 처음 실행할 때 아래 파일을 내려받아 크기와 SHA-256을 확인한다. 카메라와 라이다 파일은 로컬에서 처리한다. 오프라인에서는 같은 버전의 파일을 미리 `road-models`에 각각 지정된 이름으로 넣어 둔다.

| 파일 | 모델과 출처 | 배포처 표기 라이선스 |
| --- | --- | --- |
| `lane.onnx` | [YOLOP](https://github.com/hustvl/YOLOP/tree/8d8f68df318c71f01d6f813c024df646c7d1978f) 도로·차선 분할 | MIT |
| `road.onnx` | [tinylens D-FINE Nano](https://huggingface.co/tinylens/traffic-sign-light-detector-small/tree/9b97ca091ee62b5c0b28d5377a4569477aac633e) 표지판·신호등 검출 | Apache-2.0 |
| `lamp.onnx` | [Autoware Foundation MobileNetV2](https://huggingface.co/AutowareFoundation/traffic_light_classifier/tree/527c4905afd8f1bfcc03253529a105f7fa5a6d36) 신호 상태 분류 | Apache-2.0 |

가중치는 이 저장소에 포함하지 않는다. 원본 주소와 해시는 [driving_road_models.py](../tools/driving_road_models.py)에 고정되어 있다. 앱 데이터 폴더의 `road-review/<실행>/frames/<인덱스>.json`에는 녹화 전체 기준 0부터 시작하는 인덱스와 센서 시각, 관측값이 들어간다. `report.json`에는 실행별 합계와 바로 이동할 수 있는 프레임 목록을 저장한다.

## 거리 해석

카메라와 라이다 시각의 차이를 보정해 점을 영상에 투영한다. 전방에서는 2 m 간격으로 지면 높이를 추정하고 그 높이에서 18 cm 안쪽에 있는 도로 점 중 분할 영역 안에 들어온 점을 남긴다. 계산에 쓸 점이 부족하면 영상의 윤곽만 보인다. **Mount TF only**에서는 시각 정렬이 맞지 않아 거리와 매칭 점을 숨긴다.

**Box range**는 박스 안쪽에서 비슷한 거리에 모인 점들의 중앙 위치까지 차량 기준 수평거리다. 최소 3개, 전체의 70% 이상이 모이고 높이와 분포 조건도 맞아야 표시한다. 배경 벽이나 기둥이 잡힐 수 있으므로 표지판 본체까지의 확정 거리로 해석하지 않는다. 카메라 추론은 재사용해도 라이다 점과 보정값의 결합은 매번 다시 계산한다.

이 결과는 녹화 검수용이다. 표지판이나 신호를 주행 명령에 연결하지 않으며 차량·보행자의 ID에도 관여하지 않는다.

# 녹화 기반 카메라·LiDAR 융합과 추적

## 한 창에서 검수하기

1. **Driving → Data**에서 라벨이 있는 nuScenes 녹화를 열고 **Perception** 탭에서 구간을 찾는다.
2. **Sensor fault A/B**에서 카메라, 씬 안의 시작 프레임과 길이, yaw 오차와 지연을 정한다. 주황색 표시가 장애를 넣는 구간이다. 원본 녹화와 원본 보정을 기준으로 실행하며, 임시 보정 프로필은 적용하지 않는다.
3. **Run comparison**으로 같은 씬을 반복 재생한다. 프레임 누락, 각도 오차, 도착 지연을 각각 독립적으로 적용한다. 표의 p95는 검출기 추론과 디스크 읽기·쓰기를 제외한 프레임별 융합과 추적 시간이다.
4. 결과 시간축의 주황색 칸을 누르면 해당 입력의 악화 프레임을 연다. 마우스를 올리면 늘어난 오류 종류와 건수가 보인다. **View**에서 A와 B의 트랙을 켜고 끈다. Fusion 행은 A가 LiDAR 단독이고 B가 융합이다. 각 장애 행은 A가 정상 융합이고 B가 장애 결과다. 트랙 번호는 실행별로 부여된다. 서로 다른 실행에서 번호 자체가 달라지는 것은 ID 변경으로 세지 않는다.
5. **Open in Failure review**에서 미검출·오검출·ID 변경·추적 공백이 증가한 프레임을 선택하고 **Open frame**으로 확인한다. ID 변경이나 공백이 여러 건이면 **Selected case**에서 대상별 이전 ID, 현재 ID, 이전 관측 프레임을 보고 선택할 수 있다. **Previous observation**은 선택한 대상의 마지막 관측을 연다. 이전 ID가 현재 B 결과에도 남아 있으면 **Previous ID still present**가 표시된다. 대상별 기록이 없는 기존 보고서는 프레임 단위로 검수한다. **Back** 또는 **Esc**로 돌아간다. 저장된 다른 실행은 **Review** 또는 **Tools → Testing & review → Failure review**에서 연다.

**Review → Failure review**의 **Latest per scene**은 녹화 파일과 장면별 최신 A/B 결과, 최근 검출 결과를 모아 보여준다. 최신 실행에 악화 사례가 없으면 이전 실행의 오류는 기본 목록에서 숨긴다. **All results**로 전체 목록을 보거나 **Saved comparisons**에서 실행 번호, 씬, 알고리즘, 오류 수를 보고 특정 실행을 고른다. 마우스를 올리면 장애를 넣은 카메라와 프레임 구간이 나온다. **Run** 열은 각 행의 실행 번호다. 이전 실행과 검수 상태는 그대로 남는다.

선택한 B 트랙은 연두색으로 표시된다. 장애 카메라에 투영된 박스 면적이 가장 잘 보이는 카메라의 75% 이상이면 장애 카메라를 유지한다. 그렇지 않으면 화면 안의 투영 면적이 가장 큰 카메라로 연다. 카메라 변경이나 다음 프레임 이동 후 선택한 트랙이 보이지 않으면 상단에 안내가 나온다. **A tracks**, **Dataset boxes**, **LiDAR points**를 켜서 근거를 함께 볼 수 있다.

**Yaw** 사례에서 **LiDAR points → Simulate yaw**를 켜면 해당 카메라와 주입 구간에만 오차를 적용한 점이 보인다. 영상과 박스는 원래 투영을 유지한다. **Yaw shift P95**는 두 투영에서 모두 영상 안에 있고 깊이가 1 m 이상인 점의 이동 거리 중 95백분위 값이다. 원본 이미지 픽셀 단위이며 줌 배율과 무관하다. 공통 점이 없으면 표시하지 않는다. **Camera excluded from B**는 각도 제한 또는 사전 계산한 입력 때문에 해당 카메라를 B의 융합에서 제외했다는 뜻이다. 이때도 오차가 만드는 위치 차이를 시각적으로 확인할 수 있다. **Point alignment**에서 다른 보정 방식을 고르면 시뮬레이션이 해제된다.

앱 안의 표는 차량 중 승용차와 보행자를 대상으로 자차 중심 30 m 이내에서 같은 종류의 정답과 수평거리 2 m 이내의 예측을 일대일로 연결한다. 미검출과 오검출은 검출 후보, ID 변경과 공백은 추적 결과로 계산한다. 공백은 정답이 연속해서 존재하는 동안 잠시 놓친 트랙이 다시 연결될 때 집계한다. 데이터셋 정답은 평가에만 사용한다. 장애 구간 이후의 악화도 기록한다.

## 기본 주행 화면에서 같은 추적기 사용하기

**Driving → Perception → Adaptive fusion (Mini) → Run perception**을 선택한다. nuScenes Mini에서는 이 구성이 기본이고, 다른 nuScenes 녹화에서는 직접 선택할 수 있다. 다른 데이터셋에서는 기존 모델을 사용한다. 메인 화면에서 모델을 바꾸면 현재 앱 세션 안에서 호환되는 다음 씬에도 그 선택을 유지한다.

이 구성은 장애 실험의 **Adaptive 3D + Mini tuned + Camera + sparse LiDAR**와 같은 점수 보정, 후보 복원 및 추적 코드를 사용한다. 동기화된 카메라의 영상 관측이 LiDAR보다 늦으면 해당 시점의 센서 자세와 함께 저장했다가 다음 스캔 전에 시간 순으로 반영한다. 탑뷰의 궤적은 최근 최대 10회 위치를 현재 자차 좌표로 바꿔 그린다. 새 관측이 없어 예측만 한 프레임에는 이전 카메라 박스를 표시하지 않는다.

객체 목록에서 한 행을 선택하면 현재 스캔의 **Rays**와 근거 카메라가 나타난다. **Sparse**는 영상과 소수의 라이다 포인트에서 복원한 박스다. 카메라 버튼에 마우스를 올리면 복원에 사용한 점 수와 점수가 표시된다. 버튼을 누르면 같은 시점의 해당 카메라로 전환한다.

| 광선 표시 | 읽는 방법 |
| --- | --- |
| hit | 박스 내부 또는 표면에서 20 cm 이내에 반사점이 있다. |
| blocked | 박스 앞에서 먼저 반사됐다. 가려진 뒤쪽은 알 수 없다. |
| through | 박스 뒤에서 반사됐다. 물체 일부가 비어 있거나 추적 위치가 어긋났을 수 있다. |

[Occ3D의 가시성 구분](https://openreview.net/pdf?id=ApqgcSnhjh)을 참고해 현재 관측한 광선과 회전된 박스의 교차 구간을 계산한다. 지면과 가장자리의 영향을 줄이기 위해 가로·세로·높이를 각각 65%, 65%, 55%로 줄인 중심부를 지나는 방향만 센다. 복원에 쓴 전체 점 수와 다를 수 있다. 반사 기록이 없는 방향은 미관측으로 둔다. Mini 검증 씬에서 hit가 없고 through가 3개 이상인 트랙을 일괄 제거하면 30 m 승용차·보행자 추적의 오검출이 132건에서 122건으로 줄지만, 미검출도 821건에서 843건으로 증가했다. 따라서 이 단일 조건으로 트랙을 지우지 않는다.

**Evaluation → Run model comparison**에서 기존 방식과 비교한다. 이 표는 선택 거리 안의 승용차, 트럭, 버스, 자전거, 보행자 **추적 출력**을 채점한다. 장애 실험의 승용차·보행자 **검출 후보** 미검출 수와는 평가 대상이 다르다. Mini 검증용 두 씬에서 원본 센서부터 다시 실행한 주행 결과와 장애 실험의 정상 경로를 비교했다. 원본 보정 기준 81프레임의 트랙 관측 1,827건에서 ID 집합이 매 프레임 같았고 중심 좌표의 최대 차이는 0.05 mm 미만이었다. 이는 실행 경로의 일치 여부를 확인한 결과다.

## 카메라와 라이다의 정렬 상태 확인하기

**Driving → Perception → Details**에서 선택한 카메라의 **Box offset**을 확인한다. Adaptive fusion (Mini)와 Offline fusion (Mini)에서 사용할 수 있다. H와 V는 라이다 3D 박스의 투영 중심에서 영상 검출 중심을 뺀 각도다. 양수는 오른쪽과 아래쪽을 뜻한다. 숫자 옆에는 최근 다섯 스캔에서 얻은 대응 쌍의 수와 겹침 정도가 표시된다. 대응 쌍이 나온 스캔이 두 개 미만이면 각도를 보류한다.

장애 비교 결과에서 **Camera alignment**를 펼치면 원본과 yaw 조건의 시간축이 나란히 표시된다. 칸을 누르면 해당 프레임의 트랙을 비교한다. 회색은 판단 보류, 주황색은 여러 카메라에서 수평 방향의 어긋남이 이어진 구간이다. 시간 동기화나 검출 위치 오류도 같은 신호를 만들 수 있어 저장된 보정값을 바꾸지 않는다.

[MiCaDe, 2026, §4.1–4.3](https://arxiv.org/html/2611.04912v1)의 일대일 대응과 연속 관측 검사를 참고했다. 짧은 녹화에서 동작하도록 혼합분포 학습과 변화점 검정 대신 최근 다섯 스캔의 중앙값을 사용한다. 화면에 잘린 박스와 크기 차이가 큰 후보를 제외한 후 카메라별로 한 표씩 센다. 적어도 세 카메라가 필요하다. 수평 오차의 중앙값 크기가 0.60° 이상이고 최소 세 카메라 및 75% 이상에서 같은 방향으로 0.35°를 초과하는 상태가 세 번 이어지면 경고한다. 임계값은 개발용 설정이다. 한 카메라의 어긋남은 해당 채널의 H와 V를 직접 확인한다.

- nuScenes Mini 10개 녹화의 원본 404프레임 중 271프레임에서 판단할 근거가 충분했다. 원본에서는 경고가 없었다.
- 각 녹화의 10~29번 프레임에서 여섯 카메라를 동시에 +0.8° 및 −0.8° 회전한 20회 중 12회에서 한 번 이상 경고했다. 영상이 적거나 대응점이 부족하면 오차를 놓칠 수 있다.
- **Sensor fault A/B**의 입력 거부 기준과 별개로 동작한다. yaw가 1°를 넘어서 이미 제외된 카메라는 대응점에도 사용하지 않는다. 경고가 없는 회색 구간을 정상으로 해석하면 안 된다.

## 실행 방식

- **Camera + LiDAR depth**는 기존 영상 검출과 투영 깊이 기반 KF를 사용한다.
- **Adaptive 3D**는 Studio의 CenterPoint tiny와 YOLOX-s를 사용한다. 카메라 투영 박스와 영상 검출을 일대일로 연결하고, 검출 점수·거리·크기·투영 면적·IoU를 사용해 3D 후보 신뢰도를 재계산한다. `tools/fusion_scores.json`은 nuScenes Mini 학습용 8개 씬의 후보 4,207개로 학습했다. 카메라가 보지 못하는 후보, 범위 밖 후보와 다른 종류는 원래 LiDAR 점수를 사용한다.
- **Paired 3D**는 LiDAR 단독과 카메라·LiDAR 융합 결과 두 개를 표준 nuScenes 검출 JSON으로 받는다. 두 파일 모두 선택한 씬의 모든 샘플을 포함해야 한다. 외부 모델의 입력이 달라지는 경우 해당 프레임을 LiDAR 단독으로 처리한다. 이 경로에서 장애에 대한 수치는 대체 동작의 성능이다.

3D 추적기는 세계 좌표계에서 위치와 수평 속도를 추정한다. 최대 100 ms의 입력 대기 구간을 두고 키프레임에 연결된 카메라와 LiDAR 관측을 촬영 시각 순서로 처리한다. 카메라는 영상 평면 잔차로 EKF를 갱신한다. LiDAR는 종류·거리·공분산·크기로 연관시킨다. 점수 0.35 이상은 검출로 집계하고, 0.15 이상 0.35 미만의 후보는 관측 이력이 있는 트랙 유지에만 사용한다. 점수 0.7 미만의 새 트랙은 추가 관측 뒤에 공개한다. 관측 3회 이상인 트랙은 최대 3.5초 동안 재연결 후보로 남긴다.

녹화 기준 보정과 1° 넘게 차이 나거나 LiDAR 시각보다 100 ms 넘게 늦게 도착한 카메라는 제외한다. 원본 보정을 아는 오프라인 시험이며 실제 장착 오차를 자동으로 알아내는 기능은 포함하지 않는다. 누락과 지연, 큰 각도 오차가 모두 같은 입력을 제외하면 결과도 같을 수 있다. 각 센서의 시각과 제외 사유는 `result/replay.json`에 남는다.

## 차량 방향과 카메라 관측을 사용한 추적

**Adaptive 3D → Tracker**에서 **Motion-aware**를 선택하면 차량 방향을 반영한 초기 속도 공분산, 카메라별 일대일 최적 할당, 시간에 따른 트랙 신뢰도 갱신을 함께 사용한다. **Baseline**은 이전 결과 재현용이다. 한 번의 A/B 실행에서는 LiDAR 단독, 정상 융합, 각 장애 조건에 같은 추적 설정을 사용한다. 앱으로 가져온 v1.0-mini 녹화는 **Mini tuned**로 열린다. 다른 녹화의 Adaptive 3D에서는 Motion-aware, 외부 예측을 읽는 Paired 3D에서는 Baseline이 기본이다. 명령행에서는 `--tracker-preset motion` 또는 `--tracker-preset baseline`으로 선택한다. `--tracker-config`와 함께 사용할 수 없다. 결과의 `tracker_policy`에 실제 적용값이 남는다.

**Motion + OSNet**은 보행자가 가려진 뒤 다시 등장하는 경우를 위한 실험 옵션이다. 명령행에서는 `--tracker-preset appearance`를 사용한다. 첫 실행에서 [OSNet x0.25 MSMT17 ONNX](https://huggingface.co/anriha/osnet_x0_25_msmt17/blob/1e22b925c70caa5591e9fab3f5540af8484bcad8/osnet_x0_25_msmt17.onnx) 모델 907,169바이트를 받아 SHA-256을 확인한다. 이후에는 로컬 모델을 사용한다. 사람 영상 조각과 512차원 특징은 결과 파일에 쓰지 않는다.

[Does Appearance Help? (2026), III절](https://arxiv.org/html/2606.07233v1)의 2단계 연결과 이동평균 특징을 적용했다. 기존 3D 연결이 끝난 뒤 남은 보행자 검출에만 두 번째 연결을 시도한다. 기존 트랙의 관측 지점과 예측 위치, 높이, 마지막 특징의 경과 시간(최대 5초)을 확인한다. 가장 잘 맞는 카메라의 영상 특징으로 코사인 유사도가 0.70 이상이고 양쪽 차순위와 0.04 이상 차이 날 때만 연결한다. 추출기, 거리 조건, 임계값은 이 앱의 녹화 조건에 맞췄다. 장애로 제외된 카메라와 LiDAR 단독 비교에는 해당 영상 특징을 전달하지 않는다.

**Re-linked**는 재연결 시도 중 채택된 건수다. 정답과 일치하는지는 ID 변경과 IDF1을 함께 확인한다. 상단에는 특징 추출 시간을 따로 표시한다. mini_train 8개 씬에서 Motion-aware와 카메라 기반 복원을 켠 상태로 OSNet을 추가했을 때 정상 융합에서 6건이 재연결됐다. 30 m 이내 ID 변경은 37건에서 35건, IDF1은 67.62%에서 67.96%로 바뀌었다. mini_val 2개 씬에서는 재연결이 없었고 공식 AMOTA 31.31%, ID 변경 36건으로 동일했다. 기본값은 Motion-aware로 유지한다.

- [스트라드비젼과 뷰런의 카메라·LiDAR 협업](https://www.vueron.com/press-releases/stradvision-and-vueron-technology-differentiate-autonomous-driving-technology-expanding-into-global-market), [스트라드비젼의 전방·서라운드 인지](https://ces.vporoom.com/2026-01-05-STRADVISION-Demonstrates-FrontVision-and-SurroundVision-on-TI-Gen-5-Automotive-Platforms-at-CES-2026), [뷰런의 점군 인지 기능](https://www.vueron.com/technology)을 참고했다. 이 앱은 자체 구현과 공개 모델을 사용한다.
- [LCF3D, 2026, §4.1.3](https://arxiv.org/html/2601.09812v1)에서 제안한 그룹별 투영과 일대일 할당을 적용했다. 같은 종류의 3D 후보를 지면에 투영해 서로 모두 겹치는 후보끼리 묶고, 그룹 내 최대 영상 IoU를 사용한다. Studio는 검출기 자체 NMS를 유지하고 카메라가 보지 못하는 물체의 LiDAR 결과도 유지한다. 이미 다른 ID가 있는 두 트랙은 묶지 않는다.
- [Fusion-Poly, 2026, §III-D–E](https://arxiv.org/html/2603.08199v2)의 신뢰도 예측과 관측 갱신을 적용했다. 실제 경과 시간으로 이전 점수를 감쇠하고 남은 불확실성에 관측 점수를 곱해 더한다. 카메라 단독 관측은 검출 점수와 영상 IoU의 곱에 0.3을 곱한다. 겹치는 카메라에서는 한 LiDAR 갱신 구간의 가장 강한 지지만 반영한다. 기존에 학습한 융합 검출 점수를 3D 관측으로 쓰며, 갱신한 트랙 점수는 매칭 비용에 더하지 않는다.
- 새 차량의 속도는 0에서 시작한다. 차체 길이·폭 방향의 표준편차를 각각 8 m/s와 1.5 m/s로 두고 월드 좌표로 회전한다. 후진이나 180° 방향 반전에도 같은 초기 공분산을 쓴다. 일반 주행 화면도 이 초기화와 카메라 할당을 사용한다. 영상 기반으로 추정한 박스 방향이나 보행자에게 차량 제약을 적용하지 않는다.

### 카메라로 미검출 후보 복원하기

**Adaptive 3D → Recovery → Camera-guided**를 켜면 센서 장애 검사를 통과한 카메라 중 기존 3D 검출에 연결되지 않은 영상 박스만 추가로 확인한다. [LCF3D §4.1.4](https://arxiv.org/html/2601.09812v1)의 복원 절차와 식 7을 참고했다. 영상 박스를 3D로 확장한 영역에서 지면 위의 LiDAR 반사점을 모아 깊이 군집과 물체 크기로 박스를 추정한다. 원 논문의 Frustum PointNet 단계는 Studio의 기하 기반 추정기로 대체했다.

- 영상 검출 신뢰도는 0.65 이상이어야 한다. 해당 프레임의 승용차는 최소 8점, 보행자는 최소 4점이 필요하다.
- 추정 박스를 원래 카메라에 다시 투영한다. 영상 박스와의 IoU에 영상 검출 신뢰도를 곱한 값이 0.35 이상이고 자차에서 30 m 이내인 경우만 채택한다.
- 겹친 카메라의 같은 물체와 약한 3D 후보는 중복 계산하지 않는다. **Added**는 추가한 3D 검출 수다. 오검출도 포함하므로 **Missed**와 **False +**를 함께 확인한다.
- 앱의 Adaptive 3D에서는 기본으로 켜져 있다. 명령행에서는 `--recover-frustums`로 켠다. LiDAR 단독, Camera check, 외부 Paired 3D 결과에는 적용하지 않는다.

### 희소한 LiDAR 점과 영상 근거로 후보 보완하기

**Recovery → Camera + sparse LiDAR**는 카메라 기반 복원을 마친 후에 남은 영상 검출을 한 번 더 확인한다. [SARFusion, 2026, §3.3](https://arxiv.org/html/2609.29235v1)의 장면 단위 관측 품질과 물체별 근거를 결합하는 원리를 적용했다. Studio에서는 한 카메라의 상위 다섯 검출 신뢰도 평균을 관측 품질의 대푯값으로 사용한다. 18개 변수의 로지스틱 회귀로 후보 채택 여부를 결정한다. 원 논문의 어텐션 기반 네트워크와 텍스트 지도 학습은 구현 범위에서 제외했다.

1. 30 m 이내, 영상 신뢰도 0.25 이상, 승용차 4점 또는 보행자 2점 이상의 LiDAR 군집만 평가한다. 거리가 모순되거나 지면만 있는 경우는 제외한다.
2. 박스 모양과 재투영 IoU, 군집의 깊이·높이 분포, 앞쪽 물체의 점 비율, 같은 종류의 이전 관측과의 거리를 계산한다. 이력은 같은 씬의 직전 스캔만 쓰고 0.8초가 지나면 비운다. 이후 프레임과 정답은 추론에 쓰지 않는다.
3. 모델 점수가 0.80 이상이고 영상 IoU가 0.30 이상일 때만 채택한다. 기존 검출에 먼저 ID를 배정한다. 새 후보는 점수의 절반을 검출 신뢰도로 사용하므로 기본 추적 설정에서는 추가 관측이 있어야 새 ID가 표시된다.
4. **Added** 숫자에 마우스를 올리면 희소 후보 중 채택한 수가 보인다. **Off**는 복원을 모두 끈다.

mini_train 8개 씬에서 232개 후보로 학습했다. 기존 융합 검출 모델을 고정하고 새 후보 채택 모델만 한 씬씩 제외해 교차검증했다. 점수 0.80 이상인 후보 72개 중 66개가 기존에 놓친 정답과 연결됐다. 이 수치는 보조 모델의 개발 지표다.

### 녹화가 끝난 뒤 트랙 보정하기

**Driving → Perception → Offline fusion (Mini)** 또는 **Sensor fault A/B → Tracker → Mini offline**에서 선택한다. 명령행은 `--tracker-preset mini-offline --sparse-recovery`를 사용한다. 이후 프레임을 보는 실험이므로 실시간 추적 성능과 구분한다. 스캔 처리 중에는 원본 센서를 표시하고 씬 전체를 분석한 뒤 보정된 결과를 보여 준다.

[Offline-Poly, 2026, §IV-B/C/E](https://arxiv.org/html/2602.13772v1)의 짧은 궤적 필터, 양방향 위치 예측 및 국소 운동 최적화를 참고해 단일 추적기에 맞춰 구현했다. 여러 추적기를 융합하는 단계는 사용하지 않는다.

1. 같은 클래스이고 관측 기간이 겹치지 않는 양쪽 조각을 최대 1초씩 공통 시점으로 예측한다. 속도와 크기가 비슷한 후보를 회전된 지면 박스의 겹침으로 일대일 연결한다. 비슷한 대안이 있으면 합치지 않는다.
2. 정차한 차는 위치 중앙값과 차체 크기를 사용해 최대 8초까지 ID를 연결한다. 보간은 최대 2초까지만 허용한다.
3. 관측이 두 번 이하이고 평균 점수가 0.85보다 낮은 단기 트랙을 제외한다. 마지막 관측 이후 점수가 0.35 미만인 예측도 제외한다. 나머지는 주변 관측의 실제 시각과 신뢰도를 사용해 위치와 속도를 함께 추정한다. 보행자는 이 보정에서 제외한다. 보행자에 그대로 적용하면 Mini 검증에서 ID 변경이 15건에서 21건으로 늘었다.
4. **Restored**는 뒤에서 확인된 트랙의 첫 관측이고 **Gap fill**은 두 관측 사이에 보간한 위치다. 보간 위치에 카메라 근거를 복사하지 않는다. 보정 결과에는 순방향 EKF의 공분산을 붙이지 않는다.
5. 장애 비교의 **Joined**에 마우스를 올리면 씬 전체에서 연결한 쌍, 복원한 관측 수, 보간 프레임 수, 삭제한 단기 트랙 수와 보정 시간이 표시된다. p95는 순방향 처리 시간만 나타낸다. 정상 및 장애 경로는 각자 보정하고 그 뒤 정답과 비교한다.

### nuScenes Mini 검증 결과

동일한 CenterPoint tiny 및 YOLOX-s 검출을 사용한 정상 융합 81개 키프레임의 공식 devkit 결과다. 두 씬은 개발 중 반복해서 확인한 소규모 검증 자료다.

| 추적 설정 | 검출 mAP | AMOTA | 차량 ID 변경 | 보행자 ID 변경 | 추적 단절 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 14.89% | 30.49% | 23 | 20 | 31 |
| Motion-aware | 14.89% | 30.49% | 19 | 16 | 31 |
| Motion-aware + 카메라 기반 복원 | 15.53% | 31.31% | 19 | 17 | 30 |
| Mini tuned + 카메라 기반 복원 | 15.53% | 31.75% | 17 | 11 | 24 |
| Motion-aware + 희소 후보 복원 | 15.94% | 31.69% | 21 | 14 | 28 |
| Mini tuned + 희소 후보 복원 | 15.94% | 32.13% | 18 | 15 | 26 |
| Mini offline + 희소 후보 복원 (녹화 전용) | 15.94% | 33.00% | 8 | 15 | 17 |

같은 두 씬의 **Driving → Evaluation**에서 30 m 이내의 5개 클래스 추적 출력을 채점했다. IDF1은 씬별 ID TP·FP·FN을 합산한 뒤 계산했다.

| 주행 분석 | IDF1 | 미검출 | 오검출 | ID 변경 |
| --- | ---: | ---: | ---: | ---: |
| YOLOX-s + CenterPoint | 61.03% | 1151 | 78 | 38 |
| Adaptive fusion (Mini) | 73.09% | 758 | 146 | 39 |
| Offline fusion (Mini) | 75.06% | 748 | 140 | 33 |

녹화 보정 후 scene-0103에서 오검출이 72건에서 65건으로 줄었고, scene-0916에서는 74건에서 75건으로 늘었다. 온라인 융합과 녹화 보정 모두 기존 YOLOX-s + CenterPoint보다 미검출이 적고 오검출이 많았다.

앱의 별도 30 m 평가에서 정상 융합 미검출과 오검출은 Baseline에서 1,098건과 68건, Motion-aware에서 1,096건과 69건, 복원까지 켜면 1,024건과 72건이었다. 추가한 75개 박스는 보행자 67개와 차량 8개였다. 각 프레임의 검출 수를 합산한 값이다.

**Mini tuned**는 mini_train의 4개 센서 조건에서 탐색한 후보 190의 값을 고정한 설정이다. 희소 후보 복원까지 켜면 30 m 이내에서 보행자 40개와 차량 12개를 더 검출하고, 미검출은 979건, 오검출은 79건으로 바뀌었다. 이때 IDF1은 71.77%, ID 변경은 36건이다. 순방향 추적에서 ID 변경을 줄이려면 **Mini tuned + Camera-guided**, 먼 물체의 미검출을 줄이려면 **Mini tuned + Camera + sparse LiDAR**를 사용할 수 있다.

### 보행자 속도 보정

**Offline fusion (Mini)**에서 보행자를 선택하면 속도 옆 **5 frames**로 보정 여부를 확인할 수 있다. 현재 관측과 전후 두 관측에서 실제 시각을 사용한다. 관측이 없거나 예측 상태인 경우, 다른 보행자가 1 m 안에 있는 경우, 표본 간격이 0.85초를 넘긴 경우에는 연속성이 끊긴다. 앞뒤 구간의 평균 속도 벡터 차이가 1.5 m/s를 넘으면 원래 속도를 유지한다.

[CDKF-Track §III-B, 식 6](https://arxiv.org/html/2609.25668v1)의 Haar 웨이블릿과 중앙절대편차 기반 임계 처리를 적용했다. 이 구현은 다중 차량의 검출 합치기나 학습식 필터를 사용하지 않는다. 관측 사이의 속도 중앙값을 뺀 위치 잔차를 두 단계로 분해하고 잔차를 복원한 뒤 기울기를 추정한다. 보행자 위치, ID, 신뢰도와 검출 결과는 그대로 둔다.

Mini 검증 두 장면의 정상 재생에서 전체 거리 기준 보행자 속도 107건을 보정했다. 30 m 안에 있고 세 시점에 동일 정답이 있어 비교 가능한 5프레임 구간 103건 중 101건을 보정했다. 보정하지 않은 두 건까지 포함해 정답 위치의 중앙 차분으로 구한 속도와의 평균 벡터 오차는 0.228에서 0.140 m/s로 감소했다. 이 수치는 관측 조건을 충족한 보행자의 국소 평가다. 공식 nuScenes 검출 mAVE와는 평가 대상이 다르다.

## Mini 재현

빌드와 CenterPoint tiny 설치 후 실행한다. `val`은 앱이 가져온 mini_val 2개 씬의 녹화 폴더이고, `work`는 새 결과 폴더다. 학습을 재현하려면 같은 명령의 공통 인수와 mini_train 8개 씬을 사용한다.

```bash
studio_data="$HOME/.local/share/perception-studio"
common=(--runner "$PWD/build/perception_studio" --python-root "$PWD/modules/lidar/python"
        --detector-config "$HOME/.config/lidar_viewer/detector.cfg" --cache "$studio_data/surround-tracking")
# .venv/bin/python tools/fusion_scores.py "$train" "${common[@]}" --output tools/fusion_scores.json
# .venv/bin/python tools/train_fusion_routing.py "$train" "${common[@]}" --output tools/fusion_routing.json
for scene in scene-0103 scene-0916
do
  .venv/bin/python tools/fusion_replay.py "$val/frames.jsonl" "${common[@]}" \
    --scene "$scene" --camera CAM_FRONT --first-frame 14 --frame-count 4 --yaw-deg 2 --delay-ms 180 \
    --tracker-preset mini --sparse-recovery --output "$work/$scene/result/summary.json" || exit
done
python3 -m venv .venv-nuscenes-eval
.venv-nuscenes-eval/bin/python -m pip install nuscenes-devkit==1.2.0 motmetrics==1.4.0 'pandas<3' 'opencv-python-headless<4.12' ijson certifi rosbags==0.10.11
for mode in lidar confirmed normal
do
  .venv-nuscenes-eval/bin/python tools/fusion_evaluation.py "$val" --mode "$mode" \
    --run "$work/scene-0103/result" --run "$work/scene-0916/result" --output "$work/scores/$mode" || exit
done
```

공식 devkit 평가는 전체 분할의 모든 샘플이 필요하다. 앱의 30 m 통계와 대상 종류·거리·임계값이 다르다. Mini 결과는 두 씬에 대한 개발용 측정치로, 전체 검증 분할이나 실차 성능을 대표하지 않는다.

## Autoware BEVFusion 교환

[Autoware 공개 모델과 실행 환경](https://huggingface.co/AutowareFoundation/bevfusion)에 맞춘 ROS 2 녹화를 만든다. GPU 추론은 해당 모델의 TensorRT 실행 환경에서 별도로 수행한다. 생성한 입력과 외부 추론 결과를 서로 다른 폴더에 둔다.

```bash
for mode in lidar fusion
do
  .venv-nuscenes-eval/bin/python tools/autoware_bevfusion.py "$val/frames.jsonl" \
    --scene scene-0103 --mode "$mode" --output "$work/inputs/$mode" || exit
done
# 외부에서 모델별 DetectedObjects 출력 토픽을 녹화한 뒤 실행
for mode in lidar fusion
do
  .venv-nuscenes-eval/bin/python tools/autoware_bevfusion.py "$val/frames.jsonl" \
    --scene scene-0103 --mode "$mode" --results-bag "$work/outputs/$mode" \
    --topic /objects --output "$work/$mode.json" || exit
done
```

카메라 순서는 기본적으로 전방, 전방 왼쪽, 전방 오른쪽, 후방, 후방 왼쪽, 후방 오른쪽이다. 모델 구성에 맞게 `--camera-order`로 바꿀 수 있다. 융합용 입력에는 카메라 보정 초기화를 위한 첫 스캔 1회가 추가된다. 결과는 원본 LiDAR 시각별로 `base_link` 기준 메시지 하나가 필요하며 빈 프레임도 포함한다. 변환한 두 JSON을 **Paired 3D**에서 선택한다.

## 차량 방향 제약과 추적 설정 실험

`tools/fusion_tuning.py`는 mini_train의 8개 씬에 한정해 정상·전체 카메라 누락·0.8° 회전·전방 카메라 지연을 비교한다. 검출 결과는 조건마다 고정하고 매번 추적기를 새로 시작한다. 차량만 길이 방향을 고려해 후보를 연결하고, 차체 측면 속도가 0에 가깝다는 가정을 관측 오차와 함께 적용할 수 있다. 180° 반대 방향으로 기록된 박스도 같은 축으로 취급한다. 차량이 크게 미끄러지는 관측에는 잔차 검사를 적용한다.

위의 `common` 인수와 학습 녹화 경로를 사용한다.

```bash
.venv/bin/python tools/fusion_tuning.py "$train" "${common[@]}" --trials 32 --output "$work/tuning"
```

각 조건의 30 m 영역에서 클래스와 거리를 만족하는 모든 정답·추적 ID 쌍의 동시 관측 수를 누적하고 씬 전체에서 일대일 배정해 IDF1을 계산한다. 각 조건에서 기본값보다 ID 변경이 늘지 않고 정밀도와 재현율이 각각 0.5%p 이상 하락하지 않는 후보 중 평균 IDF1이 가장 높은 것을 저장한다. 이는 학습용 탐색 점수다. 앱과 공식 평가용 검증 씬에 자동 적용하지 않는다.

- `preparation.json`은 준비 중인 씬, `progress.json`은 완료한 실험 수와 기본·최적·최근 결과, `trial-*.json`은 씬별 결과다.
- `--until`에는 시간대가 포함된 ISO 8601 종료 시각을 지정할 수 있다. 출력 폴더에 `STOP` 파일을 만들면 다음 씬 경계에서 중지한다. 같은 입력과 구현으로 재시작하면 완료한 실험을 재사용한다.
- 고정한 후보를 별도 검증할 때는 `fusion_replay.py`의 두 씬 실행에 각각 `--tracker-config "$work/tuning/candidate.json"`을 더한다. 비교 중에는 후보 파일을 고정한다. 다른 설정이 섞인 보고서는 공식 평가에서 거부된다.

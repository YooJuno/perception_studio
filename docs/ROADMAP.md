# Perception Studio 개발 로드맵

2026-12-10 기준. 주행 로그에서 센서와 위치를 맞추고, 지도·라벨을 만든 뒤, 같은 씬에서 인식과 주행 모델을 비교하는 워크플로우. 모티프드라이브 공고의 기술 항목을 Perception Studio에서 검증할 수 있는 기능으로 정리. [Senior LiDAR](https://www.wanted.co.kr/wd/401190) · [Perception](https://www.wanted.co.kr/wd/401193) · [E2E/VLA](https://www.jobkorea.co.kr/Recruit/GI_Read/50442138)

## 완료

| 기능 | 구현·검증 범위 |
| --- | --- |
| 주행 데이터와 센서 정합 | KITTI Raw 연속 주행과 nuScenes 키프레임 준비 도구. 카메라·LiDAR 보정 행렬, 프레임 시간, ego pose 저장. KITTI 주행에서 카메라 투영 확인. |
| LiDAR 오도메트리와 지도 | 앱의 LiDAR 작업 공간에서 ICP·GICP·NDT·KISS-ICP, LiDAR+IMU의 RKO-LIO·ESKF-LIO·Elevator-LIO 비교. 단일 녹화의 3D 점군 지도와 높이 조건을 적용한 2D 점유 지도 내보내기. Campus2는 MID-360과 IMU 7,057 스캔, 11분 46초 재생 사례. |
| 객체 후보 라벨 | 앱의 CenterPoint 검출을 KITTI 주행에 실행하고 3D 박스를 카메라별 2D 후보로 투영. 시각 차이가 허용 범위 밖인 프레임은 제외. Viewer에서 영상과 3D 결과 검토. |
| 검출·트랙·ROI | 앱의 여러 지면 분리·검출 모델과 트래킹, 라벨 기준 성능 비교, 객체 하나를 잘라내는 3D ROI 수집. 월드 좌표 tracklet 내보내기와 관측·예측 구분. |
| 외부 인식 결과 가져오기 | nuScenes 토큰으로 3D 검출 박스, BEV 벡터 지도, Occ3D voxel을 연결. 고정된 좌표 변환과 카메라 관측 범위의 occupancy IoU를 테스트로 검증. |
| 버전·영향 범위 계산 | 입력 파일, 시간, 보정, pose, 지도, 검출 및 라벨 버전을 씬별로 기록. 바뀐 입력에 따라 다시 처리할 씬과 단계를 출력. |
| 기록 기반 Planning 비교 | KITTI/nuScenes pose에서 미래 궤적 생성. 씬을 분리해 멀티카메라 공동학습 기준선과 등속 비교. Alpamayo 2 Edge 출력 파일 가져오기. 동일한 프레임의 ADE·FDE, 속도 구간별 오차와 가장 크게 뒤진 프레임을 보고서로 출력. |
| NAVSIM 입력 검증 | 원본 NAVSIM v2를 서브모듈로 고정. 두 단계의 토큰과 rear-axle 좌표·시간·heading 검사, 원본 Trajectory 형식 생성. 원본 PDM 제어기로 합성 직선·곡선 추종 검증. |
| NAVSIM v2 공식 warmup | 220개 모두 공식 평가. EPDMS는 등속 0.185, EgoStatusMLP 0.133, 전방 카메라를 두 단계에 사용한 Latent TransFuser 0.274. 누락된 원본 전방 영상은 공식 OpenScene 아카이브에서 확보. |
| 오도메트리 비교와 오차 검토 | 준비된 씬을 앱에서 연속 재생. KITTI 도심 120스캔과 고속도로 360스캔에서 ICP·GICP·NDT의 APE/RPE를 OXTS와 비교. 오도메트리 리포트에서 오차가 큰 프레임의 스캔과 영상으로 이동. |
| 점군에서 움직이는 객체 분리 | 스캔 시각에 맞춘 관측 트랙의 움직임으로 해당 3D 박스 안 점을 제거. KITTI 도심 120프레임에서 320,723점을 제외한 별도 기록을 생성해 앱에서 매핑. |

## 진행 중

| 우선순위 | 작업 | 완료 기준 |
| --- | --- | --- |
| P0 | **멀티센서 세션 검증**. 센서 시간과 보정, pose 없는 구간의 검출·투영 실패를 세션별로 확인. | KITTI 연속 주행과 nuScenes 여러 씬에 대해 동기화·누락·보정 QA 리포트와 안정적으로 재현되는 데이터 선택 규칙. |
| P0 | **카메라 궤적 기준선 보강**. 과거 속도로 만든 등속 궤적에 카메라 모델이 잔차를 예측. | 동일한 주행 분할에서 등속·공동학습·잔차 모델을 비교하고 정지·재출발·회전 구간을 따로 집계. 이후 검증 씬을 늘려 성능 편차 확인. |
| P1 | **루프 클로저 후보와 정합 검토**. 원본 InLiER v1.2.1에서 후보와 6DoF 제약을 내보내고, 같은 녹화의 기준 pose로 이동·회전 오차를 검사. | 실제 재방문과 비재방문 구간을 구분해 검증하고, 후보 스캔 두 장을 앱에서 겹쳐 검토. |

KITTI 도심·주거 도로 각 120프레임에서 카메라 네 대와 LiDAR의 시각 차이를 확인. 20ms 기준 초과는 도심에서 카메라 한 건과 ego pose 27건, 주거 도로에서 0건. 카메라 학습은 도심, 궤적 평가는 주거 도로의 3초 미래가 있는 91프레임에서 수행. ADE는 등속 1.78m, 카메라 직접 예측 9.79m, 카메라 잔차 예측 2.03m.

## 예정

| 우선순위 | 구현할 기능 | 완료 기준 |
| --- | --- | --- |
| P1 | **앱에서 이어지는 세션 작업**. 데이터셋 선택 → 보정·동기 검토 → 지도·라벨 생성 → 비교·내보내기. 같은 세션과 프레임을 Vision·LiDAR 화면에서 공유. | CLI 없이 데이터 하나를 열고 3D 박스와 카메라 투영을 수정·검수한 뒤 버전이 붙은 결과를 내보낼 수 있음. |
| P1 | **정밀 ego pose와 다중 세션 지도**. 독립 LIO/융합 백엔드, GNSS/RTK 요인, IMU·LiDAR deskew 및 시간 보정. 재방문 후보, 수동 loop 승인, 오프라인 pose graph 최적화. | 같은 경로를 재방문한 주행을 하나의 지도에 정합. 기준 pose가 있는 구간의 ATE/RPE와 GNSS 단절 구간 drift, 최적화 전후 오차를 함께 비교. |
| P1 | **오프라인 자동 라벨링**. 여러 프레임을 사용한 객체별 점군 분할, track ID와 박스 보정, 가림·미관측 구간 표시, 동적 객체 제거 후 정적 씬 합성. | 관측과 추정 구분을 유지한 편집 가능한 tracklet. 검토된 일정 수의 씬에서 AP·IDF1과 라벨 수정량 비교. |
| P1 | **도로 구조와 학습용 라벨**. 도로 경계·차선·노면 표시·주행 가능 영역의 벡터·BEV·3D occupancy 출력. 실제 촬영 시각에 맞춰 ego motion을 보상하고 라벨을 카메라에 투영. | 지도 정답에 대한 벡터 AP·mIoU, 카메라 재투영 품질과 가려짐 구간을 기록. 검토된 프레임을 VLM·E2E 학습용으로 내보내기. |
| P1 | **변경분 자동 재실행**. 현재 영향 분석을 앱의 실행 기록·작업 큐와 연결. | 보정·pose·지도·모델 갱신 시 필요한 씬 및 단계만 선택하고, 실패 후 다시 실행해도 동일한 산출물 버전을 복구. |
| P2 | **멀티뷰 3D 인식 학습 실험**. 멀티카메라 BEV 및 perspective-view 검출 비교. Backbone·scene representation·시간 정보 유무에 따른 ablation. | 동일 nuScenes validation에서 NDS/mAP, 벡터 AP 또는 occupancy mIoU, p95 지연과 메모리 기록. 모델별 오차를 Studio에서 같은 씬으로 열 수 있음. |
| P2 | **E2E 공동학습과 closed-loop**. 카메라 인코더와 planner 공동학습, 모방학습 후 planner 손실 및 RL 효과 검증. 후보 궤적과 안전 감독, 추론 경량화 비교. | 고정된 시뮬레이터 시나리오에서 충돌·진행률·승차감과 end-to-end 지연 비교. 실차 적용은 별도 평가 단계. |
| P2 | **VLA와 World Model 실험**. 장면 설명·행동 근거 데이터, action token/head, 느린 의미 추론과 빠른 주행 계획의 주기 분리. 미래 장면 표현을 사용한 경우와 사용하지 않은 경우를 비교. | 언어 입력과 미래 장면 예측의 효과를 동일 시나리오에서 분리 측정. 궤적·근거·실패 사례를 같은 씬으로 재생. |

## 데이터셋 사용 계획

- **KITTI Raw**는 도심·주거 도로의 연속 로그와 OXTS 사용. 추가 주행을 씬 단위로 분리해 학습과 평가에 동일 주행이 섞이지 않게 구성. [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php)
- **nuScenes**는 6카메라·LiDAR·ego pose와 3D 박스·지도·occupancy 평가용. 약 20초 씬을 다양하게 선택하고 씬 경계를 보존. [nuScenes](https://www.nuscenes.org/data-format) · [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D)
- **Campus2·AIST·Boreas**는 앱 예제. Campus2의 고도 변화와 AIST의 MID-360 도로 주행, Boreas의 도로·날씨 조건 사용. Boreas 반복 경로의 다중 세션 지도 검증은 P1. [LiDAR 예제 목록](https://github.com/YooJuno/lidar_studio/blob/4f1ebe2d675c9b261c58448a661d0de4859f88fa/docs/examples.md) · [Boreas](https://www.boreas.utias.utoronto.ca/)
- **NAVSIM v2**는 warmup 이후 NAVhard의 반응형 교통 씬으로 평가 범위를 확대. [NAVSIM 데이터 분할](https://github.com/autonomousvision/navsim/blob/main/docs/splits.md)

외부 알고리즘은 원본 커밋과 라이선스를 유지한 서브모듈 또는 별도 런타임으로 관리. Studio에는 데이터 어댑터, 실행 및 결과 검토 코드를 둠. 데이터와 모델은 제공자 조건에 맞는 경로에서 받음.

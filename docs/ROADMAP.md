# Mobius 개발 로드맵

현재 개발·평가 범위는 공개 데이터셋이다. 실제 로봇 연결·운용·실기 검증을 완료 조건으로 삼지 않는다.

2026-12-16 기준. 주행 로그에서 센서와 위치를 맞추고, 지도·라벨을 만든 뒤, 같은 씬에서 인식과 주행 모델을 비교하는 워크플로우. 모티프드라이브 공고의 기술 항목을 Mobius에서 검증할 수 있는 기능으로 정리. [Senior LiDAR](https://www.wanted.co.kr/wd/401190) · [Perception](https://www.wanted.co.kr/wd/401193) · [E2E/VLA](https://www.jobkorea.co.kr/Recruit/GI_Read/50442138)

### Scene에서 이어지는 작업

- [모델 선택과 비교](workbench-guide.md#검출-결과를-라벨로-저장하기)에서 현재 프레임의 실측 박스를 바로 검수한다. 녹화 전체에서는 같은 객체의 카메라 전환, ID 병합과 보간, 승인 라벨 내보내기를 같은 Scene에서 처리한다.
- 카메라 전환은 해당 트랙의 검출 근거를 확인하는 기능이다. 여러 추적기의 IDF1, 카메라 겹침과 누락을 비교하는 일괄 평가는 **Tools → Surround tracking**에서 실행한다.

## 스트라드비젼 주변 카메라 추적

[Algorithm Engineer 공고](https://stradvision.career.greetinghr.com/ko/o/166953)의 서라운드 비전, 자율주차·주행 추적 및 평가 도구 개발을 공개 데이터로 검증. [앱 사용법과 기준값](workbench-guide.md#스트라드비젼-서라운드-추적)

| 단계 | 범위 | 확인 기준 |
| --- | --- | --- |
| 구현·측정 | 카메라 단독·LiDAR 깊이 융합, KF·EKF·정차 보정 | [404프레임](experiments/surround-tracking.json)에서 거리별 IDF1, 누락, 정차 오차와 이동 중 속도 과소 추정 비교 |
| 구현·측정 | 차량 축 방향 | [1,262건](experiments/surround-axes.json)에서 L자 피팅·최소 면적 비교. 앞뒤 구분은 제외 |
| 구현·측정 | 차량 앞뒤 방향 및 저속 방향 유지 | [nuScenes Mini 10개 씬](experiments/stradvision-heading-slot-shape.json)에서 두 방식이 추정한 182건 중 반전 각각 5건. 현재 속도의 근거 없이 연속 추정한 35건 중 반전 6건. |
| 구현·측정 | DMPR-PS·VPS-Net 구획 및 점유 상태 | [PS2.0 전체 테스트 2,338장](experiments/parking-vision.json), [사선 방향과 빈자리 오판 비교](experiments/parking-vps.json) |
| 구현·측정 | 어안 카메라 탑뷰의 겹침 정합 검수 | [실제 4카메라 예제](experiments/parking-avm-alignment.json)에서 자동 대응점과 수동 지정점의 픽셀 차이 검수. 로컬 녹화에서 다음 프레임으로 연속 측정, 저장한 프레임 재검수와 CSV 복사 지원 |
| 구현·측정 | 어안 카메라 정합 구간 검사 | 카메라 쌍별 오프셋·촬영 시차·대응점 그래프. 보정 예제에 영상 이동을 더한 24프레임에서 공백 표시와 최대값 프레임 이동 확인 |
| 구현·측정 | ParkOcc 카메라·LiDAR 탑뷰 | [Scene 25 약 156초](experiments/parkocc-surround-alignment.json)의 32개 시점을 앱에서 준비. 원본 OCam 보정과 LiDAR 바닥 평면으로 합성하고 겹침 구간 검수 |
| 구현·측정 | LiDAR 근거가 있는 겹침 대응점 | [ParkOcc 32프레임](experiments/parkocc-surround-alignment.json)에서 바닥 반사점 근접 여부와 앞을 가리는 반사점 검사. 전체 후보와 비교하고 근거가 부족한 프레임은 그래프에서 공백으로 표시 |
| 구현·측정 | 바닥 높이 기준 LiDAR 2D 지도 | [ParkOcc 주차장 프레임](experiments/parkocc-surround-alignment.json)에서 높이 범위별 관측 바닥·장애물·미확인 셀을 카메라와 비교. 로컬 PGM·YAML 내보내기 검증 |
| 구현·측정 | 자세 기반 LiDAR 지도 누적과 높이별 선택 | [ParkOcc Scene 25](experiments/parkocc-surround-alignment.json)의 시작 높이와 지하 높이 지도 분리. 관측 프레임 수로 장애물 후보를 집계하고 녹화 궤적을 겹쳐 검수 |
| 구현·측정 | SegFormer 분할과 LiDAR 점유 격자 | [6개 카메라의 도로 관측과 장애물](experiments/surround-semantics.json), [404프레임의 lidarseg 대응](experiments/surround-lidarseg-all.json). 클래스별 누락·과검출 검수 |
| 구현·측정 | 차량 앞뒤 근거리 반사점과 도로 높이 검수 | [404프레임](experiments/stradvision-near-field.json)에서 범퍼 기준 높이와 주변 도로 평면 기준 비교. 뒤쪽 추가 1,354 → 248개, 누락 130 → 141개. |
| 구현·측정 | 실제 조향각과 휠 속도 기반 자전거·4륜 운동 모델 | [nuScenes Mini 전진 10개 씬](experiments/vehicle-motion.json)의 위치 RMSE, 종점과 방향 오차. |
| 구현·측정 | CAN 휠 오도메트리와 카메라·LiDAR 추적 결합 | [394프레임](experiments/surround-pose-tracking.json)에서 센서 시각별 보정, 기록 위치와 ID 성능 비교, 누적 위치 오차 분리 |
| 구현·측정 | 카메라 전환 중 ID 유지·변경·누락 | [동일 구간 모델 비교](experiments/surround-crossings.json). 주석 기반 15 m 전환 287건, CAN 공통 구간 281건. 양쪽 관측에 실패한 사례도 포함 |
| 구현·측정 | 인접 카메라의 겹치는 시야에서 ID 일치 검수 | [404프레임, 카메라 6쌍](experiments/stradvision-overlapping-cameras.json). 30 m에서 잘못된 병합 6 → 4건, 정상 병합 115 → 114건. 양쪽 영상과 촬영 시각 차이로 사례 검수 |
| 구현·측정 | 가시성 변화에 따른 ID 복구 | [가림 구간](experiments/surround-visibility.json)의 이전·이후 카메라 영상과 실제 관측 ID 비교. 누락 건수 별도 집계 |
| 구현·측정 | 카메라와 점군으로 추적 누락 구간 검수 | [앞뒤 실측을 이용한 오프라인 복원](experiments/nuscenes-gap-reconstruction.json). 검수본 44건 중 ID 변경 후보 2건. 채점 가능 36건에서 20 cm 이내 대응점 475/808개 → 565/808개. |
| 구현·측정 | 현재·직전 영상 색상과 운동 기반 ID 대응 | [Fusion HSV와 KF](experiments/surround-appearance.json)의 전환별 유지·변경·누락 검수. 30 m에서 유지 345 → 354건. 15 m에서는 전체 ID 변경 증가 |
| 구현·측정 | Fusion Link 오프라인 ID 연결 | [기존 KF와 연결 후 비교](experiments/surround-relink.json). 30 m 범위에서 정답 ID가 다른 연결 1건, 판정 불가 3건 |
| 구현·측정 | ParkRecon3D 연속 구획 추적 | [두 녹화 3,296프레임](experiments/parking-temporal.json)에서 단일·다중 프레임별 입구 검출 비교. ID와 점유 변화는 진단용 |
| 구현·측정 | 연속 BEV 주차면 방향과 입구 폭 검수 | [ParkRecon3D 3,296프레임](experiments/stradvision-heading-slot-shape.json), 4개 방식에서 대응된 형상 16,589건 확인. 각도 최대 오차 이동과 원본 라벨 표시. |
| 구현·측정 | Dragon Lake Parking 관측 공백 | [5,235개 구간](experiments/parking-gaps.json)에서 KF·EKF 비교. 차체 방향 기반 후진 추정 18개, 주석 궤적만 사용 |
| 구현·측정 | 주차장 영상 단독 운동 추정 | [3,294구간 중 1,545구간 정합](experiments/parking-motion.json). 휠·IMU와 비교, 최대 속도 차이 장면 검수 |
| 구현·측정 | 후진 중 검출과 ID 유지 | [nuScenes 전방 영상·CAN](experiments/reverse-tracking.json) 3개 씬, 후진 18프레임. 주차장 후진 장면은 전방 평가 대상이 없어 교차로·공사 구간을 포함. |
| 구현·측정 | 후진 중 측후방 포함 6방향 추적 | [3개 씬 732장](experiments/reverse-surround.json)에서 CAN과 6개 카메라 대응, 18개 후진 프레임의 KF·EKF 및 ID 검수. 주차장 씬 4프레임에서 28건 중 18건 대응. |
| 구현·측정 | 후진 조향과 차체 이동 범위 | [nuScenes 3개 씬](experiments/stradvision-reverse-maneuver.json)의 17건에서 직진·조향 유지·CAN 기록 재현을 비교. 1초 종점·방향 오차와 시점별 차체 윤곽을 후방 영상으로 검수. |
| 구현·측정 | 현재까지 수신한 영상과 센서만으로 주차면 입구 추적 | [3,296프레임](experiments/parking-causal.json)에서 단일 프레임 대비 추가 대응 1,125건, 대응 누락 1,014건. 입구별 검수와 초기화 확인 |
| 구현·일부 검증 | 직접 수집한 BEV 영상 폴더, 기어·휠·점유 정답 입력 및 후진 평가 | Data 1의 50프레임 가져오기, 무라벨 영상과 후진 분기 테스트. 실제 후진 중 주차선·점유 정답이 함께 있는 장시간 녹화 검증 필요 |
| 장비별 검증 | [macOS 전체 CPU 처리 시간](experiments/surround-profile.json), 관측 및 추적 p50·p95와 최대 메모리 측정 | Linux·임베디드 장비에서 동일 입력으로 메모리 사용량, 지연 및 처리율 비교 필요 |

## 기능별 완료 기준

기존 화면을 수정할 때도 기능 검증과 사용성 검증을 함께 진행한다.

- 처음 쓰는 사람이 예제나 기존 데이터에서 시작해 결과 확인까지 앱 안에서 이어갈 수 있는가?
- 현재 작업과 다음 동작이 눈에 띄고, 결과를 가리는 중복 정보와 고급 설정은 접혀 있는가?
- 입력이 없거나 맞지 않을 때 이유와 해결 방법이 보이는가? 다시 열거나 뒤로 이동해도 작업이 보존되는가?
- 실제 데이터로 기본 경로와 예외 상황을 확인하고 작은 창에서도 주요 동작과 결과를 볼 수 있는가?

## 완료

| 기능 | 구현·검증 범위 |
| --- | --- |
| 객체 누적과 가림 후보 검수 | 원본 트랙의 미승인 사본 또는 검수본에서 객체 점군 생성. 누락 구간을 앞뒤 실측 영상과 라이다 반사점으로 대조. nuScenes Mini 두 씬에서 검수본 219건을 160개 구간으로 분류하고 앞뒤 실측이 있는 39개 구간에서 세 시점의 영상 확인. [검증 범위](experiments/nuscenes-gap-review.json) |
| nuScenes 씬 처리 큐와 변경분 갱신 | 입력 검사·원본 LiDAR 검출·카메라 라벨과 트랙 검수를 씬별로 실행하고 완료 단계 재사용. 실제 Mini-val 788스캔·81키프레임에서 같은 입력은 6단계 전부 재사용. 첫 씬의 전방 카메라 보정 변경은 입력 검사와 라벨만 갱신했고, 투영 라벨 40개 변경·검출 및 다른 씬 보존을 확인. 중단·실패 재개, 결과 해시 검사, 승인 리비전 보존, 앱의 갱신과 카메라 검수·640px 배치 검증. [결과](experiments/scene-queue-mini-val.json) |
| 승인 라벨 학습 묶음과 변경분 내보내기 | 최신 프레임·트랙 승인본을 씬별 별도 묶음으로 저장. 실제 Mini-val 81키프레임에서 검증용 프레임 승인 박스를 한 씬에서 1개 → 2개로 바꿨을 때 해당 묶음만 새 버전으로 저장. 반복 실행에서 8단계 전부 재사용, 이전 묶음과 다른 씬 결과 보존, Python 학습 로더에서 묶음 재열기 확인. 트랙 묶음과 승인 없는 경우는 회귀 테스트로 검사. [실행 안내](workbench-guide.md#씬-처리-큐와-변경분-갱신) |
| CVPR 2026 SpatialRetrievalAD 지도 추론과 ablation | 원본 MapTRv2+Geo 24 epoch 가중치의 41,969,312개 파라미터 strict load. Mini-val 2씬·81프레임에서 원본 Chamfer mAP는 지리 입력 사용 89.94%, 같은 가중치에서 지리 입력 제거 14.10%. 원본 PyTorch pooling CPU 경로, 실제 재개·연속 출력 일치. 앱에 실제 LiDAR 점군과 score 0.5 이상 BEV 벡터 표시. 별도 카메라 전용 학습·전체 validation·CUDA 검증과 구분. [결과](experiments/maptrv2-geo-mini-val.json) |
| 벡터 지도 오류 검수 | MapTR 예측과 정답을 샘플 단위로 연결. 원본 Chamfer 코드, 0.5·1.0·1.5m 클래스 AP, 씬 필터와 누락·오검출 정렬, 같은 카메라·LiDAR 열기. nuScenes Mini-val 공식 지도 벡터 81프레임에 오류를 주입해 원본 평가 함수의 AP 9개와 대조. |
| Dataset lab | 강건 정합, sparse bundle adjustment, TSDF 메쉬, SIFT/ORB·원본 SuperPoint/LightGlue와 RGB-D 센서 보정. 소형 NeRF RGB/RGB-D와 Gaussian Splatting CPU 학습·저장 가중치 렌더, 분리 촬영 평가, 동일 픽셀 비교와 NeRF 밀도 메쉬 추출. 원본 3DGS 입력과 평가 카메라 내보내기. BOP 전체 꼭짓점 MSSD·MSPD·ADD·ADI를 원본과 대조. 작업 취소, 도구별 최근 결과, 결과 묶음 내보내기와 이동 후 재열기. [범위·사용법](DATASET_LAB.md) |
| 산업용 3D 시점 비교·누적 | RGB-D 결과에 마스크의 관측점·CAD 표본 저장, 정합한 점군의 CAD 표본 관측률·잔차 비교. XYZ-IBD 네 촬영에서 단일·센서 제외·전체 센서 합의의 가상 TCP 오차를 BOP 주석으로 채점. 고정 14개 BOP 입력 다운로드, CPU/CUDA 실행 선택과 센서별 결과 재검토. |
| 산업용 3D 자세 보정 검증 | PCL ICP로 다른 시점의 깊이를 맞춘 후 제외한 촬영 위에 CAD를 겹쳐 비교. XYZ-IBD의 세 센서에서 제외 시점 잔차, inlier 비율, BOP 위치·회전 오차 저장. [공개 RGB-D](https://xyz-ibd.github.io/) |
| 관절 자세 사이 설비 검사 | 관절각 선형 보간과 이동 한계로 가상 박스 간섭 검사. XYZ-IBD 부품 15의 후퇴 표본 90–100 mm 사이에서 10 mm 가상 박스와의 손목 접촉 재현. [실험 조건과 한계](DATASET_LAB.md#관절-자세-사이의-설비-접촉) |
| 가상 설비와 로봇 팔의 접촉 | 가상 기둥과 선반 두 개를 배치한 XYZ-IBD 실험에서 센서·접근·후퇴를 통과한 조건은 첫 후보 255건, 대체 후보 포함 264건. [접촉 위치와 관절 자세 검수](DATASET_LAB.md#가상-설비와의-접촉-검사) |
| 파지 후 가상 팔의 수직 후퇴 | 선택한 관절 자세에서 손목 방향을 유지하며 베이스 Z축으로 100mm 후퇴. XYZ-IBD의 센서·접근 통과 건 중 X=0.50m에서 313/315, X=0.72m에서 204/261건이 전 구간 표본을 통과. [후퇴 조건과 한계](DATASET_LAB.md#수직-후퇴-검사) |
| 로봇 접근 실패 시 대체 파지 | XYZ-IBD의 같은 촬영·부품·모델 안에서 두 센서가 고른 다음 자세로 변경. 가상 UR5e의 원점 X=0.72 m에서 접근 실패 87건 중 8건에 대체 자세가 있었고, 3건은 평가용 센서 검사도 통과. [원본 재검증](experiments/xyzibd-arm-alternatives.json) |
| 가상 로봇의 파지 접근 검사 | XYZ-IBD에서 센서 검사를 통과한 315개 조건 중 가상 UR5e 설치 위치에 따라 315건과 258건이 접근 검사까지 통과. 같은 후보의 센서 영상과 관절 자세 대조. [조건과 한계](DATASET_LAB.md#가상-로봇의-접근-검사) |
| 산업용 RGB-D 파지 후보 검수 | XYZ-IBD 21개 부품·4개 촬영에서 GG-CNN과 GG-CNN2의 후보를 평가. 두 센서로 삽입 깊이와 폭을 고른 경우 1,008개 조건 중 315건이 별도 센서 검사를 통과. 전체 점군으로 GraspNet 검사 6,945건 재현. [실험과 한계](DATASET_LAB.md#파지-후보의-센서별-검증) |
| 주행 데이터와 센서 정합 | KITTI Raw 연속 주행과 nuScenes 키프레임 준비 도구. 카메라·LiDAR 보정 행렬, 프레임 시간, ego pose 저장. KITTI 주행에서 카메라 투영 확인. |
| 앱의 세션 품질 검토 | 씬별 카메라·ego pose 시간차, 누락 센서 파일, 잘못된 보정·pose, 긴 LiDAR 간격을 확인하고 해당 스캔이나 영상으로 이동. KITTI 도심·주거·고속도로를 포함한 녹화 5개에서 검사. |
| nuScenes Mini 센서 시각과 투영 검증 | 10개 씬의 LiDAR 404스캔과 카메라 2,424장을 앱에서 검사. 시각 차이 P95 43.51ms, 최대 48.35ms. 원본 devkit 1.2.0과 공통 투영점 8,764,279개의 픽셀 좌표를 비교해 최대 차이 0.23px 확인. 경계 점 100개는 클리핑 차이로 별도 집계. |
| nuScenes 공식 3D 주석과 객체 ID 검수 | Mini 10개 씬의 404프레임에서 공식 박스 18,538개와 객체 트랙 911개를 연결. 원본 devkit 1.2.0과 LiDAR 박스 및 카메라 좌표 변환 111,228건을 대조. 앱에서 카메라 투영과 씬별 공식 ID를 확인하고 검수본을 저장. |
| 앱에서 nuScenes 원본 가져오기 | 원본 폴더와 릴리스·씬을 선택해 센서 키프레임, 보정, ego pose, 공식 객체 라벨과 트랙을 함께 연결. Mini 두 씬 81프레임·3D 박스 4,514개·객체 트랙 218개를 macOS 앱에서 가져와 검수 화면으로 확인. 동일 선택은 검수본을 포함해 재사용. |
| 앱에서 nuScenes 씬 검출과 공식 주석 비교 | 설치된 모델로 씬을 실행하고 누락·오검출 프레임에서 예측과 공식 주석을 같은 카메라로 전환. Mini `scene-0916`에서 CenterPoint tiny, 점수 0.35로 41키프레임과 카메라 246장을 처리. 로컬 precision 87.2%·recall 27.4%, 카메라 후보 692개. `scene-0103`은 중간 스윕을 포함한 389스캔에서 IDF1 52.9%. |
| nuScenes 씬 검수 결과 일괄 내보내기 | 승인 박스가 있는 프레임을 여러 개 선택해 LiDAR·카메라 원본, 센서 시각·보정, 승인한 3D 박스·카메라 투영, 모델 실행과 판정 이력을 저장. 묶음은 앱에서 다시 열고 Python 학습 코드에서 불러올 수 있음. |
| nuScenes 도로 구조 라벨 | Vision에서 공식 v1.3 지도 다운로드, 차선·도로 구분선·횡단보도·주행 가능 경계의 영상 투영과 BEV 검수. Mini 전체 10개 씬과 4개 지도 지역에서 404키프레임, 카메라 2,424장 처리. 0.25m 주행 가능 영역 PNG는 원본 devkit 지도 폴리곤의 셀 중심 판정과 404프레임 모두 일치. ego 기준 도로 벡터와 카메라 픽셀 라벨 출력. [공식 지도 형식](https://www.nuscenes.org/tutorials/map_expansion_tutorial.html) |
| 승인 객체와 도로 라벨 학습 묶음 | 프레임·트랙 승인본에 같은 촬영의 도로 벡터·카메라 투영·BEV 마스크 첨부. 도로 보고서와 마스크의 SHA-256을 남기고, 카메라 보정이나 대상 프레임이 다르면 내보내기 중단. Mini-val 두 씬의 검증용 승인본에서 7프레임·승인 박스 8개·카메라 42장 내보내기 및 이동 후 재열기 확인. |
| 도로 라벨과 승인 학습 묶음의 씬별 갱신 | 씬 처리 큐에서 지도 투영을 실행하고 승인 묶음에 첨부. Mini-val 두 씬 81키프레임에서 동일 입력 재실행 시 10단계 모두 재사용. 한 프레임의 전방 카메라 보정을 바꿨을 때 해당 영상의 도로 투영만 변경되고 두 씬의 검출과 기존 BEV 마스크가 유지됨. 다른 씬의 도로 라벨을 재사용해 새 승인 묶음도 생성. |
| nuScenes Mini 검출·트래킹과 카메라 후보 검수 | Mini-val 두 씬에서 CenterPoint tiny로 연속 788스캔 처리, 81키프레임을 공식 주석과 비교. 점수 0.35에서 전체 precision 87.4%·recall 29.7%, 보행자 recall 16.3%. 트랙 확인 3→2회와 유지 0.8→1.8초를 적용하니 IDF1 47.9→53.6%, 오검출 180→372, ID 변경 30회. 카메라 후보에서 자체 차량 박스 81개 제외 후 영상 면적의 80%를 넘긴 투영 275→0개. |
| LiDAR 오도메트리와 지도 | 앱의 LiDAR 작업 공간에서 ICP·GICP·NDT·KISS-ICP, LiDAR+IMU의 RKO-LIO·ESKF-LIO·Elevator-LIO 비교. 단일 녹화의 3D 점군 지도와 높이 조건을 적용한 2D 점유 지도 내보내기. Campus2는 MID-360과 IMU 7,057 스캔, 11분 46초 재생 사례. |
| 정적 지도 주석 평가 | nuScenes Mini 두 씬에서 원본·필터된 LiDAR를 공식 3D 박스와 대조. 점 단위 제거·보존율, 참조 적용 범위, 등가중 객체 집계와 제거된 점이 없는 이동 객체 수를 앱과 CSV에서 확인. |
| 객체 후보 라벨 | 앱의 CenterPoint 검출을 KITTI 주행에 실행하고 3D 박스를 카메라별 2D 후보로 투영. 시각 차이가 허용 범위 밖인 프레임은 제외. Viewer에서 영상과 3D 결과 검토. |
| 프레임별 3D 라벨 검수 | 박스 중심·크기·yaw·클래스 편집, 카메라 재투영, 승인·반려, 버전별 저장과 최근 검수본 복원. KITTI CenterPoint 후보와 Boreas Objects 공개 주석을 같은 편집 경로로 사용. |
| 긴 주행 예제 | KITTI 고속도로 540프레임·55.9초, Boreas 토론토 348프레임·71.9초와 284프레임·58.7초. Boreas는 구간별 공식 박스 192프레임과 주석 사이 실측 센서 프레임을 함께 연결. |
| 검출·트랙·ROI | 앱의 여러 지면 분리·검출 모델과 트래킹, 라벨 기준 성능 비교, 객체 하나를 잘라내는 3D ROI 수집. 월드 좌표 tracklet 내보내기와 관측·예측 구분. |
| 트랙 단위 검수 | KITTI 도심 52개와 고속도로 29개 트랙을 열어 ID 병합, 스캔 시각에 맞춘 월드 보간, 박스 승인 및 버전별 내보내기. Boreas 공식 박스 6,435개를 홀드아웃한 재현 시험에서 두 구간의 중심 오차 중앙값 3.7cm·8.2cm. |
| 실제 주행 트래킹 평가 | 앱에서 Boreas 두 주행 632스캔의 CenterPoint tiny 결과를 세 가지 추적 설정으로 비교. 공식 384스캔의 UUID 및 3D IoU로 원본 TrackEval HOTA·IDF1·CLEAR 계산. 보행자 ID 변경은 기본 대비 장기 유지에서 118 → 69회, 57 → 35회. 오검출은 증가. 표에서 ID 변경 전후 스캔으로 이동. |
| ID 변경 검수와 재평가 | 평가 행에서 변경 전후 박스를 열고 겹치는 관측의 반려 및 ID 병합, 버전 저장, 같은 정답으로 재평가. Boreas 차량 #151을 #42에 병합한 수정본에서 ID 변경 26 → 25회, IDF1 73.97 → 74.01%. |
| nuScenes 트랙 자동 라벨 검수 | 연속 788스캔의 결과에서 키프레임 기준 ID 변경 앞뒤를 연결. 같은 객체의 ID를 병합하고 누락 구간의 보간 박스를 승인. 검증용 수정에서 `scene-0103`의 IDF1은 52.94 → 53.22%, `scene-0916`은 43.47 → 44.07%. 승인 박스와 트랙 ID·관측 근거를 학습 묶음으로 내보내 재열기 확인. |
| nuScenes 트래킹 관측과 누락 검수 | 기존 연관 알고리즘으로 81키프레임의 공식 주석을 채점. LiDAR 점 수와 6카메라 가시성 등급별로 실측 검출 996건, 예측 유지 167건, 누락 1,932건을 분리. LiDAR 0점 주석 429건은 별도 집계하고, 사례에서 원본 주석과 검출 박스로 이동. [nuScenes 가시성 정의](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md#visibility) |
| LiDAR 누적 관측 비교 | 앱에서 nuScenes Mini·Occ3D 준비, 단일·최대 5개 스캔 비교, 6카메라 투영, 클래스별 관측률 검수. [검증 81프레임](experiments/occ3d-lidar-coverage.json)에서 관측률 16.75% → 35.22%, 빈 공간과 충돌한 복셀 4,441 → 36,953개. |
| 객체 이동에 따른 잔상 검수 | nuScenes의 차량·보행자 정답 자세로 과거 LiDAR 점 보정. 두 검증 씬에서 빈 공간과 충돌한 복셀 36,953 → 21,243개. 변화가 큰 프레임 탐색과 16 m 확대 비교. 별도 CenterPoint tiny 추적 결과를 적용하면 26,148개. 새 충돌 2,271개를 집계하고 가장 많이 생긴 프레임으로 이동. [동일 조건 비교](experiments/occ3d-lidar-coverage.json). |
| 외부 인식 결과 가져오기 | nuScenes 토큰으로 3D 검출 박스, BEV 벡터 지도, Occ3D voxel을 연결. 고정된 좌표 변환과 카메라 관측 범위의 occupancy IoU를 테스트로 검증. |
| BEVFormer-Tiny 원본 CPU 기준선 | 2026-12-13 Ubuntu에서 공식 24 epoch 가중치와 원본 v1 소스로 `mini_val` 81프레임·6카메라를 실행. 공식 devkit mAP 26.56%·NDS 32.79%, 8스레드 forward 평균 1.85초·p95 1.90초. 앱에서 첫 프레임의 예측 박스와 실측 LiDAR를 함께 확인. 입력·모델·출력 해시와 런타임을 저장. CUDA와 전체 `val` 평가는 후속 검증. |
| 카메라 단독 3D 검출 검토 | BEVFormer의 표준 nuScenes 결과를 앱에서 직접 열어 81프레임의 공식 주석과 비교. 동일 예측·녹화 해시를 가진 devkit 평가를 연결해 mAP·NDS 표시. 차량 누락·보행자 오검출 숫자에서 사례 이동, 공식 주석 전환, MEGVII LiDAR 결과와 나란히 비교를 실제 앱에서 확인. 640px 창 배치와 기존 LiDAR·융합 보고서 호환성을 검증. |
| 비교 확장 시 평가·모델 선택 유지 | 단일 모델에 연결한 공식 점수를 유지하며 다른 센서 조합을 비교에 추가. 같은 녹화의 프레임·예측 해시·센서 조합·공식 평가 범위를 대조하고, 기존 모델 선택과 보고서 원본을 보존. BEVFormer 81프레임에서 MEGVII LiDAR 결과를 추가한 뒤 카메라 점수가 유지되는 것을 앱에서 확인. |
| 같은 센서 모델·체크포인트 비교 | 카메라·LiDAR·융합 각각에서 같은 센서 조합의 두 예측을 비교. 모델 이름·예측 해시별 공식 점수·씬 및 클래스별 누락·오검출 검수 유지. BEVFormer 학습 전후 81프레임의 mAP 26.56% → 25.51%, NDS 32.79% → 31.17%와 검증 실패 사례를 실제 앱 및 640px 창에서 확인. |
| BEVFormer 원본 학습 경로 | 공식 Mini 학습 323프레임·8개 씬과 검증 81프레임·2개 씬의 분리 검사. 원본 증강·손실·AdamW·스케줄·MMCV runner로 CPU 4회 갱신, 실제 파라미터 변경과 옵티마이저 체크포인트 저장·해시 확인 후 전체 Mini-val 재평가. mAP 25.51%·NDS 31.17%로 초기 가중치보다 낮았으며 성능 향상으로 집계하지 않음. 원본 24 epoch 학습과 CUDA 검증은 남음. |
| MonoIA 원본 Perspective 검출 | CVPR 2026 원본 코드·공식 KITTI Val 가중치·내부 보정 임베딩을 고정하고 CPU 참조 attention으로 실제 3프레임 실행. 첫 프레임에서 예측 박스 7개를 출력하고 KITTI 카메라 박스를 LiDAR 좌표로 변환해 Studio 장면으로 저장. 불확실성 순위 점수의 원본 값과 코드·입력 해시를 보존. KITTI 전체 평가와 CUDA 수치 대조, 미공개 nuScenes 설정은 후속 범위. |
| SpatialRetrievalAD 원본 지도 입력 | 고정된 지리 데이터의 위성 지도 4장·파노라마 116장 확보. 원본 NuGeo SDK로 Mini 위성 조각 404장과 거리뷰 2,190장 생성, 원본 MapTRv2+Geo 변환·병합기로 학습 323개·검증 81개 입력 생성. 씬 분리·보정 행렬·결측 상태·입출력 해시 검사. CUDA 모델 추론·학습과 지도 AP는 아직 미검증. |
| Occ3D 정답 입력과 관측 voxel 검수 | 공개 재배포본을 리비전·SHA-256으로 고정하고 Mini 404개 원본 형식 NPZ 추출. 모든 프레임의 LiDAR 시각·ego pose, 6카메라 시각·내외부 보정·영상 이름을 원본과 대조. 200×200×16 격자와 가시성 마스크 검사. 첫 검증 프레임의 관측 정답 voxel 12,601개를 앱에 표시. 원저자 파일과 바이트 일치는 미확인, 모델 추론·학습·mIoU는 후속 범위. |
| 버전·영향 범위 계산 | 입력 파일, 시간, 보정, pose, 지도, 검출 및 라벨 버전을 씬별로 기록. 바뀐 입력에 따라 다시 처리할 씬과 단계를 출력. |
| 기록 기반 Planning 비교 | KITTI/nuScenes pose에서 미래 궤적 생성. 씬을 분리해 멀티카메라 공동학습 기준선과 등속 비교. Alpamayo 2 Edge 출력 파일 가져오기. 동일한 프레임의 ADE·FDE, 속도 구간별 오차와 가장 크게 뒤진 프레임을 보고서로 출력. |
| 주행 단위 교차 검증과 궤적 검수 | KITTI Raw 여섯 주행의 1,202프레임에서 매번 평가 주행 전체를 학습에서 제외. 3초 ADE는 등속 2.36m, 카메라 직접 예측 19.59m, 카메라 잔차 예측 3.57m. 정지 진입과 재출발은 각각 2개 연속 구간, 좌우 회전은 각각 5개 구간으로 분리. Vision의 Trajectory analysis에서 동작별 점수표, 원본 카메라와 기록·예측 궤적을 확인. |
| nuScenes Mini 6카메라 궤적 비교 | 평가할 씬 전체를 학습에서 제외하는 방식으로 10개 씬의 339프레임 평가. 3초 ADE는 등속 1.35m, 카메라 직접 예측 8.39m, 카메라 잔차 예측 2.19m. 재출발은 1개 구간 2프레임. 정지·재출발·정차·좌우 회전의 검수 사례를 Vision에서 열 수 있음. |
| 주행 궤적 입력 비교와 정차 중 이동 검수 | 과거 1.5초의 ego 위치·회전·속도와 카메라 추가 효과를 동일한 잔차 모델로 비교. 3초 ADE는 nuScenes Mini 305프레임에서 등속 1.07m, 움직임만 1.02m, 움직임과 카메라 2.60m. KITTI Raw 6개 주행 1,104프레임에서는 2.30m, 5.11m, 6.94m. 앱에서 조건별 ADE/FDE와 정차 중 이동을 확인. |
| KITTI 정차·재출발 추가 검증 | 0018·0051·0084의 전체 1,091프레임을 추가해 9개 주행에서 2,063프레임 평가. 3초 ADE는 등속 1.83m, 움직임만 3.17m, 움직임과 카메라 4.30m. 재출발 5개 구간 79프레임에서는 1.69m, 1.49m, 2.97m. |
| NAVSIM 입력 검증 | 원본 NAVSIM v2를 서브모듈로 고정. 두 단계의 토큰과 rear-axle 좌표·시간·heading 검사, 원본 Trajectory 형식 생성. 원본 PDM 제어기로 합성 직선·곡선 추종 검증. |
| NAVSIM 앱 내 학습 | Vision → Tools → Driving models → Train a planner. CPU 환경 준비·학습·모델 재검증·오차 검수. Mac에서 차량 상태 모델 100 epoch, 검증 533장면과 오차 사례 8개 확인. 카메라 모델은 실행 경로와 인자를 테스트했고 실데이터 학습은 별도 실행 기록 참조. [앱 실행 기록](experiments/navsim-studio-mini-training.json) |
| NAVSIM 원본 모방학습과 저장 모델 검증 | OpenScene Mini의 원본 분할에서 학습 44로그·2,482장면, 검증 10로그·533장면 분리. 원본 EgoStatusMLP·feature/target·Lightning·Adam·L1으로 CPU 100 epoch·3,900회 갱신. 4초 ADE/FDE는 등속 1.07/2.54m, 모델 0.51/1.33m. 저장한 체크포인트로 원본 로그에서 533개 예측을 정확히 재현. 원본 지도·객체와 실패 사례 12개를 앱에서 검수. 카메라 공동학습·폐루프/RL·VLA와 구분. |
| NAVSIM 원본 카메라·플래너 공동학습 | 원본 Latent TransFuser 전처리·모델·손실·Adam으로 학습 57장면·별도 기록의 검증 51장면, CPU 8회 갱신. 영상 인코더·궤적 헤드의 실제 gradient와 파라미터 변경 확인. 공개 가중치 ADE/FDE 0.762/1.865m → 1.327/2.895m로 악화. 저장 모델의 51개 예측 정확 재현, 원본 카메라 입력·학습 전후 궤적·악화 사례를 앱에서 검수. 전체 학습·EPDMS·RL·VLA와 구분. [결과](experiments/navsim-mini-joint-training.json) |
| VLA 후보와 설명 검수 | 앱에서 Alpamayo 2 Edge의 궤적 텐서와 동반 텍스트를 같은 후보 인덱스로 가져오기. 기록 궤적·등속 기준선과 ADE/FDE 계산. nuScenes 실제 영상과 기록 궤적 두 사례에 검증용 후보와 텍스트를 넣어 선택과 시간 정합 검사. [원본 출력 형식](https://github.com/NVlabs/alpamayo2-edge/blob/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e/src/alpamayo2_edge/inference.py) |
| DriveMA 행동·궤적 검수 | 공식 Waymo 검증 주석 479건과 원본 평가 함수 사용. 등속 기준선의 5초 ADE/FDE 4.41/9.01 m와 RFS 7.06을 앱에서 확인. 모델 JSONL의 행동·궤적 일치율과 동일 장면의 기준선 비교. 원본 2B CUDA 실행 경로 추가, 실제 가중치 추론은 CUDA 환경과 Waymo 영상 필요. [DriveMA](https://github.com/Tsinghua-MARS-Lab/DriveMA/tree/de20e6c64878bc3413d26d69362c3be9b3a91533) |
| 점유 예측 오류 민감도 | 원본 OccStress의 누락·자세 오차와 채점 함수로 실제 nuScenes Mini의 기준 시점 16개, 미래 6개씩 비교. 3초 점유 IoU는 정상 70.55%, 현재 프레임 강한 누락 47.04%, 최근 두 프레임 강한 누락 44.23%. 앱에서 점수와 격자 차이 확인. [OccStress](https://github.com/InSAI-Lab/OccStress/tree/2cd4a954acf0ee534e27ad5ff5b54d1fc437e28d) |
| LO-World 점유·LiDAR 예측 | 원본 6프레임 모델 가중치 645개 텐서를 엄격히 로드하고 Mac CPU에서 두 nuScenes 씬의 24개 미래 프레임을 생성. 3초 점유 IoU는 월드 고정 68.86%, 기록 이동 조건 70.43%, 등속 이동 조건 65.26%. 생성 격자와 실측·생성 점군을 앱에서 비교. [LO-World](https://github.com/lzzzzzm/LO-World/tree/1221014aa69ce526d9e0684d7c1863b5a77a9a79) |
| NAVSIM v2 공식 warmup | 220개 모두 공식 평가. EPDMS는 등속 0.185, EgoStatusMLP 0.133, 전방 카메라를 두 단계에 사용한 Latent TransFuser 0.274. 누락된 원본 전방 영상은 공식 OpenScene 아카이브에서 확보. |
| 공개 NAVhard 그룹 평가와 앱 검수 | 원본 두 시점과 연결된 후속 장면을 단위로 데이터 준비, 두 단계 추론 및 공식 평가. 라스베이거스·피츠버그·보스턴 세 그룹 66개에서 EPDMS는 등속 0.418, EgoStatusMLP 0.152, Latent TransFuser 0.145. 원본 전방 영상·BEV 궤적·감점 내역을 Vision의 NAVSIM 검수 창에서 확인. |
| NAVhard 후속 장면의 가중치 검수 | 3개 모델에서 후속 장면 60개의 공식 가중치와 EPDMS 기여도를 추출해 기존 채점 결과와 일치 확인. Latent TransFuser의 보스턴 후속 장면 하나는 가중치 99.97%, 장면 점수 0.375, EPDMS 손실 0.104. 앱에서 모델별 하위 점수와 연결된 1단계 장면 확인. |
| Waymax 반응형 폐루프 | 원본 Waymax 소스와 격리 Python 환경을 앱에서 준비, 공식 TFRecord 예제나 로컬 Waymo Open Motion 파일 사용. 자차 제동 입력을 공유한 기록 재생·IDM 교통을 스텝별 비교하고 박스 겹침·도로 이탈 검수. CPU로 예제 6개·42스텝을 실행해 기록 재생의 주변 차량 변위 0m, IDM의 최대 변위 5.56m 확인. [원본 Waymax](https://github.com/waymo-research/waymax/tree/a64dfec9be8576b60d9cecc94f406d9812d4a7d0) |
| V-Max 원본 PPO 학습·폐루프 검증 | 앱에서 원본 환경을 준비하고 Waymo 장면 ID 기반 분할, 원본 PPO 학습, Expert·초기·최종 체크포인트의 검증을 실행. 원본 예제 학습 4장면에 CPU 192스텝·6회 갱신. 검증 2장면에서 Expert 2/2 완료, 두 PPO 체크포인트 모두 0/2 완료. 결과와 주행 궤적을 앱에서 검수. [원본 V-Max](https://github.com/valeoai/V-Max/tree/a0c1b8e1a24817c9d741b38f8299957b1b532176) |
| DUFOMap 정적 지도 벤치마크 | 앱에서 KTH 공개 예제 6종 다운로드와 원본 DUFOMap·KTH 평가 실행. KITTI 00 예제 141스캔에서 정적 점 보존율 97.96%, 동적 점 제거율 98.72%. 평가 점 17,362,230개의 판정을 독립 대조. 오분류 점군과 정적 지도를 같은 좌표에서 검수. [KTH 평가](https://kth-rpl.github.io/DynamicMap_Benchmark/evaluation/) |
| 재방문 배경 검증 | [Boreas 두 주행 25개 구간](experiments/boreas-background.json)에서 과거 점만으로 생성한 표면을 다른 날짜의 관측과 대조. 반복 관측·빈 공간 확인에 따른 복원율과 충돌 비교. |
| 가려진 배경 복원 | KITTI 00의 8개 구간에서 과거 10개 스캔으로 생성한 후보를 이후 5개 스캔으로 검증. 기준 복셀 2,593개 중 전체 누적 2,005개, 반복 관측 1,422개, DUFOMap 2,001개 복원. 빈 공간과 충돌한 후보는 각각 598·64·516개. [실행과 판정 기준](workbench-guide.md#가려진-배경-복원-검증) |
| 카메라·LiDAR 궤적 비교 | nuScenes Mini 10장면·227개 구간의 3초 예측. 카메라 6대와 LiDAR를 결합한 ADE 0.970 m, 카메라 입력 0.960 m. 모두 과거 움직임 포함. 정차 오차와 LiDAR 추가 전후 사례를 앱에서 검수. 추가 과제는 센서 피드백을 받는 폐루프 평가 |
| KITTI Raw 센서 융합 검증 | 9개 주행 1,047구간. 위치 품질 필터·제외 내역, 정차 편차와 재출발의 저속 보정 전후 비교. 필터 적용 시 재출발 38구간의 오차 증가 확인. 다른 주행에서 저속 보정과 재출발 시점 검증 필요 |
| [센서 융합 신경망 공동학습](workbench-guide.md#카메라lidar-융합-신경망-학습) | 원본 NAVSIM TransFuser GPT 블록과 Studio 인코더·예측부를 주행별로 학습. CPU에서 nuScenes Mini·KITTI Raw 1,214프레임과 Waymax 자차 주행 53구간 검증. 기존 융합보다 높은 오차. 영상 일반화와 미사용 주행 검증 필요. |
| [카메라·LiDAR 센서 피드백 주행](workbench-guide.md#센서-피드백-주행) | 기록된 교통에서 Waymax로 자차를 이동하고 센서 재투영 후 재계획. nuScenes Mini 21구간과 KITTI Raw 32구간에서 4가지 입력·보정 조건 비교. 재투영 융합은 각각 10구간과 8구간 완주. |
| 원본 IDM·PDM 폐루프 비교 | Waymax 첫 6장면에서 Expert·IDM·PDM 각 5장면 완료, 같은 한 장면에서 차량 박스 겹침. PDM 후보 15개와 선택 경로의 4초 미리보기, 제동 우선 여부 표시. 기록 기반 경로 사용 |
| 주행 정책 학습 조건 비교 | V-Max 원본 BC-SAC로 모방학습 80회와 모방학습 40회·SAC 40회를 동일한 첫 체크포인트에서 비교. Waymo 검증 두 장면에서 두 정책 모두 도로 이탈 1건, 차량 박스 겹침 1건. 공통 구간 ADE와 겹친 차량 ID를 표시하고 첫 이벤트 직전 1초를 재생. [정책별 결과](workbench-guide.md#v-max-폐루프-주행-정책-비교) |
| STRIDE-QA 원본 공간·시간 추론 평가 | 실제 전방 카메라 4구간의 20개 질문. Qwen3-VL 2B 4-bit MLX에서 마지막 한 장과 과거 포함 네 장을 비교. 거리·방위 허용 오차 통과 2/32와 3/32. 모델 응답·표시한 물체·참조값을 앱에서 확인. [STRIDE-QA Bench](https://github.com/turingmotors/STRIDE-QA-Dataset/tree/main/benchmarks/STRIDE-QA-Bench) |
| Occ3D 미래 점유와 ego 경로 기준선 | Mini 검증 2씬·96개 예측에서 ego 좌표 복사, 월드 좌표 복사, 과거 4프레임, 관측 트랙으로 움직인 격자를 비교. 3초 점유 IoU는 월드 좌표 복사 55.30%, 과거 4프레임 67.98%. 트랙 보정의 차량·보행자 계열 IoU는 1초에 36.11% → 37.46%, 3초에 21.13% → 20.71%. 앱에서 가시성·IoU·ego 오차와 같은 시점의 예측·실측을 검수. [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D) |
| 오도메트리 비교와 오차 검토 | 준비된 씬을 앱에서 연속 재생. KITTI 도심 120스캔과 고속도로 360스캔에서 ICP·GICP·NDT의 APE/RPE를 OXTS와 비교. 오도메트리 리포트에서 오차가 큰 프레임의 스캔과 영상으로 이동. |
| 앱의 오도메트리 평가 | 같은 씬의 Mapping CSV를 선택해 원본 evo로 APE, 이동·회전 RPE 계산. 방식별 성공 스캔 수와 공통 스캔 수를 표시하고 오차가 큰 스캔으로 이동. Boreas 두 주행의 GICP·RKO-LIO 내보내기로 검증. |
| 루프 승인, 6DoF 궤적 최적화와 지도 재구성 | 앱에서 재방문 후보 승인·반려와 버전 저장. KITTI 매핑 구간 2개·226 pose를 연결해 동일한 스캔과 복셀 크기로 보정 전후 3D 지도를 재구성. 평균 루프 잔차 4.8cm → 2.2cm, 독립 OXTS 위치 APE RMSE 16.5cm → 20.9cm. |
| 루프 제약별 영향 검수 | 승인한 제약을 하나씩 빼고 다시 풀어 제외한 제약의 잔차, 궤적 변화량, 독립 기준 APE 변화를 표시. KITTI에서 후보 8번을 제외한 비교의 위치 APE RMSE는 20.9cm → 16.3cm. 결과에서 해당 스캔의 겹침으로 이동. |
| 재방문 검색과 스캔 검수 | 앱에서 원본 InLiER v1.2.1 설치, GICP 궤적 생성, 스캔별 후보 정합 전후 비교, 승인·반려 저장 및 재개. [KITTI·Boreas 검증](experiments/inlier-revisit-search.json)에서 근접 정차와 재방문을 구분. 주거지 발췌 구간의 일치율은 4/86으로 낮음. |
| 재방문 누락 원인 검수 | [시야 중첩·방향·정합 오차](experiments/inlier-overlap.json). KITTI 주거지 누락 75시점 중 유사 시야 12개, KITTI Odometry 06 연속 주행에서는 60시점 중 53개. 인접 위치 검증으로 06번에서 215 → 271/275시점 일치. |
| 재방문 누락 단계 검수 | 원본 InLiER 검증 기록과 독립 기준 자세를 대조. Search details에서 단일·누적을 같은 기준으로 비교. KITTI 주거지 3장 누적 누락 75시점 중 검증 대상 제외 50, 기하 검증 실패 14, 최소 점수 미달 11. |
| InLiER 단일·누적 스캔 비교 | 같은 GICP 궤적에서 과거 스캔을 현재 좌표로 누적. 공백 2곳에서 누적 초기화. KITTI 주거지 일치 시점 4/86 → 11/86(3장), 9/86(5장). 고속도로 249시점에서 단일·3장 모두 오경보 없음. [비교 기록](experiments/inlier-causal-submaps.json) |
| Boreas 다중 세션 정합 예제 | 2020년 11월 275스캔과 2021년 7월 250스캔의 약 220m 중첩 구간을 GICP로 매핑. InLiER 점수와 양쪽 스캔 간격 1.4초 기준으로 14개 제약 선택. 평균 루프 잔차 13.5cm → 1.25cm, 공통 ENU 위치 APE RMSE 약 1.45m. 60cm 복셀로 두 지도 재구성. |
| 3D 지도 버전 재열기 | 초기·최적화 PCD와 사용한 pose graph를 한 버전으로 저장. 앱에서 이전 버전의 지도와 당시 궤적을 재열기. 기존 PCD 비교도 열 수 있음. |
| 3D 지도 변경분 자동 갱신 | 씬 처리 큐와 Pose graph에서 다시 계산할 지도 선택. Boreas 525스캔을 공유하는 그래프 두 개로 최초 두 지도 생성, 동일 입력에서 두 지도 재사용, 한 그래프를 GNSS 보정본으로 바꾼 뒤 해당 지도만 새 버전으로 저장. |
| 포즈 그래프 상대 오차 평가 | 저장한 그래프를 다시 열어 독립 기준에서 고른 동일 5m 스캔 쌍으로 원본 evo 실행. Boreas 두 주행에서 쌍 266개와 241개 평가. 이동 RPE RMSE는 13.3cm → 12.9cm와 12.7cm → 13.1cm, 회전 RPE는 두 주행 모두 소폭 증가. |
| GNSS 위치 제약과 단절 검증 | Boreas 원본 GSOF 수신기 위치 53개와 기기 설정의 안테나 오프셋 사용. 휠 펄스로 11월·7월의 서로 다른 시각 표기 확인. 8초씩 16개 관측을 가린 배치 최적화에서 단절 시작–끝 이동 오차 70 → 21cm, 78 → 35cm. 단절 구간 절대 RMSE는 1.47 → 1.57m, 1.49 → 1.47m. 앱에서 결과와 3D 지도 재구성 확인. |
| Boreas 도로 주행의 LiDAR·IMU 오도메트리 | 앱에서 설치 가능한 두 주행에 원본 IMU 11,727개와 525스캔의 점별 시각·센서 보정 연결. RKO-LIO에서 523개 자세 산출. GICP 대비 위치 APE RMSE 1.44m → 9.2cm와 1.44m → 8.8cm, 5m 회전 RPE RMSE 0.072 → 0.108°와 0.085 → 0.101°. |
| RKO-LIO 다중 세션과 GNSS 비교 | 루프 14개로 연결한 523개 자세의 공통 위치 APE RMSE 37.5cm → 11.4cm. GNSS를 추가한 8초 단절 시험의 시작–끝 이동 오차는 13.4 → 28.5cm와 14.9 → 39.2cm로 증가. |
| 점군에서 움직이는 객체 분리 | 스캔 시각에 맞춘 관측 트랙의 움직임으로 해당 3D 박스 안 점을 제거. KITTI 도심 120프레임에서 320,723점을 제외한 별도 기록을 생성해 앱에서 매핑. |
| 검수 트랙 기반 정적 지도 비교 | 앱에서 트랙 수정본으로 필터링한 녹화를 열고 동일 자세·복셀의 원본·필터 지도를 전환. Boreas 348스캔 중 346개에서 2,202,060점 제외. 공개 차량·보행자 박스 기반 검증에서 이동 점 80.75% 제거, 정지 점 99.80% 보존. |
| 3D 머신 비전 · 시점 간 자세 비교 | FoundationPose 자세를 Hand–eye로 로봇 베이스에 변환하고 정지 부품의 위치·회전을 촬영 시점별로 비교. PhoCaL 4프레임에서 3개의 일치 그룹과 회전이 약 120° 다른 1개 결과를 확인. |
| 3D 머신 비전 · 대칭 부품의 가상 TCP 검수 | BOP의 이산·연속 CAD 대칭으로 최대 위치 편차와 최대 회전을 계산하고 점군에 기준·대안 TCP 표시. ITODD 부품 12의 실제 깊이 영상에서 30 mm 가상 TCP 오프셋의 최대 위치 편차 60 mm, 최대 회전 180° 확인. |
| 객체 좌표계 점군 누적과 Mini 다운로드 | 앱에서 공식 nuScenes Mini 다운로드·취소·이어받기 및 씬 가져오기. 검수 JSON으로 객체 내부 실측 점을 좌표 정렬·복셀 누적하고, 단일 관측·누적 점군과 동일 pose의 원본·필터 지도를 다시 열기. Ubuntu CPU 기준선 788스캔, 카메라 키프레임 81개에서 실측 객체 146개·150,214복셀. 같은 입력으로 PCD 바이트 재현과 원본 점 인덱스 확인. 트랙 결정은 unreviewed로 유지. [원본 점의 클래스 일치율](workbench-guide.md#검수-트랙의-객체-점군-누적)과 누락 구간의 객체 ID를 별도로 검사. |
| 객체 관측 누락의 LiDAR 레이 검수 | 예측·보간·빈 추출 구간의 박스 앞·안·뒤에서 돌아온 점을 색으로 표시. nuScenes Mini 두 씬의 219건 중 전경 우세 58건, 혼합 153건. 화면에 넣은 반환점 11,332개를 원본 스캔 인덱스와 대조. |
| 객체 형상의 반복 관측과 별도 스캔 평가 | 다른 스캔에서 6cm 이내에 반사점이 있는 72,460복셀을 따로 저장. 마지막 실측 스캔을 제외한 94개 트랙의 공통 평가에서 7,797복셀 중 전체 누적 2,607개, 반복 관측 829개가 6cm 이내. |
| 차량별 라벨 검수 | [검수 초안과 승인 리비전](workbench-guide.md#차량-라벨-검수) 분리. 원본 스캔의 위·옆 투영을 대조하고 방법별 승인·유지 건수 저장. nuScenes scene-0103에서 검수 UI 테스트 후 79개 트랙 재처리. 실제 검수 시간 단축은 미측정. |
| 별도 주행과 검수 비용 비교 | [scene-0655 차량 57개 트랙](experiments/vehicle-alignment-0655.json)의 마지막 스캔 형상 및 공식 박스 오차 측정. [검수 시간과 수정량 비교](workbench-guide.md#차량-라벨-검수-시간과-수정량-비교)에서 같은 프레임의 원본·보정안을 가려 제시하고 수정·건너뛰기·집계·별도 저장 확인. |
| 차량 라벨 검수의 카메라 교차 확인 | scene-0655 차량 6대의 두 시작 조건에서 영상 12회 표시 확인. 동기화된 영상에 박스와 전면 중앙을 투영하고 채점 후 공식 박스와 비교. 검수 시간에서 영상 로딩 구간 제외. |
| 누락 구간 복원점의 카메라 교차 검수 | Mini 두 씬 36건의 실측점 808개를 공식 객체 ID와 원본 스캔에서 독립 대조. 같은 곳에서 원본·보간 자세의 점별 20 cm 대응 전환. scene-0916 차량 #91에서 39/64 → 56/64. |
| 차량 앞쪽 관측점 비교 | [scene-0655 검수 조건 12건](experiments/vehicle-returns-0655.json)의 원본 스캔으로 깊이 분류와 13,075회 투영 좌표 대조. 최대 차이 0.000061 px. 가림 정답과의 정확도는 미측정. |
| 검수 후 공식 자세·수정량 비교 | [scene-0655 제안 416건 중 385건](experiments/vehicle-study-quality-0655.json)에서 수정 전후 중심·차체 축·방향 오차 계산 검증. 점군 위 공식 박스 대조 및 150° 초과 방향 오류 이동. 실제 검수자 실험은 미실시. |
| 차량 트랙 자세 정합 | nuScenes Mini 차량 트랙 78개에서 PCL ICP와 원래 자세를 비교. 정차 조건을 만족한 16개 트랙의 공식 주석 122건에서 방향만 보정하면 중심 오차는 유지되고 평균 축 오차는 2.56°에서 1.85°로 감소. [실행 방법](workbench-guide.md#차량별-자세-정합과-검증) · [장면별 결과](experiments/vehicle-alignment-mini-val.json) |

## 진행 중


- **앱 내 BEVFormer-Occ 실행 경로**. 전용 Python 환경·CAN bus 로그 연결, 원본 버전·가중치 확인, 중간 프레임 검수 및 재개 지원. 앱에서 원본 모델을 끝까지 실행하는 검증은 남아 있다. 아래 수치는 기존 원본 실행 결과다.
- **원본 Occupancy 모델 평가와 실시간 검수:** CVT-Occ의 BEVFormer occupancy 24 epoch 기준선 63,251,664개 파라미터를 strict load하고 실제 Mini 카메라로 200×200×16 예측 생성. 전체 Mini-val 2씬·81프레임 camera-visible nonfree mIoU 33.81%. 실제 첫 2프레임의 시간 특징 저장·재개 결과가 연속 실행과 예측·원본 confusion matrix까지 일치. 관측 voxel 10,536,444개의 confusion matrix를 독립 대조했다. [전체 결과](experiments/bevformer-occ-mini-val.json). 앱에 예측·정답·오류, 원본 6카메라, 클래스별 IoU와 새 결과 자동 갱신을 연결. 원본 구현·가중치 고정 및 데이터 재배포 출처는 [실행 안내](workbench-guide.md#원본-occupancy-추론과-진행-중-결과-검수)에 기록. CUDA·학습·최신 Occupancy 모델과의 비교는 남아 있다.

KITTI 도심·주거 도로 각 120프레임에서 카메라 네 대와 LiDAR의 시각 차이를 확인. 20ms 기준 초과는 도심에서 카메라 한 건과 ego pose 27건, 주거 도로에서 0건. 카메라 학습은 도심, 궤적 평가는 주거 도로의 3초 미래가 있는 91프레임에서 수행. ADE는 등속 1.78m, 카메라 직접 예측 9.79m, 카메라 잔차 예측 2.03m.

## 예정

| 우선순위 | 구현할 기능 | 완료 기준 |
| --- | --- | --- |
| P1 | **정밀 ego pose와 다중 세션 지도**. 독립 LIO/융합 백엔드, GNSS/RTK 요인, IMU·LiDAR deskew 및 시간 보정. 재방문 후보, 수동 loop 승인, 오프라인 pose graph 최적화. | 같은 경로를 재방문한 주행을 하나의 지도에 정합. 기준 pose가 있는 구간의 ATE/RPE와 GNSS 단절 구간 drift, 최적화 전후 오차를 함께 비교. |
| P1 | **사람의 차량 라벨 검수 실험**. 독립 주행에서 보정 방법별 수작업량과 최종 자세 품질 비교. | 동일 검수자의 원본·보정안 완료 쌍별 수정 건수와 소요 시간, 공식 박스 대비 최종 오차 비교. 자동 UI 입력은 제외. |
| P1 | **벡터·3D occupancy 모델 비교 검증**. 원본 모델의 전체 validation·CUDA 결과를 동일 장면에서 비교. | 벡터 AP·가시 영역 occupancy mIoU, 카메라 투영 품질과 가려짐 구간을 기록. |
| P2 | **멀티뷰 3D 인식 학습 실험**. 멀티카메라 BEV 및 perspective-view 검출 비교. Backbone·scene representation·시간 정보 유무에 따른 ablation. | 동일 nuScenes validation에서 NDS/mAP, 벡터 AP 또는 occupancy mIoU, p95 지연과 메모리 기록. 모델별 오차를 Studio에서 같은 씬으로 열 수 있음. |
| P2 | **E2E 공동학습과 closed-loop**. 카메라 인코더와 planner 공동학습, 모방학습 후 planner 손실 및 RL 효과 검증. 후보 궤적과 안전 감독, 추론 경량화 비교. | 고정된 시뮬레이터 시나리오에서 충돌·진행률·승차감과 end-to-end 지연 비교. 실차 적용은 별도 평가 단계. |
| P2 | **VLA와 World Model 학습·시뮬레이션**. 장면 설명·행동 근거 데이터, action token/head, 느린 의미 추론과 빠른 주행 계획의 주기 분리. 미래 장면 표현을 사용한 경우와 사용하지 않은 경우를 비교. | 원본 모델 출력으로 언어 입력과 미래 장면 예측의 효과를 동일 시나리오에서 분리 측정. 궤적·근거·실패 사례를 같은 씬으로 재생. |

## 데이터셋 사용 계획

- **KITTI Raw**는 도심·주거 도로의 연속 로그와 OXTS 사용. 추가 주행을 씬 단위로 분리해 학습과 평가에 동일 주행이 섞이지 않게 구성. [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php)
- **nuScenes**는 6카메라·LiDAR·ego pose와 3D 박스·지도·occupancy 평가용. 약 20초 씬을 다양하게 선택하고 씬 경계를 보존. [nuScenes](https://www.nuscenes.org/data-format) · [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D)
- **Campus2·AIST·Boreas**는 앱 예제. Campus2의 고도 변화와 AIST의 MID-360 도로 주행, Boreas의 도로·날씨 조건 사용. Boreas 반복 경로의 다중 세션 지도 검증은 P1. [LiDAR 예제 목록](https://github.com/YooJuno/lidar_studio/blob/4f1ebe2d675c9b261c58448a661d0de4859f88fa/docs/examples.md) · [Boreas](https://www.boreas.utias.utoronto.ca/)
- **NAVSIM v2**는 전체 warmup과 공개 NAVhard의 반응형 교통 씬 사용. NAVhard는 공식 그룹을 유지하고 선택 범위를 보고서에 기록. [NAVSIM 데이터 분할](https://github.com/autonomousvision/navsim/blob/main/docs/splits.md)

## 외부 연구 통합

원저자 저장소와 공식 체크포인트를 우선 사용한다. 실행 코드는 고정한 서브모듈이나 별도 런타임에서 불러온다. 플랫폼 빌드 때문에 수정이 필요하면 상위 프로젝트의 패치 파일에 원본 리비전과 변경 이유를 기록한다. Studio 코드는 입력 변환, 실행 연결, 결과 검토를 맡는다. 외부 배포본은 정확한 리비전과 체크섬을 확인하고, 포트나 양자화 모델을 사용한 경우 리포트에 실제 구현과 모델 출처를 남긴다.

| 범위 | 원본과 실행 경로 |
| --- | --- |
| 주행 평가 · 루프 후보 | NAVSIM과 InLiER를 원저자 Git 서브모듈로 고정. Studio 도구는 입력을 원본 형식으로 준비하고 실행 결과를 가져온다. [서브모듈 목록](../.gitmodules) |
| 지면 분리 · LiDAR 오도메트리 · 객체 검출 | 지면 분리 서브모듈, 고정 리비전의 오도메트리 소스, 체크섬이 있는 모델 배포본 사용. 빌드용 패치와 코드·모델 출처를 LiDAR 모듈에 기록. [LiDAR 외부 구성요소](../modules/lidar/THIRD_PARTY_NOTICES.md) |
| 차량 축 방향 | [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics/tree/ef64608ceb0012f2a0b3d532fddc80243e807cfa) MIT. 원본 소스와 LICENSE를 내려받아 SHA-256 확인 후 별도 프로세스에서 LShapeFitting 실행. 점 선택과 사후 평가는 Studio 코드 |
| 영상 인식 · 서라운드 뷰 | 원본 모델 아키텍처나 고정한 배포본을 별도 실행 환경에서 연결. 모델별 소스 및 데이터셋 조건은 Vision 모듈에 기록. [Vision 외부 구성요소](../modules/vision/THIRD_PARTY_NOTICES.md) |
| 3D 머신 비전 | FoundationPose는 macOS에서 SpatialHub 0.1.8 ONNX 포트 사용. SAM 2.1 Tiny는 Meta 원본 PyTorch 실행기와 ONNX Community 양자화 모델을 선택해 사용. 설치 기록과 새 추론 리포트에 실제 코드 리비전, 런타임 및 모델 파일 SHA-256을 기록. [NVIDIA 원본](https://github.com/NVlabs/FoundationPose) · [SpatialHub 실행기](https://spatialhub-ai.github.io/spatialhub/models/foundationpose/) · [Meta 원본](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [SAM 2.1 ONNX 배포본](https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/tree/814a066640debee5a91e70aa401fb8e17e030503) |

# Möbius 사용 안내

공개 데이터셋으로 카메라·LiDAR 인식, 매핑, 산업용 3D 비전을 연구하는 도구. 현재 범위는 저장된 데이터셋의 재생·분석·학습 입력 준비이며, 실제 로봇 연결이나 실기 검증을 요구하지 않는다.

[주행 인지 작업공간](#주행-인지-작업공간) · [공개 예제로 시작](#공개-예제로-시작하기) · [다른 컴퓨터에서 이어서 개발](#이어서-개발하기) · [스트라드비젼 서라운드 추적](#스트라드비젼-서라운드-추적) · [씨메스로보틱스 3D Vision](#씨메스로보틱스-3d-vision) · [개발 로드맵과 현재 상태](ROADMAP.md)

- **Camera**의 영상 인식, 스테레오, 서라운드 뷰, 카메라 궤적, RGB-D 지도, 3D 결과 검토
- **Scene**의 점군 재생, ROI와 LiDAR 매핑. 왼쪽 **LiDAR**에서 지면 분리·객체 검출·추적
- **3D Machine Vision**의 Hand–eye 보정, RGB-D 객체 점군 추출, CAD 기반 6D 자세와 로봇 기준 좌표
- **멀티센서 라벨 파이프라인**의 동기화 녹화 준비, LiDAR teacher 추론, 각 카메라 영상의 라벨 후보 생성

**Datasets**에서 녹화를 고르면 **Scene**에 해당 센서가 표시된다. 로컬 파일은 **Import…**에서, 예제와 녹화별 명령은 왼쪽 **Sources**에서 찾을 수 있다.

### 왼쪽 사이드바

| 작업 | 위치 |
| --- | --- |
| 영상 처리와 점군 투영 | Camera |
| 점군 표시, 지면 분할, ROI, 검출·추적 | LiDAR |
| 카메라와 LiDAR의 좌표·시각 보정 | Calibrate |
| 지도 생성, 궤적 비교, 루프 검수 | Map → Odometry & reports |
| 모델 비교, 오검출 확인, 라벨 편집 | Analysis → Models / Failures / Labels |
| 녹화 전체 평가 | Analysis → Evaluation |
| 추적 검수, 장애 시험, 라벨 폴더 연결 | Analysis → Tracks & tests |
| 센서 표시와 경로 계획 | View |
| 모델 학습, 주행 시뮬레이션, 점유 예측, 산업용 3D 비전 | Research |
| 화면 배율과 카메라 모델 관리 | Settings |

**Search** 또는 **Ctrl+K**로 명령을 검색한다. 방향키로 항목을 고르고 **Enter**로 실행한다. **Esc**로 검색을 닫으면 현재 화면이 유지된다. 별도 작업 화면에서는 **Back** 또는 상단 **Möbius**로 돌아온다.

기존 설치 앱의 사용자 설정 경로를 공유한다. 카메라 소스 빌드의 캐시를 쓰려면 `VISION_STUDIO_STATE_DIR`로 기존 소스 폴더를 지정한다.

### LiDAR Studio 기능

Möbius는 `modules/lidar`에 연결된 LiDAR Studio 소스에서 뷰어, 매핑, 학습, 벤치마크를 빌드한다. 연결된 버전에는 실시간 매핑 미리보기, 매핑 카메라 조작, 방향별 파노라마 보정과 LiDAR·IMU 예제 추가분이 포함되어 있다. [LiDAR Studio 원본](https://github.com/YooJuno/lidar_studio)

| Möbius 화면 | 기능 |
| --- | --- |
| **Scene → 왼쪽 LiDAR** | BIN·NPY·PCD·PCAP 재생, 3D·2D·파노라마, 점 검사·IMU 레벨링, 지면 분리, 클러스터링, 모델 검출과 추적, ROI 편집과 내보내기 |
| **Datasets → Sources → Open ROS 2 recording** | ROS 2 bag에서 점군과 IMU 토픽 선택 |
| **Scene → 왼쪽 Map** | ICP·GICP·NDT·KISS-ICP·LOAM·Continuous-time ICP, RKO-LIO·ESKF-LIO·Elevator-LIO, Kinematic-ICP, 지도와 궤적, 2D 점유 내보내기, Local driving 리플레이 |
| **Datasets → Sources → Open LiDAR samples** | SemanticKITTI·KITTI Object·nuScenes 원본 구조, 포인트 및 3D 박스 라벨 검수, 샘플 편집 |
| **Research → Train LiDAR detector** | 리뷰한 점군 데이터셋이나 원본 학습 자료로 LitePT·CenterPoint 학습 |
| **Datasets → Import…** | 카메라와 LiDAR 녹화, PCAP, 점군 파일과 폴더 |
| **Analysis → Tracks & tests → Perception benchmark** | 지면 분리·객체 검출·추적의 정확도와 지연 시간, 이전 보고서 비교, 프레임별 결과·TSV |

**Scene → 왼쪽 Map → Methods and settings → Open Elevator-LIO recordings** 또는 **Datasets → Sources → Elevator-LIO**를 선택한다. Office5·Campus2 등 MID-360 예제를 열면 원본 IMU와 포인트별 시각이 준비된다. 라이브러리에 저장한 예제에는 **Prepare LIO input**을 사용할 수 있다. 같은 매핑 목록에서 Elevator-LIO, 일반 ESKF-LIO, RKO-LIO를 선택해 비교한다. Ubuntu에서 ROS 2 bag을 읽으려면 Jazzy 환경에서 CMake의 `LIDAR_VIEWER_ENABLE_ROSBAG=ON`을 사용한다.

비활성 상태인 매핑 방법에 마우스를 올리면 필요한 입력이나 빌드 조건이 표시된다. Kinematic-ICP에 필요한 휠 자세는 같은 화면에서 **Open wheel poses CSV**로 추가한다.

**Scene 왼쪽 Map**에서 스캔 범위를 고르고 **Build map**을 누른다. 범위를 고르는 동안 카메라와 LiDAR를 함께 본다. 지도를 만들면 카메라 옆 점군 자리에 표시된다. **Map**을 다시 누르면 설정을 접고, **LiDAR**를 누르면 현재 스캔을 본다. 추가 알고리즘과 IMU·휠 설정은 **Methods and settings**에서 연다. Ctrl+클릭하면 스캔 번호를 직접 입력할 수 있다. **Method results**에서 방법별 결과를 고르고 **All trajectories**로 여러 경로를 겹쳐 비교한다. 현재 녹화의 3D 지도는 Scene 타임라인을 따르며, 지도에서 궤적 위치를 누르면 해당 프레임으로 이동한다.

#### 카메라 영상으로 3D 점군 색칠하기

보정된 카메라와 LiDAR가 함께 있는 녹화를 열고 **Scene → 왼쪽 LiDAR → View → Display → Color by → Camera RGB**를 선택한다. 여러 영상에 잡힌 점은 광축에 가장 가까운 카메라의 색으로 표시한다. **Matched only**로 영상과 연결되지 않은 회색 점을 숨길 수 있다.

프레임별 보정 행렬과 영상 해상도를 사용한다. 같은 픽셀에는 카메라에서 가장 가까운 점만 연결하므로 보이지 않는 면이나 빈 공간을 채우지 않는다. 점이 드문 경계에서는 가림을 완전히 구분할 수 없다. 원본 좌표, 반사 강도, 라벨과 검출 결과는 그대로 유지된다.

## 주행 인지 작업공간

앱을 열면 **Scene**에서 마지막 장면과 프레임을 복원한다. 처음에는 설치된 카메라 + LiDAR 연속 녹화를 우선 표시한다. **Datasets**에서 **Camera + LiDAR**, **Camera**, **LiDAR** 중 하나를 고른다. **On disk**는 저장된 데이터만 표시한다. **LiDAR → With IMU**는 IMU가 포함된 녹화를 찾을 때 쓴다.

**Import… → File…**에서 `frames.jsonl`, 이미지, 점군, PCAP을 연다. 이미지 폴더는 **Camera folder…**, 녹화나 점군 폴더는 **Recording or LiDAR folder…**에서 선택한다. RGB-D 입력은 RGB 스트림을 표시한다. 촬영 시각이 없으면 길이는 비워 둔다. **Filters**에서 분할, 공식 3D 라벨, 자차 자세, 객체 클래스를 걸러낼 수 있다.

**Datasets → Camera + LiDAR → KAIST K-Radar**는 전방 카메라 두 대와 OS2-64 점군의 정적 예제를 연다. 촬영 프레임 사이를 이동하거나 추적을 비교하려면 카메라·LiDAR·타임스탬프가 들어 있는 별도 시퀀스가 필요하다. [KAIST 시퀀스 배포 안내](https://github.com/kaist-avelab/K-Radar/blob/main/docs/dataset.md#preparing-the-dataset)

**Datasets → Import… → File…**에서 LiDAR PCAP을 선택하면 녹화 목록에 등록되고 같은 Scene에서 재생된다. 앱은 원본 캡처를 참조하고 스캔 인덱스를 사용해 선택한 프레임을 읽는다. Ouster 캡처에는 녹화와 일치하는 보정 JSON이 필요하다.

행을 클릭하면 목록과 스크롤 위치를 유지한 채 확인 창이 열린다. **Open**으로 로컬 녹화를 열거나 **Download**로 필요한 데이터를 받는다. LiDAR 예제에 여러 길이가 있으면 한 구간을 선택한다. 다운로드만 하려면 **Open when ready**를 해제한다. 검색창에서 Enter를 누르면 첫 번째 로컬 결과를 확인한다. 로컬 결과가 없으면 첫 다운로드 항목이 선택된다.

**Preview**를 누르면 최대 3초 구간에서 뽑은 프레임이 반복 재생된다. 카메라와 LiDAR가 모두 있으면 영상을 왼쪽에, 포인트 클라우드를 오른쪽에 표시한다. **Pause**로 멈추고 **Play**로 이어 본다. **Hide**를 누르거나 확인 창을 닫으면 미리보기용 임시 파일이 지워진다.

로컬 녹화는 저장된 파일을 읽는다. Argoverse 2, KITTI, Boreas, 카메라 예제, 개별 BIN 스캔 등은 설치 전에 최대 32 MB까지 받아 미리 볼 수 있다. Argoverse 2에서 Arrow를 읽을 수 없으면 카메라만 보인다. K-Radar 단일 예제와 서로 다른 장면으로 구성된 CamVid는 한 장만 표시한다. 대용량 일괄 배포 파일은 다운로드 후 미리 볼 수 있다.

확인 창에는 선택한 구간에서 쓸 수 있는 작업이 한 줄로 표시된다. **Calibrate**는 카메라 보정 정보가 있는 이미지와 LiDAR 스캔이 짝을 이룰 때, **Map**은 스캔이 두 개 이상일 때 표시된다. 설치 후에는 로컬 파일을 기준으로 표시한다.

**Dataset info**를 펼치면 예제에 포함된 센서와 파일, 촬영 정보, 라이선스 등 제공된 정보를 확인할 수 있다. **Source**는 원본 페이지를 연다. 다운로드 중에는 상단의 진행 표시를 누르면 같은 정보를 볼 수 있다. 로컬 녹화에서는 실제 이미지와 스캔 수, 동기화된 프레임 수, 정답 라벨이 있는 프레임 수를 확인하고 **Copy path**로 파일 경로를 복사할 수 있다.

**Hide**로 창을 닫아도 다운로드는 계속된다. 목록을 필터링한 뒤에도 상단의 데이터셋 이름을 누르면 진행 상황과 취소 버튼이 다시 보인다. 전체 용량이 알려진 파일은 전송 속도가 측정되면 예상 남은 시간도 표시한다. 파일이나 프레임 단위로 처리하는 구간은 완료한 개수로 진행률을 계산한다.

다른 항목을 이어서 받으려면 **Hide**로 창을 닫고 다음 행에서 **Add to queue**를 누른다. 상단 진행 표시를 누르면 **Up next**에 대기 순서가 보인다. **Move to next**로 다음 순서를 지정하거나 **Remove**로 대기열에서 뺄 수 있다. 여러 건을 대기열에 넣으면 자동 열기가 해제된다. 현재 항목이 실패하거나 취소돼도 다음 항목은 계속 받는다.

앱을 다시 열면 받던 항목과 대기 순서, 선택한 LiDAR 구간이 **Datasets → Downloads · Paused**에 남는다. **Resume** 또는 **Resume all**을 누르면 로컬 파일을 확인한 뒤 백그라운드에서 계속 받는다. nuScenes Mini는 서버의 파일 버전이 같으면 중단된 바이트부터 이어받는다. Argoverse 2는 검증을 마친 파일을 재사용하고, 미완료 파일은 처음부터 받는다. 취소하거나 목록에서 뺀 항목은 복원하지 않는다.

다운로드 중에도 목록에 등록된 로컬 녹화를 열 수 있다. Scene으로 이동하면 **Open when ready**가 해제된다. 다운로드가 끝나면 **Datasets** 상단의 진행 표시를 눌러 원하는 항목을 **Open**으로 연다. 실패하거나 **Cancel**로 중단했다면 **Retry**로 같은 구간을 다시 요청하거나 **Dismiss**로 상태 표시를 지운다.

카메라와 LiDAR가 함께 있는 녹화는 두 센서 화면으로 시작한다. 상단의 **Camera**, **LiDAR**, **Scene 3D**를 각각 눌러 같은 프레임에서 볼 화면을 고른다. **Scene 3D**를 켜고 **LiDAR**를 끄면 카메라와 3D 인지 결과만 나란히 표시된다. 마지막 화면 하나는 항상 남는다. 상단 공간이 부족하면 **Views**에서 선택한다.

화면 사이의 경계를 드래그해 크기를 조정한다. 경계를 더블클릭하면 기본 비율로 돌아간다. 화면 위에서 **F**를 누르면 해당 화면만 확대되고 **Esc**로 원래 배치로 돌아간다. 앱을 다시 열면 선택한 화면과 분할 비율이 복원된다. 카메라 또는 LiDAR만 있는 녹화는 해당 센서가 전체 영역을 사용하며 기존 배치 설정은 유지된다.

하단에서 재생, 프레임 이동, 배속을 조작한다. 연속 재생 중에는 다음 카메라 영상과 LiDAR 스캔을 미리 준비한다.

| 작업 | 열기 |
| --- | --- |
| 영상 처리, 영상 위 LiDAR 점과 모델 박스 표시 | **왼쪽 Camera 탭** |
| 점군 색상·크기, 점 좌표 확인, 다중 ROI, IMU 레벨링 | **왼쪽 LiDAR → View** |
| 지면 분할, 지면·장애물 표시, 장애물 높이 필터 | **왼쪽 LiDAR → Ground** |
| LiDAR 모델 검출과 추적, 장애물 클러스터 | **왼쪽 LiDAR → Objects** |
| LiDAR 매핑과 구간 선택 | **왼쪽 Map** |
| 모델 선택, 객체·도로 분석, 재생 시 자동 분석 | **왼쪽 Analysis → Models** |
| 공식 3D 주석, 자동 라벨, 누락 보행자, 모델 비교, 센서 장애 A/B, 도로 관측 프레임 이동 | **왼쪽 Analysis → Labels / Compare / Road** |
| 도로 오버레이, 센서 세부 정보 | **왼쪽 View** |
| 카메라·LiDAR 보정과 모델 평가 | **왼쪽 Calibrate / Analysis → Evaluation** |

왼쪽 탭을 누르면 해당 도구만 펼쳐지고 한 번 더 누르면 닫힌다. 왼쪽 도구 모음 하단의 이중 화살표나 **Ctrl+B**로 사이드바를 접고 펼친다. 선택한 탭과 프레임은 유지된다. 사이드바를 접으면 점 선택과 ROI 그리기는 종료된다.

도구와 센서 사이의 경계를 드래그해 폭을 조절한다. 다른 탭으로 바꿔도 같은 폭을 유지하며, 경계를 더블클릭하면 초기화된다. 폭이 좁으면 탭은 아이콘으로 표시되고, 도구를 옆에 배치하기 어려우면 센서 위에서 높이를 조절할 수 있다.

| Scene에서 자주 쓰는 조작 | 방법 |
| --- | --- |
| 카메라, 점군, Scene 3D 중 하나 확대 | 해당 화면 왼쪽 위의 확대 아이콘을 누르거나 포인터를 올리고 **F** |
| 원래 분할 비율로 복원 | 확대 아이콘을 다시 누르거나 **Esc** |
| 특정 프레임 열기 | 하단 **Frame** 번호 클릭 또는 **Ctrl+G** → 번호 입력 → **Enter** |
| 프레임 한 장씩 이동 | **← / →** |
| 필터에 맞는 이전·다음 오류 확인 | **Shift+← / →** |

프레임 번호는 1부터 시작한다. 번호 입력 중 **Esc**를 누르면 이동을 취소한다. 타임라인에 포인터를 올리면 해당 위치의 프레임 번호를 볼 수 있다.

공식 3D 주석이 있는 녹화에서 **Analysis → Failures → Check detections**를 누른다. 모델 결과가 없으면 현재 모델로 분석한 뒤 검사를 실행한다. 30 m 안에서 클래스가 같고 중심 거리가 2 m 이내인 박스를 매칭해 미검출·오검출·ID 변경을 찾는다. 같은 객체의 오류가 연속되면 한 사건으로 묶는다. 미검출과 ID 변경은 공식 주석 ID, 오검출은 모델 트랙 ID로 묶는다. 오류가 해소되거나 확인할 수 없는 프레임에서 구간이 끝난다.

**All failures**에서 오류 유형을, **All classes**에서 객체 종류를 고른다. 오류가 발생한 객체 종류가 하나면 클래스 필터는 숨긴다. 유형을 고르면 오검출과 ID 변경에는 모델의 추적 ID가, 미검출에는 데이터셋의 라벨 ID가 표시된다. 행에 포인터를 올리면 전체 ID를 확인할 수 있다.

화살표 버튼은 필터에 맞는 사건만 순서대로 연다. 같은 프레임에서 여러 객체가 누락된 경우에도 한 건씩 따로 확인할 수 있다.

검수 중 **Camera**, **LiDAR**, **View**를 열어도 선택한 사건과 박스는 유지된다. 상단의 결과 이름을 누르면 해당 사건으로 돌아가며, 옆의 **×**를 누르면 검수 표시가 꺼진다. **Play**로 재생을 시작해도 검수용 정답지와 비교 결과는 꺼진다.

사건을 선택하면 그 구간을 타임라인에 표시하고 첫 프레임에서 대상이 크게 투영되는 카메라를 연다. 모델 박스는 파란색, 공식 주석은 노란색으로 강조한다. **Start / End**로 구간의 시작과 끝을, **Before / After**로 구간 전후를 확인한다. 한 프레임에만 발생한 사건은 **Failure frame**으로 돌아간다. 구간 안에서 타임라인을 움직이면 선택한 객체를 유지한다. **Saved findings**에서 이전 A/B 검수 상태를 이어간다.

동일한 녹화를 새로 추론한 CenterPoint 단독과 YOLOX-s + CenterPoint의 결과 폴더는 `tools/driving_fusion_ab.py`로 비교할 수 있다. `MANIFEST --scene SCENE --lidar LIDAR_RESULT --fusion FUSION_RESULT --output OUTPUT`을 전달하면 30 m 이내의 추적 결과를 거리, 공식 LiDAR 반사점 수, 카메라 투영 겹침으로 나눠 `report.json`에 저장한다. 한쪽에서만 검출된 사례의 같은 카메라 프레임도 나란히 저장한다. 카메라 투영 겹침은 더 가까운 공식 3D 박스 중 가장 크게 겹친 박스의 비율로 계산한 가림 추정치다.

보정·평가에서도 하단 타임라인으로 같은 녹화의 프레임을 고르고, **Close tool**을 누르면 선택한 프레임의 카메라·LiDAR 화면이 열린다. 분할 화면에서 객체를 선택하면 목록이 열리고, **View → Keep object list open**으로 목록을 계속 표시할 수 있다.

**Scene**에서 영상을 재생하고 **Analysis**를 열면 같은 녹화와 프레임에서 작업을 이어간다. **Models**는 추론 설정과 단일 프레임 비교, **Failures**는 오류 탐색, **Labels**는 라벨 수정, **Compare**는 같은 녹화의 모델 비교와 센서 장애 시험, **Road**는 도로 관측 검수에 쓴다. 패널 폭이 좁으면 이 항목들이 선택 메뉴로 접힌다. 재생을 다시 시작하면 검수용 박스와 비교 표시가 사라진다.

카메라 선택 메뉴의 **All cameras**는 영상들을 타일로 표시한다. 타일을 눌러 한 영상을 연 뒤 **Camera → Image processing**에서 2D 검출, 사람 분할, 영상 품질을 확인한다. 같은 카메라의 이전 영상이 있으면 Optical flow가, 정렬과 동기화를 확인한 스테레오 입력에서는 Stereo depth가 표시된다.

**Camera → Image processing → 2D detection**에서 YOLOX-s, NanoDet, RF-DETR Seg Nano를 선택한다. 선택한 카메라의 현재 영상에서 2D 박스를 계산한다. RF-DETR은 첫 실행 시 가중치 설치가 필요하며 차량, 보행자, 자전거, 버스, 트럭을 표시한다. [RF-DETR 논문](https://arxiv.org/abs/2511.09554)

AV2나 nuScenes에서 **Analysis → Evaluation → Compare LiDAR**를 열면 동일한 녹화의 CenterPoint와 TransFusion LiDAR를 비교한다. 위쪽 표는 추적 전 검출의 클래스별 Center AP와 score 0.35에서의 미검출·오검출 수, 아래 표는 추적 이후의 IDF1과 ID 변경을 표시한다. 15·30·50 m 범위에서 같은 클래스의 수평 중심을 2 m 이내로 매칭한다.

LiDAR 단독 분석은 정지한 구조물의 두 면이 서로 다른 관측 각도에서 같은 위치에 잡히면 해당 보행자 박스를 제외한다. 점이 적거나 주변에 다른 보행자 후보가 있으면 판정을 보류한다. 결과가 바뀐 녹화에서는 **Pedestrian geometry check**에서 적용 전후 미검출과 오검출을 확인한다.

왼쪽 **LiDAR → View → Display**에서 단색, 반사 강도, 높이 또는 카메라 RGB를 고른다. RGB는 같은 프레임의 보정된 카메라 영상을 사용하고, 색이 매칭되지 않은 점은 회색으로 표시한다.

**LiDAR → View → ROI**에서 **Draw box**를 눌러 2D 점군에 영역을 드래그한다. 같은 방법으로 박스를 추가하고 목록에서 편집할 박스를 고른다. **Move in 2D**로 박스를 이동하고 **Box settings**에서 이름, 중심, 크기, 회전, 색과 포함·숨김 방식을 정한다. **Export ROI points**는 해당 프레임의 원본 센서 좌표 XYZI를 PCD와 NPY로 저장하고, JSON에 ROI 이름을 기록한다. 좌표와 점 선택은 시점이나 IMU 레벨링을 바꿔도 유지된다.

**LiDAR → View → Alignment**에서 **IMU auto level**을 켜면 3D와 파노라마의 점군을 중력 방향으로 정렬한다. Boreas LiDAR+IMU처럼 `session-imu.json`과 준비된 IMU를 포함한 녹화는 현재 스캔 시각 이전 또는 같은 시각의 IMU 추정만 사용하며 50 ms 이내 샘플과 장착 회전을 확인한다. TF 장착 보정이 없는 입력은 **IMU mount**에서 해당 센서 쌍의 회전을 적용할 수 있다.

**3D** 점군은 왼쪽 드래그로 회전하고 오른쪽 드래그로 이동하며 휠로 확대한다. **Panorama**는 점군을 방위각·고도각에 따라 펼친다. **Single**은 센서의 관측 범위를 한 화면에, **Four views**는 전·후·좌·우를 나누어 표시한다. **Inspect**를 켜고 점을 클릭하면 원본 LiDAR 좌표와 반사 강도가 왼쪽에 표시된다.

**Ground**에서 Fast grid, GSeg3D, Patchwork++, FugSeg, Grid, RANSAC, Patchwork, LineFit, TerraSeg Small 중 하나를 고른다. **Show**에서 지면 강조, 지면만, 장애물만을 적용하고 **Ground settings**에서 기준 높이와 알고리즘별 값을 조정한다. TerraSeg Small은 별도 모델과 지원 GPU가 필요하다.

**Objects**에서 **Model detection**을 켜고 CenterPoint tiny·base·Sigma, AWML ShortRange, Autoware ShortRange v4.1 또는 TransFusion LiDAR를 고른다. 모델에 따라 가중치 설치가 필요하다. 녹색 박스는 현재 LiDAR 스캔의 추론 결과다. 재생 중에는 해당 스캔의 추론이 끝나면 다음 프레임으로 넘어간다. **Model settings**에서 클래스와 신뢰도 필터를 적용하거나 **Tracking**으로 탐지 ID와 지나온 궤적을 표시한다. **Obstacle clusters**는 선택한 지면 분할로 분리된 장애물 점을 Euclidean 3D 또는 Projected XY로 묶는다. **Cluster settings**에서 거리와 높이 차이를 조정하고 색과 박스 표시를 선택한다.

| 공개 녹화 | 검증한 범위 |
| --- | --- |
| Argoverse 2 Sensor | 7개 validation 주행, LiDAR 1,136프레임, 카메라 7,941장, 공식 3D 라벨과 지도 |
| nuScenes Mini | 10개 씬, LiDAR 404프레임, 카메라 2,424장, 공식 3D 라벨과 지도 |
| Audi A2D2 Preview | 3개 주행, 120개 센서 묶음, 카메라 720장, 원본 카메라 보정과 CAN 속도·yaw-rate로 적분한 로컬 자세 |
| KITTI Raw | City 주행 79프레임, OXTS 자세로 카메라와 LiDAR 촬영 시각 정렬 |
| Boreas Objects | Toronto 주행 120프레임, 공식 주석 95프레임, 검출기 장착 높이 1.9m |

1. **Calibrate**에서 카메라별 원본 TF와 촬영 시각을 확인한다. 장착 회전·이동, 촬영 시각 오프셋, `fx·fy·cx·cy`를 조정할 수 있다. 원본 렌즈 영상은 **Intrinsics and lens distortion**에서 Brown–Conrady 핀홀 또는 등거리 어안 모델을 선택해 보정한다. 이미 보정된 공개 영상에는 **Already rectified**를 사용한다. 저장한 프로필을 선택하면 오른쪽 점 투영과 객체 융합이 같은 보정값을 사용한다. **Show source calibration**으로 같은 프레임의 원본 투영을 확인하고, 필요할 때 프로필을 해당 녹화의 기본값으로 지정한다.
2. **Scene → Play**로 카메라와 LiDAR를 시간순으로 재생한다. 왼쪽 **Camera → Overlays → LiDAR on image**는 거리별 색으로 반사점을 겹쳐 표시한다. 탑뷰의 5m·10m 격자, 영상, 객체 목록이 같은 프레임과 추적 ID를 공유한다. **Mount TF only**에서 장착 보정만 적용했을 때의 점 이동을 픽셀 단위로 확인한다.
3. **Analysis → Evaluation → Run model comparison**으로 CenterPoint 단독, YOLOX-s·NanoDet 카메라 융합, 카메라 프러스텀 보완을 비교한다. AV2와 nuScenes에서는 **Include TransFusion**을 선택할 수 있다. 15m·30m·50m 범위에서 같은 클래스와 수평 중심 거리 2m 이내로 공식 박스와 연결한다. 오류 타임라인을 눌러 두 모델의 박스를 한 영상과 탑뷰에 겹치고, 추적 ID 변화와 위치 불확실성을 확인한다.
4. **Analysis → Evaluation → Driving events**에서 완료한 분석의 보행자·자전거 접근과 횡단, 전방 차량과의 거리 감소 후보를 찾아 검수 프레임으로 이동한다.

**Scene 3D**는 자차, 차량·보행자·자전거, 도로 구조를 같은 타임라인에서 재생한다. 왼쪽 드래그로 회전하고 오른쪽 드래그로 이동하며, 휠로 확대한다. 클릭하면 객체를 선택한다. 차량의 밝은 부분은 전면, 붉은 띠는 후면이며, 방향을 확정한 객체를 선택하면 화살표가 표시된다. 재생 중에는 데이터셋 지도나 녹화된 자차 경로를 그리지 않는다. 배경 격자는 거리 눈금이다. 공식 주석은 일시 정지한 뒤 **Analysis → Labels → Show dataset labels**에서 확인한다.

3D 격자와 자차의 높이는 현재 LiDAR 스캔에서 추정한 가까운 노면을 기준으로 표시한다. 기존 Boreas 녹화의 Applanix 좌표는 열 때 차량 전방이 +X인 좌표로 맞춘다.

### 검출 모델 선택

Scene 상단 모델 이름이나 왼쪽 **Analysis**를 누른다. **Object detection**에서 센서별로 모델을 고른다. 선택을 바꾸면 재생이 멈추고 이전 검출 박스가 사라진다. 현재 프레임과 화면 배치는 유지된다.

| 항목 | 기본값 | 선택 방법 |
|---|---|---|
| Camera | YOLOX-s | NanoDet으로 바꿔 카메라만 비교한다. Off는 영상은 그대로 표시하고 LiDAR로만 객체를 검출한다. |
| LiDAR | CenterPoint tiny | 원본 반사 강도가 있는 AV2·nuScenes에서는 TransFusion을 선택할 수 있다. |
| Fusion | Standard | 카메라 검출과 LiDAR 박스를 현재 프레임에서 대응시킨다. Möbius temporal은 이전 관측과 이동 이력도 사용한다. |

- **같은 프레임 비교** — **Run on this frame → Pin as A**로 첫 결과를 고정한다. 카메라·LiDAR·Fusion 중 한 항목을 바꾸고 **Run B on this frame**을 누른다. A와 B를 번갈아 보거나 **Overlay**로 겹쳐 본다. **Differences**는 한쪽에만 남은 박스를 표시한다. 같은 클래스끼리 수평 중심 거리 2 m 안에서 일대일로 짝을 짓는다. 정답을 비교하지 않으므로 차이 개수만으로 정확도 우열을 판단할 수 없다.
- **녹화 구간 비교** — **Analysis → Compare**에서 A와 B를 선택한다. **Run and compare**는 없는 분석 결과만 계산한다. 두 결과가 모두 저장돼 있으면 **Find differences**로 바로 비교한다. 정답 파일 없이도 같은 클래스의 3D 박스를 XY 중심 거리 2 m 이내에서 일대일로 대응시킨다. 가능한 짝을 가장 많이 만들고, 같은 개수라면 중심 거리의 합이 가장 작은 조합을 선택한다.
  - 대응이 없는 박스가 한 모델의 같은 클래스·트랙에서 연속으로 나타나면 한 구간으로 묶는다. A와 B의 트랙 번호는 서로 무관하다. ID가 없는 검출은 한 프레임씩 표시한다.
  - **Observed only**를 켜면 두 실행 모두에서 추적 예측, 보간, 사후 보충 박스를 먼저 제외한 뒤 다시 대응시킨다. A에서 관측하고 B에서 예측만 한 물체는 A에만 나타난다. 화면과 반복 재생에도 같은 기준이 적용되며 모델을 다시 실행하지 않는다.
  - 구간을 선택하면 현재 프레임의 **observed**(관측), **predicted**(추적 예측), **interpolated**(보간), **backfilled**(사후 보충) 상태를 A와 B별로 표시한다. 두 박스의 대응은 전체 트랙을 비교했을 때의 결과다. 상태에 마우스를 올리면 두 트랙의 ID와 수평 중심 거리를 확인할 수 있다. **unmatched**는 전체 트랙에서도 짝이 없다는 뜻이다. **reassigned**는 예측 박스를 제외하면서 기존 짝이 다른 관측과 연결된 경우다.
  - **Any range**에서 거리를 고르면 박스 중심이 한 번이라도 그 거리 안에 들어온 구간 전체를 남긴다. **Closest**로 자차와 박스 중심의 XY 거리가 가장 짧았던 프레임을 연다. 하단 타임라인의 흰 눈금이 이 프레임이다.
  - 모델, 클래스, 프레임 수 또는 경과 시간으로 좁힌다. 시간은 첫 관측과 마지막 관측 사이의 차이다. 시각을 비교할 수 없는 구간은 초 단위 필터에서 빠진다.
  - 행을 누르면 해당 객체가 보이는 카메라로 이동한다. **Start / End**로 구간 양 끝을 확인한다. **Isolate track**을 켜면 구간 안에서는 선택한 트랙만, 앞뒤에서는 두 모델의 박스를 함께 보여 준다.
  - **Loop clip**은 저장된 A/B 결과로 선택 구간과 앞뒤 두 프레임을 반복한다. **±2 frames**를 끄면 차이가 난 구간만 재생한다. 한 프레임만 다른 경우에는 항상 주변 프레임을 포함한다.
  - 타임라인에서 차이가 난 구간은 A가 하늘색, B가 분홍색이다. 앞뒤 구간은 회색이다. **Pause clip** 또는 **Space**로 멈추고 방향키로 한 프레임씩 확인한다. 하단 **Play**를 누르면 비교를 끝내고 일반 재생으로 돌아간다.
  - **A only / B only**는 두 결과의 차이다. 오검출과 미검출을 판정하려면 정답이 있는 녹화에서 **Failures**를 사용한다.
- **비교 조건** — 단일 프레임 추론은 매번 추적 이력 없이 시작한다. 재생 중 멈춘 결과를 A로 고정하면 이전 관측이 포함될 수 있다. 누적 효과를 보려면 같은 시작점부터 재생한다. 다른 프레임으로 움직이거나 재생을 시작하면 고정이 풀린다.
- **특수 설정** — YOLOX-s와 CenterPoint tiny 조합에서 보행자, 프러스텀, nuScenes 전용 방식을 선택할 수 있다. 다른 검출기로 바꾸려면 먼저 **Fusion**을 **Standard** 또는 **Möbius temporal**로 돌린다. **Offline only**는 전체 녹화 분석용이다.

녹화를 바꿔도 선택한 모델과 **한국 도로** 설정을 유지한다. 녹화가 선택한 모델의 입력 조건을 충족하면 분석을 실행할 수 있다. 3D 차량은 결과에 들어 있는 클래스와 박스 제원을 사용해 그린다.

**Play**를 누르면 기본 퓨전 모델이 현재 스캔 시각까지 수신된 카메라 중 가장 정면을 향한 영상을 골라 도로를 분석한다. **Scene 3D**와 **LiDAR 2D**에는 영상과 지면점으로 확인한 차선 구간을 그린다. 횡단보도는 규칙적인 줄무늬가 확인된 부분만 표시한다. 도로면과 노면 표시 후보를 확인하려면 **Scene 3D → Analysis → Road mask**를 켠다. LiDAR로 거리가 확인된 신호등과 표지판은 해당 위치에 표시한다. 표지판 이미지는 검출된 영역을 자른 것이다. 같은 영상에서 두 번 읽은 문구가 일치하면 함께 표시한다. **Analysis → Lanes**에서 YOLOP과 ACCESS Lab 모델을 바꿔 비교할 수 있다. 위치를 알 수 없는 후보는 **Camera only**에 집계한다.

**Processing frame**에 계산 중인 프레임 번호가 표시된다. 결과가 준비되면 영상, 점군, 3D 검출이 함께 바뀐다. **Inference** 옆 시간은 해당 프레임의 처리 시간이다. 장치와 모델에 따라 녹화 간격보다 길 수 있다.

전체 녹화를 대상으로 한 도로 분석은 **Analysis → Models → Road analysis**에서 실행한다. 일시 정지한 뒤 **Analysis → Road → Road layers**에서 저장된 결과를 확인한다. 검수에서만 앞뒤 프레임의 검출을 연결하거나 여러 번 읽은 문구를 비교한다.

**Cones**는 선택한 카메라에서 주황색 라바콘을 찾는다. 콘 반사점이 모이면 그 위치를 쓰고, 반사점이 부족한 경우 카메라에서 본 콘 바닥과 주변 LiDAR 노면을 함께 사용해 위치를 추정한다. 카메라에서만 확인된 콘은 3D 공간에 배치할 근거가 확보될 때까지 **Camera only**에 집계한다. **Analysis → Road → Next cone**으로 해당 프레임을 찾을 수 있다. 도로 모델은 처음 사용할 때 내려받는다. [Coneslayer 모델과 라이선스](https://github.com/mkrupczak3/Coneslayer/tree/ce7400b9bebb634227b09f88a53e37a54fac2479)

**Run models during playback**을 켜면 현재 LiDAR 스캔과 그 시각까지 들어온 카메라로 추론한다. 다른 프레임으로 이동하면 그 지점에서 추적을 다시 시작한다. 녹화 전체는 **Analysis → Models → Full recording → Analyze recording**에서 처리한다. **Analysis → Failures**에서 **Saved analysis**로 저장 결과를 확인한다. 평가에서 **Cold runs**를 켜면 센서 모델을 다시 실행한다.

**Analysis → Models → Tracking**은 **Fusion → Standard**에서 선택한다. YOLOX-s·NanoDet과 CenterPoint·TransFusion을 그대로 두고 3D 박스에 ID를 붙이는 기준을 바꾼다.

- **3D motion** — 예측한 위치와 불확실성으로 같은 클래스의 3D 박스를 연결한다.
- **Optical flow** — 한 카메라의 연속 관측에서 이전 검출 박스 속 특징점을 OpenCV Lucas–Kanade로 추적한다. 앞뒤 추적이 일치하는 점들의 이동량으로 영상의 박스를 옮긴다. 이를 새 박스와 비교해 3D 매칭이 모호한 경우에만 사용한다.
- **FusionSORT cues** — Optical Flow에 색 히스토그램과 박스의 높이 방향 겹침을 더한다. FusionSORT의 여러 관측 단서에 가중치를 주는 방식을 기존 3D 트래커에 맞췄다. 같은 클래스의 3D 위치 조건을 통과한 후보만 평가한다. [FusionSORT, 2025](https://arxiv.org/abs/2501.00843)

세 모드 모두 현재와 이전 카메라만 사용한다. 경쟁 후보를 모두 같은 카메라와 노출 시각으로 비교할 수 있을 때 영상 점수를 반영한다. 한 후보만 이미지에 보이거나 점수가 같으면 기존 3D 비용을 유지한다.

**Analysis → Evaluation → Compare tracking**에서 같은 센서 모델로 세 방식을 평가한다. 결과에서 추적 방식을 펼치면 카메라 근거가 비용을 바꾼 구간 수와 **New errors / Resolved errors**를 확인할 수 있다. 오류 행을 누르면 두 결과를 같은 프레임에 겹쳐 본다. 정답 라벨이 없는 녹화에서는 **Analysis → Compare**에서 저장한 두 결과를 확인한다.

YOLOX-s + CenterPoint tiny 공통 입력으로 30 m 이내를 평가했다. nuScenes Mini scene-0103의 40프레임에서 기존 FusionSORT의 미검출은 452건에서 449건으로 줄고 IDF1은 **65.58% → 65.84%**로 기본값과 같아졌다. scene-0916의 41프레임과 Argoverse 2 `02678d04`의 앞 60프레임에서는 세 방식의 결과가 기본값과 같았다.

**Analysis → Models → Fusion → Möbius temporal**을 선택한 뒤 재생한다. 현재 카메라에서 검출한 보행자와 LiDAR 점을 최근 3개 스캔까지 대조한다. 자차 자세로 좌표계를 맞추고 보행자의 이동량을 보정한다. 현재 점과 과거 두 프레임 이상의 관측이 일치해야 보행자 박스를 추가한다. 최대 이력은 1.15초이며 프레임 간격이 0.65초를 넘으면 누적을 초기화한다. 객체를 선택하면 LiDAR 화면에서 현재 점과 이전 점의 수를 확인할 수 있다.

- **Track + LiDAR** — 이전 추적 위치와 불확실성으로 현재의 낮은 점수 후보를 확인한다. 다른 검출에 이미 연결된 ID를 가로채거나 이 후보만으로 새 ID를 만들 수 없다.
- **Aligned scans** — 이동을 보정한 과거 점과 현재 카메라·LiDAR가 함께 지지하는 보행자다.
- **Analysis → Evaluation → Compare fusion** — CenterPoint 단독, YOLOX-s + CenterPoint, Möbius temporal fusion을 같은 녹화에서 비교한다. 각 모델을 펼치면 Center mAP와 HOTA를 볼 수 있다. **Temporal fusion regressions**에서 새 미검출·오검출·ID 변경을 누르면 해당 프레임에서 기존 퓨전과 대조한다. [평가 방식과 녹화별 결과](temporal-fusion.md)

**Analysis → Models → Fusion**에서 **Pedestrian sweeps**를 선택하면 현재 스캔에 보행자 반사점이 적은 프레임에서 이미 처리한 LiDAR 스캔을 최대 세 장까지 사용한다. 자차 자세와 보행자의 이동을 보정하고 현재 반사점과 이전 두 스캔 이상의 근거를 확인한다. 누적 스캔 보완으로 예측 박스의 표시 시간을 연장하려면 현재 반사점 3개 이상이나 카메라 근거가 필요하다. 타임라인을 건너뛰면 새 프레임부터 근거를 모은다. 해당 박스를 선택하면 Scene의 LiDAR 뷰에서 현재 반사점은 청록색, 이전 반사점은 주황색으로 보인다.

**Analysis → Models → Fusion → RF-DETR masks**는 현재 카메라에서 보행자 마스크를 추론하고 그 안에 투영된 LiDAR 점으로 누락된 3D 박스를 보완한다. 이전 스캔이 있으면 최대 220ms 이내의 점을 보정해 깊이 후보를 확인한다. 원본 nuScenes 녹화에서는 이전 비키프레임 스캔도 입력으로 사용한다. Studio Python에 ONNX Runtime을 설치하면 첫 실행에서 RF-DETR Seg Nano 모델 파일을 받는다. 소스 빌드에서는 `.venv/bin/python -m pip install -r tools/requirements/road-cpu.txt`로 CPU 런타임을 설치할 수 있다.

**YOLOX-s + CenterPoint**와 비교할 보행자 모델로 같은 녹화를 처음부터 끝까지 **Run models during playback**을 켜고 재생한다. 비교할 모델을 선택한 상태에서 **Analysis → Compare → Pedestrian comparison → Compare completed runs**를 누른다. 검출이 달라진 사례, 새로 생기거나 사라진 오검출, 추적 ID 변화 중 보고 싶은 항목을 선택한다. 행을 클릭하면 같은 프레임에서 두 결과와 추적 ID를 확인할 수 있다. 공식 주석은 이 비교 단계에서 사용한다. 명령줄에서 `tools/driving_fusion_ab.py RECORDING --scene SCENE --baseline SINGLE_RUN --candidate RECOVERY_RUN --output COMPARISON`으로 생성한 `report.json`도 **Open comparison…**으로 열 수 있다.

**Measured only**를 켜면 현재 프레임에서 관측한 박스만으로 다시 매칭한 사례를 볼 수 있다. 오검출 행에 **Unscored**가 표시되면 0.5m 이내에 평가 대상 클래스에서 제외된 공식 주석이 있다. 해당 행을 열어 박스와 주석을 대조한다. 비교 보고서의 `metrics`는 화면에 표시되는 전체 박스, `measured_metrics`는 해당 프레임에서 관측한 박스로 집계한다.

보행자 반사점 수는 공식 주석의 값을 우선 사용한다. 주석에 개수가 없으면 평가 단계에서 공식 3D 박스 안의 현재 LiDAR 점을 센다. **LiDAR returns**에 `scan`으로 출처를 표시한다.

Argoverse 2의 첫 녹화(156프레임)를 다시 추론해 30m 이내의 공식 라벨과 비교했다. 예측 박스를 포함한 전체 미검출은 596건에서 592건으로 줄었다. 두 방식 모두 오검출은 1,649건, ID 변경은 55건이었다. 공식 반사점이 1–3개인 보행자 관측 134건의 직접 검출은 두 방식 모두 21건이었다. nuScenes의 별도 녹화 39프레임에서는 두 방식 모두 반사점 1–3개 보행자 관측 221건의 직접 검출이 0건이었다.

시각 오프셋은 녹화된 카메라 타임스탬프에 더한다. 적용된 시각의 자차 자세를 보간해 LiDAR 기준 시각과의 상대 변환을 계산한다. 기록된 자차 자세의 시간 범위를 벗어난 영상은 해당 프레임의 융합에서 제외하고 보정 화면에 건수를 표시한다. 프로필은 원본 녹화, 씬, 카메라 보정 ID별로 저장한다.

**Calibration → Measure alignment**에서 영상 위의 LiDAR 점을 우클릭하고, 사진에서 같은 지점을 다시 우클릭한다. 예를 들어 정차 중 찍은 타깃의 모서리처럼 두 센서에서 식별할 수 있는 지점을 고른다. 영상 원본 좌표에서 투영점과 표시한 지점 사이의 거리와 가로·세로 오차를 픽셀로 표시한다. 동일한 LiDAR 점에 대해 장착 변환만 적용한 값도 볼 수 있다. 보정 프로필과 원본이 같은 영상 파일과 해상도를 쓸 때는 원본 보정의 오차도 함께 표시한다.

**Save landmark**로 측정한 점을 저장한다. 프레임과 카메라를 바꿔 측정을 모으면 **Saved landmarks**에서 같은 점들의 원본·현재 보정 오차, 중앙값과 95백분위수를 확인할 수 있다. 표의 행을 선택하면 해당 프레임과 카메라, 기준점으로 돌아간다. 보정값을 계산할 때 쓴 관측과 별도로 모은 관측을 여기에 저장한다. 영상 픽셀 좌표가 달라졌거나 투영점이 화면 밖이면 해당 보정의 오차는 대시로 표시된다. 두 보정에서 공통으로 측정된 점으로 통계를 계산한다.

동일한 씬을 여러 모델로 반복 실행하려면 다음과 같이 실행한다. `recording`과 `scene`에는 Data에서 선택한 실제 매니페스트와 씬 ID를 쓴다.

```bash
data_root="$HOME/.local/share/perception-studio"
recording="/path/to/frames.jsonl"
scene="scene-0103"
.venv/bin/python tools/driving_benchmark.py run "$recording" --scene "$scene" \
  --output "$data_root/driving-evaluations/benchmark" \
  --python-root "$PWD/modules/lidar/python" --native-dir "$PWD/build-native" \
  --detector-config "$HOME/.config/lidar_viewer/detector.cfg" \
  --inference-cache "$data_root/driving-inference" --runtime-root "$data_root/tracking-evaluations"
```

`--scene`을 여러 번 지정할 수 있다. `driving_benchmark.py aggregate`는 공통 모델의 개별 씬 보고서를 받아 전체 IDF1·정밀도·재현율을 다시 계산한다. 공식 3D 주석이 없는 샘플에서는 `run --perception-only`로 추론·추적을 실행한다. [실제 데이터 평가 결과](experiments/driving-perception-workbench.json)

#### 프러스텀 비교

- **Scene → Analysis → Models → Fusion**에서 **Box frustum** 또는 **Mask frustum**을 선택한다. 두 모드는 같은 YOLOX-s와 CenterPoint를 사용한다. 마스크 모드는 YOLOX-s 박스에서 GrabCut으로 전경을 분리하고, 마스크 안에 투영된 점을 깊이와 3D 연결성으로 걸러낸다. 마스크나 점 그룹의 근거가 부족하면 박스 방식으로 돌아간다.
- **View → Sensor details**를 켜고 복구된 물체를 선택한다. 영상에서 청록색은 박스 피팅에 쓴 점, 회색은 2D 박스에 들어왔지만 제외된 점이다. 노면 필터를 통과한 점을 세고 화면에는 일부를 표시한다.
- **Scene → Analysis → Evaluation → Compare frustums**는 같은 공식 주석으로 두 모드를 평가한다. **Frustum regressions**를 열어 새 미검출·오검출·ID 변경을 확인하고, 행을 누르면 두 결과를 메인 화면에서 비교할 수 있다. 미검출과 ID 변경은 같은 정답 객체를 기준으로 비교한다.

CLI에서 위 명령의 `--scene "$scene"`을 `--suite docs/experiments/frustum-regression-suite.json`으로 바꾸면 교차로·추월·비 온 뒤 야간의 세 씬을 고정해서 평가한다. 세 씬이 모두 있는 nuScenes Mini 준비 녹화를 사용한다. 프레임, 공식 주석, 트랙 주석의 해시가 달라지면 실행을 중단한다. `suite-summary.json`에 거리별 집계와 씬별 악화 사례를 저장한다. 코드 버전이 바뀌면 새로운 출력 폴더를 사용한다. 이 세 씬은 기존 Mini 개발 자료에 포함돼 있으므로 별도 데이터셋에서의 일반화 검증이 필요하다. [고정 평가 세트](experiments/frustum-regression-suite.json)

세 씬의 121프레임에서 30 m 기준 IDF1은 두 방식 모두 58.98%, 미검출 747건, 오검출 238건, ID 변경 22건이었다. `scene-0553`의 30번째 프레임에서는 보행자 #38의 피팅에 쓴 점이 29개에서 13개로 줄었다.

### 녹화 기반 센서 장애 A/B와 실패 프레임 검수

**Analysis → Models → Fusion → RF-DETR masks**를 선택하고 **Scene → Analysis → Compare → Sensor fault A/B**를 연다. 현재 프레임부터 시험할 길이와 yaw 각도를 지정한다. 같은 모델에서 정상 입력, 카메라 누락, yaw 오차를 적용해 현재 관측 박스의 미검출·오검출·ID 변경을 비교한다. 원시 센서 검출을 재사용하고 융합과 추적은 조건마다 다시 실행한다. 공식 라벨은 결과 채점에 사용한다. **Open saved findings**에서 사례를 열면 Scene에 정상 박스와 장애 입력 박스가 같이 표시된다.

두 조건의 오검출을 클래스와 3D 박스의 수평 중심으로 대조한다. 총 오검출 수가 같아도 다른 위치에서 새로 생긴 박스를 기록한다. 사례를 선택하면 Scene에서 새 오검출과 그 위치를 볼 수 있는 카메라를 선택한다.

다른 모델의 nuScenes 센서 시험은 **Sensor fault A/B**에서 프레임 누락, yaw 오차와 지연을 비교한다. **View**에서 추적 박스를 겹쳐 보고 **Open in Failure review**에서 새 검출·추적 오류의 프레임을 연다.

### 검출 결과를 라벨로 저장하기

| 시작 위치 | 왼쪽 패널에서 할 일 |
| --- | --- |
| Analysis → Models | 일시 정지 후 **Label this frame**을 누른다. 두 결과를 비교 중이면 **Label A** 또는 **Label B**로 원본 결과 하나를 선택한다. 차이만 보고 있어도 선택한 모델의 전체 실측 후보가 열린다. |
| Analysis → Failures | 검출 박스가 있는 사례에서 **Edit detected box**로 해당 프레임과 ID를 연다. 추적 예측뿐인 박스와 미검출된 정답은 자동으로 가져오지 않는다. |
| Analysis → Labels | **Generate label candidates**로 녹화 분석을 마친 뒤 **Label recording**으로 트랙을 연다. 같은 분석을 다시 열면 마지막 저장본이 이어진다. |

1. 박스를 선택하고 **Isolate**로 하나만 확인한다. 근거 카메라를 누르면 해당 영상이 열린다. 녹화 트랙은 **Previous / Next**로 같은 ID를 따라간다. **Next camera change**는 근거 카메라 구성이 바뀐 다음 관측으로 이동한다. 카메라 순서나 중간의 빈 관측은 건너뛴다.
2. **Adjust 3D box**로 위치·크기·방향을 수정하고 **Approve** 또는 **Reject**로 판정한다. 수정한 박스는 다시 승인해야 한다. **Next pending**은 같은 프레임의 다음 미검수 박스를 고른다.
3. 녹화 전체에서는 **Track tools**에서 ID를 병합하거나 **Propose gaps**로 두 실측 사이의 구간을 보간한다. 보간은 오프라인 라벨 작업에만 쓰이며 후보마다 승인이 필요하다.
4. **Save revision**은 판정 전체를 버전별로 저장한다. **Export approved**는 승인한 3D 박스와 근거만 JSON으로 내보낸다. nuScenes 녹화 전체에서는 **Export training bundle**로 카메라별 투영과 원본 센서 파일까지 묶을 수 있다. **Copy export path**로 경로를 복사한다.

nuScenes Mini `scene-0061`의 39프레임에서 28개 트랙의 박스 218개를 후보로 만들었다. 30 m 범위에서 같은 클래스의 정답 중심과 2 m 이내로 매칭했을 때 승용차 정밀도·재현율은 91.7%·79.8%, 보행자는 93.0%·5.5%였다. 이 결과의 보행자 후보 수는 43개이고 정답은 726개였다. 승인 박스 한 개와 카메라 6장을 내보낸 뒤 학습 데이터 로더로 다시 읽었다.

**Track tools → Add pedestrian proposals**는 카메라 검출과 LiDAR 점 3개 이상으로 뒷받침되는 보행자 박스를 검수에 추가한다. 같은 프레임에 이미 있는 박스와 저장한 판정은 유지한다. 추가한 박스는 카메라와 LiDAR 근거를 함께 표시하며 개별 승인한 것만 학습 묶음에 포함된다.

같은 30 m·중심 2 m 기준에서 카메라 보조 후보를 추가하니 `scene-0061`의 보행자 매칭 수가 40/726 → 135/726, `scene-0916`은 32/396 → 186/396으로 늘었다. 후보 정밀도는 각각 97.1%, 98.9%였다. 두 씬에서 개별 승인한 보조 후보를 묶음으로 내보내 근거 카메라, LiDAR 반사 수와 트랙 ID가 남는 것을 확인했다.

카메라 모델로 분석을 마치면 **Scene → Analysis → Labels → Missing 3D pedestrians**에서 점수 0.50 이상의 2D 보행자 검출 중 실측 3D 박스와 연결되지 않은 후보를 검수할 수 있다. 같은 영상에서 실측 박스의 투영과 2D 검출을 IoU 0.30 이상으로 일대일 연결한다. 후보를 선택하면 같은 촬영의 카메라와 LiDAR가 열리고 2D 박스가 강조된다. 이전 분석의 검수 목록은 분석을 다시 실행해 생성한다.

nuScenes Mini의 `scene-0061`과 `scene-0916`에서 카메라별 후보가 각각 146건, 72건 나왔다. 30 m 이내 공식 3D 주석을 투영해 후보와 대조한 결과, 실측 3D 트랙과 연결되지 않은 정답을 프레임·객체별로 각각 78건, 49건 찾았다. 같은 객체가 여러 카메라에 나타나는 경우는 이 집계에서 한 번만 셌다.

nuScenes 후보를 선택하고 **Create 3D proposal**을 누르면 현재 스캔과 최대 220 ms 이내의 직전 LiDAR 스캔 세 장을 확인한다. 자차 자세로 스캔을 맞춘 뒤, 현재 스캔부터 이어지는 보행자 표면이 세 시점 이상에서 확인될 때 XY 이동을 추정한다. 일관된 움직임이 있으면 해당 표면점만 이동시키고 카메라 재투영과 실측 점으로 3D 박스를 검증한다. 관측이 부족하면 현재 스캔 또는 직전 한 장까지의 프러스텀 결과를 사용한다. **Review proposal**에서 치수와 위치를 수정하고 개별 승인한다. 내보낸 라벨에는 근거 카메라, LiDAR 점 수, 스캔 수와 재투영 IoU가 남는다.

두 씬의 같은 2D 후보 218개를 비교했다. 30 m 이내에서 기존 3D 결과가 놓친 정답과 수평 중심 거리 2 m 이내로 매칭한 수는 단일 스캔 6건, 직전 한 장 추가 11건, 보행자 움직임을 검사하는 여러 스캔 방식 21건이었다. 마지막 방식에서 정답과 매칭되지 않은 후보는 3건이었다. 정답 주석에서 속도를 계산할 수 있었던 18건 중 보행 속도 0.50 m/s 이상은 5건, 그 미만은 13건이었다.

**Build track clip**은 선택한 3D 후보의 앞뒤 약 1초를 확인한다. 월드 좌표에서 이동과 박스 크기를 비교하고, 설치된 OSNet이 있으면 카메라 간 보행자 영상 특징도 사용한다. 같은 기존 트랙으로 연결되면 ID를 이어받는다. **Review clip**에서 근거가 부족하거나 ID가 충돌한 프레임의 LiDAR 스캔을 열고, **Approve clip boxes**로 해당 구간의 미검수 박스를 한꺼번에 승인한다. 기존 검수 판정은 보존한다.

nuScenes Mini `scene-0061`, `scene-0916`, `scene-0103`에서 시작 박스가 정답 보행자 한 명과 명확히 매칭된 구간 26개를 비교했다. 수평 중심 거리 0.85 m 기준으로 같은 보행자와 매칭된 프레임은 프레임별 방식 26개, 최근접 연결 58개, 클립 53개였다. 다른 보행자로 연결한 프레임은 최근접 연결 12개, 클립 0개였다. `scene-0103`의 별도 시험에서는 첫 프레임의 3D 검출을 제거한 뒤 2D 검출로 다시 복원했다. 두 사람이 0.66 m까지 가까워진 9–11번 프레임에서 양쪽 보행자 모두 ID를 유지했다. 자연 누락 사례에서는 교차 직전 두 프레임의 연결을 보류했다.

단일 스캔 **Adaptive 3D**에서는 **Include LiDAR dropout**으로 같은 구간의 LiDAR만 끊는 조건을 추가한다. 현재 스캔의 검출과 점군 기반 복구는 빠지고 카메라 관측은 계속 들어온다.
**Track reacquisition**에서 LiDAR 복귀 후 2초 동안 기존 ID 유지, 새 ID, 미복구 건수를 비교한다. 객체별 프레임 번호를 누르면 A/B 트랙을 연다.

**Adaptive 3D**는 **Motion-aware** 추적과 **Camera-guided recovery**를 사용한다. 복원을 끄거나 **Baseline**을 선택해 같은 녹화에서 비교할 수 있다. **Added**는 카메라 박스와 LiDAR 반사점으로 복원한 추가 후보 수다.

**Scene → Analysis → Evaluation → Compare vehicle IDs**는 Mini 기본 추적과 차량 재식별을 켠 결과를 비교한다. **Vehicle re-ID regressions**에서 악화 프레임을 열고, **Scene**에서 차량을 선택하면 재연결 순간의 관측 공백, 영상 유사도와 예측 위치 차이를 확인할 수 있다.

[3D 융합, 비동기 추적, nuScenes 평가와 Autoware 데이터 교환](fusion-replay.md)

[KAIST K-Radar와 국내 블랙박스로 차선·신호등·한글 표지판 검수하기](road-review.md)

### 앱 실행 범위

| 실행 방식 | 대상과 조건 |
| --- | --- |
| 앱에서 설치·실행·검수 | nuScenes Mini LiDAR·Occ3D 관측 비교, NAVSIM 모방학습과 저장 모델 검증, InLiER 재방문 검색, FoundationPose ONNX CPU 비교, Waymax 시뮬레이션 및 V-Max 정책 훈련. 개발 빌드의 Python과 원본 서브모듈, 각 백엔드의 빌드 도구가 필요하다. |
| 별도 환경 준비 후 앱에서 실행 | BEVFormer-Occ는 CVT-Occ용 Python 3.8 환경과 nuScenes CAN bus 로그가 필요하다. NVIDIA FoundationPose는 원본 소스·가중치·CUDA 확장을 준비하고 앱에서 폴더를 연결한다. DriveMA-2B 원본은 Linux CUDA·vLLM 환경과 Waymo 검증 영상이 필요하다. |
| 외부 결과를 앱에서 평가 | Alpamayo 2 Edge 궤적, MapTR 벡터 지도, 원본 CUDA 3DGS 렌더. 각각 모델 출력·기준 데이터 또는 학습에 쓰지 않은 시점의 영상이 필요하다. |


## 공개 예제로 시작하기

`./build/perception_studio`를 실행하고 **Datasets**에서 **Camera + LiDAR**, **Camera** 또는 **LiDAR**로 녹화를 필터링한다. 내려받을 예제를 선택하면 센서 구성과 출처를 볼 수 있다. 보유 파일은 **Import…**로 연다.

스테레오·RGB-D 입력은 **Sources → Open stereo or RGB-D**에서, 준비된 주행 녹화는 **Sources → Driving examples**에서 고른다.

**Map → Odometry & reports → Camera mapping**의 **Input recording**은 녹화 이름과 현재 프레임 또는 지도에 사용할 범위를 표시한다. **View input frames**에서 RGB와 실측 깊이 또는 보정된 스테레오 영상을 나란히 확인하고 **Back to map**으로 지도에 돌아간다. 준비된 nuScenes 녹화는 같은 프레임의 실측 LiDAR 점을 보여준다. 주석이 있으면 3D 박스도 표시한다. **Center scan**으로 센서 주변을 다시 화면 중앙에 놓는다. **View input frames…**에서 현재 카메라와 프레임부터 녹화를 넘겨볼 수 있다. 검토 중 **Use in 3D**를 누르면 현재 보고 있는 카메라와 프레임을 매핑 화면에 적용한다. **Close**로 닫으면 기존 프레임을 유지한다.

**Build 3D map**을 누르면 지도 생성 중에 3D 점군과 카메라 궤적이 갱신된다. 왼쪽에는 현재 점군에 반영된 프레임의 카메라 영상과 번호가 함께 표시된다. 새 구역이 화면 안에 들어오도록 자동으로 맞추고, 시점을 직접 움직이면 그 시점을 유지한다. **Preview through frame**은 현재 화면에 반영된 마지막 프레임을 표시한다. **Stop mapping**으로 중단한 뒤에는 부분 지도를 저장하거나, 같은 입력과 범위에서 **Continue mapping**을 눌러 다음 프레임부터 이어서 만들 수 있다. **More mapping tools → Frame range → Start over**로 같은 범위를 처음부터 다시 만들 수 있다.

### 카메라와 LiDAR 함께 보기

하단 **Open**에서 준비한 KITTI 또는 nuScenes 녹화의 `frames.jsonl`을 고르고 **Camera + LiDAR**를 누른다. 선택한 카메라 영상에 같은 프레임의 LiDAR 점이 거리별 색으로 표시된다. 카메라를 바꾸거나 점 표시를 끌 수 있으며, 기록에 시각과 공통 시간 기준이 있으면 두 센서의 촬영 시각 차이가 표시된다. 이미 준비 녹화를 연 상태에서는 상단 작업 공간 메뉴의 **Camera + LiDAR preview…**로 다시 연다.
**Play**로 선택한 카메라와 LiDAR 프레임을 기록 간격대로 재생. 해당 카메라가 없는 프레임은 건너뛰고 같은 녹화 안에서 재생. 프레임 번호를 누르면 입력한 프레임으로 바로 이동.
영상 디코딩과 점군 읽기는 백그라운드에서 처리하며, 빠르게 이동할 때 마지막으로 고른 프레임만 표시.
카메라 영상은 휠로 확대하고 드래그로 이동. 객체 박스를 우클릭해 **Zoom to object**로 해당 물체를 확대하고, 더블클릭하거나 **Reset zoom**을 눌러 원래 구도로 복귀. 재생을 멈추고 확대하면 같은 영상을 더 높은 해상도로 불러오며 점군과 박스 위치를 유지.

AV2와 nuScenes처럼 공통 시간 기준과 센서 장착 보정을 제공하는 녹화는 점군 표시 상태에서 **Point alignment**를 열어 비교. **Ego motion compensated**는 두 촬영 시각 사이의 자차 움직임을 반영하고, **Mount calibration only**는 센서 장착 위치와 각도만 적용. **Point shift P95**는 두 투영에서 모두 영상에 들어온 동일 반사점의 이동 거리 95백분위값을 원본 영상 픽셀로 표시. [Argoverse 2 센서와 촬영 시각](https://argoverse.github.io/user-guide/datasets/sensor.html)

**Recorded path**에서 1초 전부터 3초 후까지 자차의 기록 궤적을 확인. 차체 자세가 있으면 현재 차량의 전방·좌측을 사용하고, LiDAR 자세만 있는 녹화는 센서 축을 표시. 영상과 궤적은 같은 스캔으로 이동하며, 기록 자세가 비는 구간은 이어 그리지 않음.

영상의 3D 상자에 마우스를 올리면 객체 ID, LiDAR에서 상자 중심까지의 거리, 상자 안에 들어온 실측 점 수를 확인.
상자를 우클릭해 **Save object point cloud**를 누르면 해당 객체의 점만 PCD로 저장. 좌표는 상자 중심과 방향을 기준으로 기록하며, 원래 프레임의 좌표로 되돌리는 데 필요한 자세·객체 ID는 `object.json`에 함께 저장. **Copy saved crop path**로 결과 폴더 위치 복사.
공식 객체 박스와 매칭된 검출 박스는 우클릭 메뉴의 **Review dataset track…**으로 같은 프레임의 트랙을 열어 앞뒤 관측을 확인. **Return to camera**로 원래 영상과 프레임으로 복귀.
우클릭 메뉴의 **Projected camera views**에서 같은 3D 박스가 투영되는 다른 카메라로 이동. 선택한 박스는 새 영상에서 흰 윤곽선으로 표시.
트랙 검수의 **World path**는 기록된 LiDAR 자세를 사용해 고정 좌표계에서 객체의 실제 관측 경로와 주변 프레임의 추정 속도를 표시. 관측이 끊긴 구간은 선을 잇지 않으며 경로를 눌러 해당 스캔으로 이동.
**Export track CSV**로 기준 좌표계의 위치, 입력 타임스탬프와 시간 기준, 연결 구간 번호, 추정 속도를 저장.

**Datasets → Sources → Driving examples → Argoverse 2 Sensor…**에서 교차로와 자전거가 나오는 도로 주행을 다운로드. **Camera + LiDAR**에서 7방향 영상, 듀얼 LiDAR 스캔과 공식 3D 박스를 확인. **Analysis → Tracks & tests → Dataset tracks**에서 같은 객체 ID를 따라 검수. AV2 원본 SDK로 시각 대응과 센서 변환을 계산하고, 촬영별 ego 자세를 적용. 두 녹화에서 313개 스캔과 2,188장 영상 확인. [Argoverse 2 Sensor 공식 데이터와 형식](https://argoverse.github.io/user-guide/datasets/sensor.html) · [원본 SDK](https://github.com/argoverse/av2-api) · [녹화별 검증 결과](experiments/argoverse2-sensor-replay.json)

AV2 녹화에서 **Camera + LiDAR → Build road labels**로 공식 3D 차선과 횡단보도를 영상에 투영. 주행 가능 영역의 경계 높이는 원본 지면 래스터에서 읽음. 앞에 LiDAR 반사점이 있는 선은 흐리게 표시. **BEV mask**에서 같은 시점의 80 × 80m 주행 가능 영역을 확인하고 **Copy export path**로 투영과 격자 결과 저장 위치 복사. [AV2 지도와 지면 높이](https://argoverse.github.io/user-guide/api/hd_maps.html)

**Camera + LiDAR → Compare LiDAR models…**에서 설치된 검출 모델을 최대 두 개 골라 같은 AV2 녹화에서 실행. 결과표의 **false positives**, **missed**를 눌러 해당 카메라 프레임과 3D 박스를 검수. 차체 기준 50m 안의 승용차·보행자·자전거·버스·트럭 다섯 범주를 대상으로, LiDAR가 실제로 관측한 공식 박스와 수평 중심 거리 2m를 기준으로 비교. 이 결과는 녹화별 오류 검수용이며, 원본 검출 파일과 처리 시간은 보고서 폴더에 저장. [AV2 객체 분류](https://argoverse.github.io/user-guide/datasets/sensor.html#sensor-dataset-taxonomy)

검출 결과의 **Change score…**로 신뢰도 기준을 조정. 저장된 예측으로 두 모델의 오검출·미검출을 다시 계산하고 새 보고서를 저장.
공식 라벨과 일치한 검출 박스에 마우스를 올리면 기준 박스가 초록색으로 표시되고, 두 중심의 수평 오차를 미터 단위로 확인.

카메라 미리보기의 **Export frame**에서 현재 카메라 또는 같은 프레임에 대응하는 전체 카메라를 선택. 원본 영상, 공통 LiDAR 스캔, 보정값, 3D 라벨과 검출 결과를 한 폴더에 저장. 내보낸 폴더의 `frames.jsonl`을 Studio에서 열면 같은 프레임을 다시 확인할 수 있음.

**Export frame → Frame range…**에서 같은 씬의 첫·마지막 프레임을 지정해 여러 프레임을 하나의 녹화로 저장. **All available cameras**는 프레임마다 보정된 실제 영상을 모으고, **Current camera**는 선택한 카메라의 영상과 스캔이 함께 있는 프레임만 저장. 건너뛴 프레임과 사유는 내보낸 `report.json`에 기록.

3D 주석이 있으면 왜곡 보정 영상별 투영 상자를 `projected-labels.jsonl`에 저장. 원본 3D 주석 경로, 객체 ID와 클래스, 영상 픽셀 좌표의 2D 박스, LiDAR·카메라 촬영 시각을 기록하고 검수 상태는 `unreviewed`로 표시.

폴더의 `frames.jsonl`을 다시 열고 표시 옵션에서 **2D labels**를 고르면 저장된 박스를 영상 위에서 검수. 박스에 마우스를 올리면 원본 3D 주석의 클래스와 객체 ID를 표시. **Review source 3D box…**를 우클릭 메뉴에서 선택하면 같은 프레임의 원본 3D 박스 편집기로 이동.

**Follow object**로 재생 중 같은 객체 ID의 2D 박스를 화면 중심에 유지. **Follow in camera**에서는 같은 프레임에 그 ID가 기록된 다른 카메라로 이동. **Stop following**으로 따라가기 종료.

**Classes**에서 영상에 표시할 객체 종류를 선택. 표시 건수와 해당 프레임의 전체 2D 라벨 건수를 함께 확인.

AV2 검출 결과에서 **Check with cameras**를 누르면 첫 번째 LiDAR 모델의 3D 박스를 YOLOX-s의 2D 검출과 비교. 한 카메라에서라도 같은 범주의 박스가 IoU 0.30 이상으로 겹치면 기존 3D 위치와 점수를 유지. 확인된 3D 박스에 마우스를 올리면 그 카메라의 2D 박스와 신뢰도·IoU를 표시. 결과표에서 오검출과 추가 미검출을 함께 확인. 최근 검수 결과는 **Datasets → Sources → Driving examples → Argoverse 2 · Camera + LiDAR detection**에서 다시 열기. [YOLOX 원본 구현](https://github.com/Megvii-BaseDetection/YOLOX)

**Map → Odometry & reports → Static map and objects**에서 공식 트랙을 불러와 **Create filtered recording**. 차량·보행자의 세계 좌표 이동을 확인해 해당 박스 내부의 점을 제거. 같은 156개 주행 자세로 만든 **Original / Filtered** 지도를 전환하고, **Open filtered session**으로 필터링한 스캔을 다시 열 수 있음.

### nuScenes 도로 구조 라벨

앱에서 가져온 nuScenes 녹화를 **Camera + LiDAR**로 열고 **Build road labels**를 누른다. 첫 실행 때 공식 Map Expansion v1.3을 내려받아 현재 씬의 6개 카메라에 차선 구분선, 도로 구분선, 횡단보도, 주행 가능 영역 경계를 투영한다. 카메라마다 실제 촬영 시각의 보정을 사용한다. 투영에는 평면 지도 높이가 적용되므로 경사로와 단차에서 어긋날 수 있다. 흐린 점은 투영 구간보다 가까운 LiDAR 반사가 관측된 위치다. [nuScenes 지도 형식](https://www.nuscenes.org/tutorials/map_expansion_tutorial.html)

**BEV mask**에서 같은 프레임의 80 × 80m 주행 가능 영역과 벡터를 위에서 본다. **Copy export path**로 프레임별 PNG와 `report.json`이 저장된 폴더를 복사한다. JSON에는 0.25m 격자의 좌표계, ego 기준 미터 단위 벡터, 카메라 픽셀 좌표와 지도·녹화의 해시가 들어 있다. 같은 녹화에서 **Open results…**로 보고서를 다시 연다.

### nuScenes 3D 검출 비교

**Camera + LiDAR → Open results…**에서 비교 폴더의 `report.json`을 열면 프레임을 넘기며 **Camera only**, **LiDAR only**, **Camera + LiDAR**, **Dataset labels**를 전환할 수 있다. 결과 선택에는 가져온 센서 조합만 표시한다. 영상 위에는 **Image only**, **LiDAR points**, **3D boxes**, **Points + boxes** 중 표시할 내용을 고른다. 같은 녹화의 검토 창을 다시 열면 비교 보고서와 선택한 검출 결과를 계속 볼 수 있다. 빨간 박스는 오검출, 노란 박스는 검출하지 못한 공식 주석이다. 프레임별 숫자는 클래스가 같은 박스의 수평 중심 거리 2m를 기준으로 계산한다. 공식 mAP와 NDS는 원저자 평가 결과에서 확인한다.

**Check with cameras**는 가져온 nuScenes 녹화에서 LiDAR 단독 검출 보고서를 열면 나타난다. 첫 실행 시 YOLOX-s 가중치(36 MB)를 받아 CPU에서 여섯 방향의 영상을 처리한다. 저장한 결과는 **Datasets → Sources → Driving examples → nuScenes · Camera + LiDAR detection**에서 다시 연다. **Labels**로 객체 종류와 LiDAR에서 3D 박스 중심까지의 거리를 표시한다.

- **LiDAR only**와 **Camera + LiDAR** 전환으로 영상 확인 전후 비교
- 각 카메라의 촬영 시점에 맞춰 3D 박스를 투영한 뒤 같은 종류의 영상 검출과 IoU 0.30 이상인 쌍을 겹침이 큰 순으로 일대일 연결. 한 방향 이상에서 확인된 박스만 유지하며 위치와 신뢰도는 LiDAR 원본 값 사용
- nuScenes Mini 검증 81프레임에서 CenterPoint base(최소 점수 0.35)의 오검출은 247개에서 34개로 감소하고 미검출은 1,097개에서 1,678개로 증가. 영상에서 가려지거나 작게 보이는 물체와 두 모델의 공통 분류에 없는 물체도 제외될 수 있다. 수치는 앱의 프레임별 중심 거리 2 m 기준

**Recover with cameras**는 점수 0.35 이상인 LiDAR 박스를 유지하고, 0.15 이상 0.35 미만인 후보는 같은 클래스의 YOLOX-s 박스(신뢰도 0.50 이상)와 투영 IoU가 0.30 이상이면 복구한다. 카메라별로 2D 검출 하나를 3D 박스 하나에 연결하며, 겹치는 후보 중 기준 점수를 넘은 박스에 우선권을 준다. 3D 위치, 크기, 방향과 점수는 LiDAR 모델의 출력이다.

이 모드를 실행하려면 점수 0.15까지 보관한 단일 LiDAR 검출 보고서를 연 뒤 **Camera + LiDAR → Recover with cameras**를 누른다. **Report summary → Recovered**에서 추가로 찾아낸 정답 사례로 이동하고, 3D 박스에 마우스를 올리면 카메라 박스와 IoU를 확인할 수 있다. 최근 결과는 **Datasets → Sources → Driving examples → nuScenes · Camera + LiDAR recovery**에 표시된다.

Ubuntu에서 nuScenes Mini 전체 404프레임을 CenterPoint tiny와 YOLOX-s로 검증했다. LiDAR 점수 0.35 기준에서 융합하면 공식 주석과 대응하는 검출이 2,882 → 3,574건, 오검출은 441 → 485건으로 늘었다. LiDAR 점수만 0.15로 낮추면 4,048건이 대응했고 오검출은 1,885건이었다. 수치는 같은 클래스·수평 중심 거리 2 m 기준이다. [씬·클래스별 실제 데이터 집계](experiments/nuscenes-camera-lidar-recovery.json)

앱에서 가져온 nuScenes 녹화는 **Load dataset labels**로 공식 주석을 바로 열 수 있다. 저장된 LCF3D 실행 폴더가 있으면 같은 **Open results…**에서 `provenance.json`을 선택한다. 앱이 예측·평가 파일의 해시와 녹화의 센서 메타데이터를 확인한 뒤 비교 보고서를 만들고 연다. 이 변환은 CPU에서 실행되며, 생성된 보고서는 Möbius 데이터 폴더의 `fusion-reports` 아래에 보관된다.

**Open results…**는 카메라 단독, LiDAR 단독 또는 카메라·LiDAR를 사용한 표준 nuScenes 검출 JSON도 연다. 전체 검증 분할 결과에서 현재 녹화의 샘플 토큰을 찾아 가져오므로 Mini만 따로 잘라낼 필요가 없다. 모든 녹화 샘플의 결과가 필요하며, 검출이 없는 프레임은 빈 배열로 표시한다. 가져온 파일의 이름과 SHA-256은 보고서에 기록된다. [nuScenes 검출 JSON 형식](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md#results-format)

검출 JSON을 열고 **Compare another…**에서 다른 모델·체크포인트 또는 센서 조합의 결과를 고르면, 같은 샘플과 공식 주석으로 두 모델을 비교한다. 같은 센서 모델 두 개는 입력 파일명으로 구분하며, 파일명이 같으면 상위 폴더 이름을 표시한다. 모델별 공식 점수와 씬·클래스별 누락·오검출 사례를 각각 확인할 수 있다. 이미 연결한 공식 점수와 선택한 검출 모델을 유지한다. 원본 예측 파일·센서 조합이나 녹화가 바뀌면 기존 점수를 가져오지 않고 현재 보고서를 유지한다. **Recovered**는 LiDAR 단독 결과에 없고 카메라·LiDAR 결과에 있는 공식 객체이며, **Newly missed**는 그 반대다. CLI에서는 `--submission`을 두 번 지정한다.

**Report summary**에서 같은 기준으로 씬과 객체 클래스별 일치·오검출·누락을 본다. LiDAR 단독과 카메라·LiDAR 결과를 함께 열면 같은 프레임의 공식 주석 ID로 융합이 새로 찾은 객체와 융합에서 새로 놓친 객체를 집계한다. Studio의 저장된 Tiny LiDAR 기준선은 차량·버스·트럭·보행자·자전거 다섯 클래스를 출력하며, 이 보고서의 주석 범위는 nuScenes 검출 클래스 전체다.

전체·씬별·객체 종류별 오검출이나 누락 숫자를 누르면 첫 사례가 열리고, 관련 박스가 강조된다. 현재 카메라에 관련 객체가 없으면 박스가 보이는 카메라로 자동 전환한다. **Previous issue / Next issue**로 같은 조건의 프레임을 넘기고 **Clear filter**로 전체 결과로 돌아간다. 융합 비교의 **Recovered**와 **Newly missed** 숫자도 해당 공식 주석을 여는 데 쓸 수 있다.

Studio Python으로 준비 녹화를 검사하고 공식 주석부터 열 수 있다. 이미 저장한 LiDAR 검출은 `--lidar-labels`에 각 씬의 `result/labels` 폴더를 지정해 함께 볼 수 있다.

```sh
.venv/bin/python tools/fusion_comparison.py "$prepared_recording" --output ./fusion-inputs
.venv/bin/python tools/fusion_comparison.py "$prepared_recording" --submission ./results_nusc.json \
  --output ./submission-review
# 점수를 연결한 단일 모델 보고서에서 비교 확장
.venv/bin/python tools/fusion_comparison.py "$prepared_recording" \
  --submission ./camera-results.json --submission ./lidar-results.json \
  --retain-scores-from ./scored-review/report.json --output ./paired-review
```

융합 추론은 원저자의 CUDA 환경과 공개 가중치를 사용한다. LCF3D 체크아웃은 `a288fdf1d60366b5f4fe4a8d4e93fd1be48b6080`으로 맞춘다. 카메라는 nuScenes Faster R-CNN, LiDAR는 nuScenes PointPillars FPN `fca299c1`, 보완 단계는 nuScenes Frustum PointNet 가중치를 사용한다. [LCF3D 실행 환경과 가중치](https://github.com/CarloSgaravatti/LCF3D/tree/a288fdf1d60366b5f4fe4a8d4e93fd1be48b6080)

```sh
"$lcf3d_python" tools/lcf3d_inference.py --upstream "$lcf3d_checkout" --dataset-root "$nuscenes_mini" \
  --camera-weights "$faster_rcnn" --lidar-weights "$pointpillars" --frustum-weights "$frustum_pointnet" \
  --output ./lcf3d-mini-val
.venv/bin/python tools/fusion_comparison.py "$prepared_recording" \
  --lcf3d-run ./lcf3d-mini-val --output ./fusion-results
```

원저자 평가기는 `mini_val` 81개 프레임을 처리한다. 실행기는 원저자 융합 코드가 사용하는 같은 LiDAR 검출에서 융합 전 결과를 저장하고, 두 결과의 공식 지표와 가중치·출력 해시를 함께 남긴다. 앱에서 `lcf3d-mini-val/provenance.json`을 직접 열거나, 마지막 명령이 만든 `fusion-results/report.json`을 연다.

표준 예측 JSON도 공식 nuScenes 평가기로 채점할 수 있다. `mini_val` 또는 `val` 전체 샘플을 담은 준비 녹화가 필요하다. 보고서 생성 시 동일한 예측 파일과 녹화를 지정하면 **Report summary**에 공식 mAP·NDS와 평가 분할이 표시된다.

비교보고서를 이미 열었다면 같은 **Open results…**에서 공식 평가 폴더의 `provenance.json`을 고른다. 앱은 녹화와 예측 파일 해시를 대조하고, 기존 파일과 검출 통계는 유지한 채 평가 점수를 담은 새 보고서를 연다. 두 모델을 비교 중이면 평가 파일을 하나씩 추가할 수 있다.

```sh
python3 -m venv .venv-nuscenes-eval
.venv-nuscenes-eval/bin/python -m pip install nuscenes-devkit==1.2.0 ijson
.venv-nuscenes-eval/bin/python tools/nuscenes_official_metrics.py "$prepared_recording" \
  --submission ./results_nusc.json --output ./official-evaluation
.venv/bin/python tools/fusion_comparison.py "$prepared_recording" --submission ./results_nusc.json \
  --official-evaluation ./official-evaluation --output ./scored-review
```

## 이어서 개발하기

### 새 PC에서 시작

개발 기준은 Möbius `main`이다. [빌드 절차](#빌드)대로 저장소와 서브모듈을 함께 받아 새 PC에서 빌드한다. 기존 체크아웃에서는 `git pull --ff-only` 뒤에 `git submodule update --init --recursive`를 실행한다. LiDAR Studio 단독 개발은 [LiDAR Studio `dev`](https://github.com/YooJuno/lidar_studio/tree/dev)에서 이어간다.

| 새 PC에서 받을 항목 | 앱 메뉴 |
| --- | --- |
| IILABS MID-360, Elevator-VIGS Office1·Office2 | **Datasets → LiDAR → With IMU**. LiDAR 점군과 IMU를 함께 준비한 뒤 **Mapping**에서 오도메트리를 선택 |
| nuScenes Mini | **Datasets → Sources → Driving examples → Download nuScenes Mini…** |
| CenterPoint tiny 등 LiDAR 검출 모델 | **Scene → 왼쪽 LiDAR → Objects**에서 모델을 고르고 **Model detection**을 켠다. 설치가 필요한 모델에는 **Install model**이 표시된다. |

데이터셋과 공개 가중치는 앱이 원본 제공처에서 새 PC로 내려받는다. 직접 만든 지도·라벨·체크포인트를 이어 쓰려면 앱에서 내보낸 결과나 해당 작업 폴더를 별도로 옮긴다. AWML ShortRange 2.0 원본 서버는 이전 확인에서 주소 조회가 실패했다. 동일 모델이 필요한 경우 기존 파일을 보관하고, 첫 검출 확인에는 CenterPoint tiny를 사용한다.

Elevator-VIGS 원본에서 Office1 1,394스캔, Office2 983스캔과 각 IMU를 읽었다. IILABS는 원본 응답과 센서 형식을 확인했고 전체 기록 검증은 남아 있다. [Ubuntu 설치 패키지](#ubuntu-2404-설치-패키지)에는 실행 라이브러리와 도구를 포함한다. 개발 체크아웃이 없는 PC에서 예제와 모델의 첫 다운로드를 검증한다.

파지 중 운반 물체 검사와 카메라 입력 비교 실험은 [이관용 개발 브랜치](https://github.com/YooJuno/perception_studio/tree/codex/transfer-local-experiments)에서 이어간다.

**nuScenes 검수 트랙의 객체 점군 누적과 정적 지도 비교를 구현했다.** 공식 객체 박스로 이동 객체 점 제거율과 정지 객체 점 보존율을 확인할 수 있다. 검수 수정본과 점 단위 참조를 사용하면 더 넓은 범위에서 품질을 비교할 수 있다. 다른 컴퓨터에서는 `main`과 서브모듈을 맞추고, 아래의 두 씬으로 센서·트랙 기준선을 먼저 재현한다. 카메라 모델용 CUDA 환경 준비는 같은 컴퓨터에서 병행할 수 있다.

### 씬 처리 큐와 변경분 갱신

nuScenes 녹화를 열고 **Analysis → Tracks & tests → Scene processing**에서 모델과 처리 범위를 고른 뒤 **Update results**를 누른다. 현재 씬 또는 녹화의 모든 씬을 순서대로 처리하며, 입력 검사·LiDAR 검출·카메라 라벨과 트랙 검수 생성의 상태를 표시한다. **Stop processing**으로 중지하고 같은 버튼으로 다시 실행하면 완료한 단계부터 재사용한다. 앱을 다시 열어도 이전 처리 상태와 결과를 읽는다.

같은 창의 **3D maps → Add pose graph…**에서 한 개 이상의 그래프를 큐에 함께 넣을 수 있다. 그래프가 참조하는 다른 주행의 스캔도 검사한다. 그래프, 참조 스캔, 복셀 크기 또는 매핑 실행기가 바뀐 지도만 다시 만들고 **Open 3D maps…**에서 결과를 연다.

재사용 여부는 스캔·영상·보정·시각·ego pose, 모델 가중치와 실행 환경, 원본 코드 및 결과 파일의 내용 해시로 결정한다. 카메라 보정만 바꾸면 검출은 재사용하고 카메라 투영과 라벨을 갱신한다. LiDAR 입력이나 모델이 바뀌면 검출과 연결된 라벨을 다시 처리한다. 중간에 입력이 바뀐 경우 해당 결과를 완료로 표시하기 전에 알려준다. 기존 결과와 사용자가 저장한 검수 리비전은 별도 버전에 남는다.

**Build road labels**를 켜면 같은 큐에서 공식 지도를 내려받아 씬별 BEV와 카메라 도로 라벨을 만든다. 계산에는 녹화에 저장된 pose와 보정을 사용한다. 변경된 씬의 도로 라벨만 다시 계산하며, 검출 모델이나 점수만 바뀌면 도로 라벨을 재사용한다. **Review road labels…**에서 완료한 결과를 연다.

**Export approved training bundles**를 켜고 갱신하면 각 씬의 현재 검출 결과에서 최신 승인본을 읽는다. 프레임 검수와 트랙 검수는 각각 독립된 묶음으로 저장한다. 승인만 바뀌면 해당 씬의 내보내기 단계만 갱신한다. 같은 승인본의 묶음이 온전하면 재사용하고, 승인이 없으면 빈 학습 묶음을 만들지 않는다. 검수를 저장한 뒤 다시 갱신하고 **Copy bundle path**로 새 묶음의 경로를 확인할 수 있다.

두 옵션을 같이 켜면 검수본과 같은 씬의 도로 벡터·카메라 투영·BEV 마스크가 학습 묶음에 들어간다.

```sh
.venv/bin/python tools/session_queue.py "$prepared_recording" \
  --queue ./scene-processing --scene scene-0103 --scene scene-0916 \
  --model tiny --score .35 --sweeps --export-approved --runner ./build/perception_studio \
  --road-map-cache ./nuScenes-map-cache \
  --python-root ./modules/lidar/python --detector-config "$detector_config"
# 같은 명령으로 변경분 갱신과 중단 후 재개.
./build/perception_studio vision --session "$prepared_recording" --session-review detection
```

`detector_config`는 앱의 검출기 설정 파일이다. Linux 기본 경로는 `~/.config/lidar_viewer/detector.cfg`다. 큐는 원본 녹화 바깥 폴더에 둔다. `queue.json`에 현재 작업, `history/`에 실행 이력, `artifacts/`에 버전별 결과를 저장한다. 씬별 내보내기 폴더의 `exports.json`에 학습 묶음 경로와 프레임·박스 개수를 기록한다. 한 큐는 한 작업자가 처리하며, 원본 LiDAR 모델과 기존 nuScenes 투영·평가기·트랙 검수 도구를 그대로 호출한다.

Mini-val 두 씬의 실제 788스캔·81키프레임·486개 카메라 영상으로 검증했다. 같은 입력에서는 6단계 모두 재사용하고, 첫 씬의 전방 카메라 보정만 바꾸면 해당 씬의 입력 검사와 라벨만 갱신했다. 실제 투영 라벨 40개가 바뀌었고, LiDAR 검출·다른 씬·저장한 승인 리비전은 유지됐다. 앱의 **Update results**, 카메라 검수 재열기와 640px 창 배치도 확인했다. [실험 기록](experiments/scene-queue-mini-val.json)

### 모티프드라이브 공고와 프로젝트 범위

| 공고 | Möbius에서 구현할 흐름 |
| --- | --- |
| Senior LiDAR Algorithm Engineer | 주행 로그의 센서 보정·동기화 → LiDAR·IMU·GNSS 위치 추정과 반복 주행 정합 → 정적 지도, 객체·도로 구조 자동 라벨 → 카메라 투영 및 변경분 재처리. [공고](https://www.wanted.co.kr/wd/401190) |
| Perception Engineer | 멀티카메라 3D 검출의 BEV·Perspective View 비교, 시간 정보와 장면 표현 실험, 벡터 지도·3D Occupancy 예측. LiDAR 검수 라벨을 카메라 모델 학습에 연결. [공고](https://www.wanted.co.kr/wd/401193) |
| E2E/VLA Engineer | 인식 인코더와 플래너 공동학습, 모방학습·강화학습, 폐루프 평가, 언어 추론과 주행 궤적 연결, GPU 추론 최적화. [공고](https://www.wanted.co.kr/wd/401192) |

LiDAR 라벨 작업의 재현 기준점은 `cc9fbef`. nuScenes 원본 가져오기, 카메라 보정·시간 검사, CenterPoint 검출, 트랙 ID 병합·보간·재평가, 승인 라벨 묶음 내보내기를 검증했다. Mini 두 씬 788스캔에서 검증용 수정 후 ID 변경이 각각 14 → 13회, 16 → 15회로 줄었고, 묶음은 Vision·LiDAR와 Python 로더에서 다시 읽었다. Boreas 다중 세션 정합과 NAVSIM warmup 220개 및 NAVhard 3개 그룹 평가도 재현했다.

이후 원본 BEVFormer Mini 평가·짧은 학습·학습 전후 모델 비교, CVPR 2026 MonoIA KITTI 추론, SpatialRetrievalAD 지도 평가, 원본 Occupancy Mini-val 평가, NAVSIM 원본 차량 상태·카메라 공동학습과 저장 모델 재검증을 추가했다. 카메라 공동학습은 8회 갱신의 제한 실행이며 본격 학습, 지도·Occupancy 모델 CUDA 실행, 폐루프/RL·VLA 학습은 후속 작업이다. [검증 내역](ROADMAP.md)

### LiDAR 라벨 생성과 검증 기준

1. **입력 연결.** nuScenes `scene-0103`, `scene-0916`의 원본 스캔, `frames.jsonl`의 스캔 시각·`world_from_lidar`, 저장한 `ReviewedTracklets`를 씬·LiDAR 토큰·정수 나노초로 연결한다. 트랙 리뷰는 카메라 키프레임에 있으므로 첫 구현도 같은 키프레임에서 시작한다. [트랙 변환과 평가](../tools/nuscenes_track_review.py) · [트랙 검수 코어](../src/track_review.cpp)
2. **객체별 누적.** 검수 트랙에서 실제 스캔의 박스 안 점을 잘라내고, 스캔마다 박스 중심·회전을 적용해 동일한 객체 좌표계로 옮긴다. 원본 LiDAR 토큰과 트랙 ID, 관측·트래커 예측·보간 이력을 보존한다. 가림 구간은 다른 시점의 실측 점으로 채우고, 실측이 없는 구간은 미관측으로 남긴다. 박스 겹침과 지면·옆 차량의 점 혼입을 사례로 확인한다. [박스 내부 점 판정](../tools/static_scene.py) · [승인 묶음 로더](../tools/reviewed_scene_dataset.py)
3. **앱과 평가 연결.** 동일한 차량의 단일 스캔과 누적 점군, 동일한 pose·복셀 설정의 원본과 동적 점 제거 지도를 비교한다. 두 씬에서 이동 차량·정차 차량·가림 사례를 확인한다. 참조 점을 확보한 사례는 객체 점 순도·동적 점 제거율·정적 점 보존율을 집계하고, 사용한 참조 기준을 보고서에 적는다. 기존 [`static_scene.py`](../tools/static_scene.py)의 움직임 판정과 지도 비교 경로를 먼저 재사용한다.
4. **완료 기준.** 같은 입력과 트랙 리비전으로 결과 재생성, 점군과 지도를 Studio에서 다시 열기, 원본·검수본·모델 리비전·실행 설정·비교 결과 저장, 관련 회귀 테스트 통과. 원본 알고리즘은 서브모듈이나 별도 런타임에 고정하고 Studio에서는 데이터 변환·실행·검수 UI를 담당한다.

### 새 컴퓨터에서 빌드와 CUDA 확인

아래는 Ubuntu 24.04 x86-64 기준이다. Windows에서 아래 Bash 명령을 쓰려면 WSL2 Ubuntu를 준비하고 WSL 안에서 `nvidia-smi`를 확인한다. 공통 빌드 명령은 [빌드](#빌드)에 있다. 저장소가 이미 있으면 `git switch main`, `git pull --ff-only`, `git submodule update --init --recursive` 순서로 맞춘다. [NVIDIA WSL 안내](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

```sh
sudo apt update
sudo apt install build-essential git cmake ninja-build python3-venv \
  libglfw3-dev libglew-dev nlohmann-json3-dev libeigen3-dev libboost-dev \
  libopencv-dev libassimp-dev libpcl-dev libceres-dev libnanoflann-dev \
  libcurl4-openssl-dev libssl-dev libarchive-dev libhdf5-dev libblosc-dev \
  libsqlite3-dev zlib1g-dev libtbb-dev libyaml-cpp-dev zenity
nvidia-smi
```

- **앱의 CenterPoint 추론.** 공통 빌드를 끝낸 뒤 `.venv/bin/python modules/lidar/tools/setup_detector.py --model tiny --cuda`로 CUDA용 ONNX Runtime과 가중치를 준비한다. `result/native/timings.tsv`의 `provider` 또는 앱 검출 상태에서 `CUDAExecutionProvider`를 확인한다. 이전 수치는 `CPUExecutionProvider`에서 얻은 기준값이다. 동일 provider·모델·설정으로 수치 재현을 확인하고, GPU 실행은 별도 결과로 기록한다. [검출기 설치 안내](https://github.com/YooJuno/lidar_studio/blob/4f1ebe2d675c9b261c58448a661d0de4859f88fa/docs/guide.md#사람차량-인식--원본-tier-iv-모델)
- **C++ CUDA와 학습 환경.** C++ 지면 분리·클러스터링 가속을 사용할 때는 `nvcc`에 맞춰 `-DLIDAR_VIEWER_ENABLE_CUDA=ON`과 GPU의 `LIDAR_VIEWER_CUDA_ARCHITECTURES`를 지정한다. PyTorch 학습은 모델별 별도 환경에서 원저자 Python·PyTorch·CUDA 확장 버전을 맞추고 `torch.cuda.is_available()`과 짧은 공식 추론을 먼저 확인한다. NAVSIM은 [기존 별도 환경](#navsim-v2-평가)을 재현한다. [PyTorch CUDA 설치](https://pytorch.org/get-started/locally/)

### nuScenes 두 씬 기준선 재현

앱의 **Driving examples → Download nuScenes Mini…**에서 공식 Mini 아카이브를 내려받고 압축을 푼다. 다운로드 진행과 취소를 지원하며, 다시 실행하면 서버의 파일 버전을 확인해 중단 지점부터 이어받는다. 완료 후 씬 선택에서 scene-0103, scene-0916을 가져온다. 다운로드와 원본 센서는 Linux의 ~/.local/share/perception-studio/datasets/nuscenes-mini에 보관한다. [공식 Mini 다운로드 안내](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html)

공식 nuScenes Mini 압축을 `$HOME/Datasets/nuScenes`에 푼다. 같은 최상위 디렉터리에 `v1.0-mini`, `samples`, `sweeps`가 있어야 한다. 아래 명령은 앱이 검색하는 Linux 캐시에 세션과 실행 결과를 만들고, 원본 데이터는 지정한 경로에 둔다. [nuScenes 다운로드](https://www.nuscenes.org/download)

```bash
set -o pipefail
studio_python="$PWD/.venv/bin/python"
studio_app="$PWD/build/perception_studio"
studio_data="$HOME/.local/share/perception-studio"
nuscenes_root="$HOME/Datasets/nuScenes"

recording=$(
  "$studio_python" tools/nuscenes_import.py "$nuscenes_root" --version v1.0-mini \
    --scene scene-0103 --scene scene-0916 --cache "$studio_data/datasets/nuscenes-imports" |
    tail -n 1 | "$studio_python" -c 'import json, sys; print(json.load(sys.stdin)["recording"])'
) || exit 1

for scene in scene-0103 scene-0916; do
  run="$studio_data/detection-runs/$scene/$(date +%s%N)-handoff"
  "$studio_python" tools/nuscenes_detection.py "$recording" --scene "$scene" \
    --model tiny --score .35 --sweeps --runner "$studio_app" --output "$run" || exit 1
  "$studio_python" tools/nuscenes_track_review.py "$recording" --run "$run/result" || exit 1
  cut -f7 "$run/result/native/timings.tsv" | sort -u
done

"$studio_app" vision --session "$recording" --session-review detection
```

가져오기 결과는 81키프레임, 실행 결과는 `scene-0103` 389스캔과 `scene-0916` 399스캔이다. **Review tracks…**의 ID 변경 행에서 이전·현재 스캔을 열고 ID 병합과 **Propose gaps**를 검토한 뒤 **Export revision**으로 저장한다. `result/track-review/reviews/vN/tracks.json`이 다음 작업의 편집 입력이다. **Compare saved revision**으로 재평가하고 **Export approved track boxes…**로 옮길 수 있는 묶음을 만든다. 이전 컴퓨터에서 복사한 승인 묶음은 `tools/reviewed_scene_dataset.py`로 곧바로 읽을 수 있다. 가져오기 캐시와 원본 추론 실행에는 센서 파일의 절대 경로가 기록되므로, 새 컴퓨터에서는 위 절차로 해당 경로를 다시 만든다.

기존 Mac 검증 묶음은 `~/Library/Application Support/Perception Studio/datasets/nuscenes-mini/verification` 아래의 `native-track-review-*/scene-*/reviewed-tracks`에 있다. 묶음 폴더를 통째로 복사하면 센서와 승인 라벨을 다시 열 수 있다. 씬 전체의 수정 작업에는 위에서 다시 만든 주행 세션과 트랙 검수본을 사용한다.

기존 CPU 검증에 사용한 병합은 `scene-0103`에서 ID 185를 156으로, `scene-0916`에서 ID 86을 32로 연결한 사례다. CPU 기준선이 필요하면 검출 설치 명령에서 `--cuda`를 빼고 `CPUExecutionProvider`를 확인한다. CUDA 실행에서도 새 결과의 ID 변경 행으로 실제 대응을 확인한다. 명령으로 비교·내보내기를 재현할 때는 현재 씬의 `run`, `scene`, 실제 리비전 번호와 새 출력 폴더를 지정한다.

```bash
revision="$run/result/track-review/reviews/v1/tracks.json"
"$studio_python" tools/nuscenes_track_review.py "$recording" --run "$run/result" --revision "$revision"
"$studio_app" --export-reviewed-scene "$recording" --labels "$run/result/labels" \
  --scene "$scene" --track-revision "$revision" --output "$run/reviewed-tracks"
"$studio_python" tools/reviewed_scene_dataset.py "$run/reviewed-tracks"
```

### 모티프드라이브 후속 순서

| 단계 | 다음 산출물 |
| --- | --- |
| 2. 정밀 위치와 기준 지도 | Boreas 반복 주행의 deskew·LIO·GNSS 단절 평가. 동일 기준 pose로 ATE·RPE와 지도 중첩을 비교. [오도메트리 평가](#lidar-오도메트리-정량-평가) |
| 3. 도로 구조와 학습 데이터 | nuScenes 도로 벡터·BEV 마스크·카메라 투영, 승인 학습 묶음과 씬별 갱신, MapTR 벡터 AP와 오류 검수. 다음은 전체 validation·CUDA 확인과 재구성 지도 버전 관리. [도로 구조 라벨](#nuscenes-도로-구조-라벨) · [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D) |
| 4. 멀티카메라 모델 | CUDA에서 원본 체크포인트로 동일 nuScenes validation을 먼저 평가. mAP·NDS·지연·메모리를 기록한 뒤 공식 라벨 학습과 LiDAR 후보 라벨을 추가한 학습을 비교. [BEVFormer](https://github.com/fundamentalvision/BEVFormer) · [DETR3D](https://github.com/WangYueFt/detr3d) |
| 5–6. E2E·VLA·World Model | NAVSIM 기준선·단기 카메라 공동학습, Alpamayo 궤적과 설명 검수. 다음은 반응형 시뮬레이터의 폐루프·RL 비교, 언어 입력과 미래 장면 표현 효과 비교. [NAVSIM v2 평가](#navsim-v2-평가) · [모티프드라이브 E2E/VLA 공고](https://www.wanted.co.kr/wd/401192) |

### 스트라드비젼 서라운드 추적

[Algorithm Engineer 공고](https://stradvision.career.greetinghr.com/ko/o/166953)의 주행·주차 인식과 성능 평가 과제. **Analysis → Tracks & tests → Surround tracking**에서 시작. 차량 제어 없이 공개 녹화 데이터로 비교.

| 탭 | 실행 | 확인할 내용 |
| --- | --- | --- |
| Tracking | nuScenes Mini 다운로드 → Track nuScenes Mini | 6개 카메라와 LiDAR의 차량·보행자 추적. 표에서 모델을 선택하고 15 m·30 m 범위 전환 |
| Tracking → 3D detections | Camera + LiDAR recovery 실행 → Track 3D detections | 실제 3D 검출을 입력으로 LiDAR KF, 융합 KF, 두 관측으로 확정하는 융합 KF·EKF 비교 |
| Tracking → Camera overlap | 센서 추적 후 Compare overlaps | 겹치는 두 카메라에서 동일 객체의 ID 분리, 다른 객체의 ID 병합, 한쪽 또는 양쪽 누락 검수 |
| Tracking → Vehicle axis | 센서 추적 후 Fit vehicle axes | 차량별 LiDAR 점과 카메라 영상, 최소 면적·L자 피팅의 차체 축 오차 비교 |
| Tracking → CAN motion | Track nuScenes Mini | 같은 카메라·LiDAR KF에서 기록 위치, 자전거, 4륜 전환. Vehicle settings는 Vehicle motion 탭과 공유 |
| Road and obstacles | 프레임 선택 → Segment six views | 6개 영상의 도로·보도·교통 참여자 분할, LiDAR 기반 10 cm 격자. 검은 영역은 미관측 |
| Parking slots | DMPR-PS 또는 VPS-Net 선택 → Slanted 48 / Run all 2,338 | 같은 사진에서 구획 방향과 점유 상태 비교. Next slot error와 Next occupancy error로 오류 검수 |
| Parking slots → Camera alignment | Example · four fisheyes 또는 보정된 surround.json 열기 | 주차 탑뷰에서 겹치는 카메라 영상의 대응점과 가로·세로 오프셋 측정 |
| Datasets → Sources → Parking recordings | Data 1 또는 Data 3 → First 120 또는 전체 실행 → Open in Scene | 지하주차장 영상과 휠·IMU. Scene에서 재생하고 왼쪽 Analysis에서 Past + current, Single frame, Offline, VPS-Net 비교 |
| Parking recordings → Local recording | Open BEV folder... → 영상 폴더 선택 → Open in Scene | 직접 수집한 주차 영상과 센서·정답 동기화, 후진 구획 검출 및 점유 오판 집계 |
| Vehicle motion → Reverse tracking | Track 3 drives | 6방향 카메라와 CAN을 동기화해 후진 중 차량·보행자 ID 변경 및 누락 검수 |
| Vehicle motion → Parking gaps | Compare KF and EKF | 주차장 궤적에서 1초·2초 관측을 가린 뒤 위치 예측 비교 |
| Vehicle motion → CAN odometry | Compare CAN models | 실제 조향각과 바퀴 속도로 계산한 자전거·4륜 모델 경로를 기록된 위치와 비교. Vehicle settings에서 차량 치수 변경 후 재실행 |

**추적** · nuScenes Mini 10개 씬, 404개 시점, 영상 2,424장. [30 m 포함 전체 측정값](experiments/surround-tracking.json)

| 15 m 이내 | IDF1 ↑ | ID 변경 ↓ | 누락 ↓ | 대응 위치 오차 중앙값 ↓ | 주차 라벨 추정 속도 중앙값 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Camera KF | 47.7% | 117 | 988 | 1.08 m | 1.16 m/s |
| Fusion KF | 71.0% | 108 | 339 | 0.23 m | 0.70 m/s |
| Camera EKF | 46.3% | 144 | 991 | 1.08 m | 1.25 m/s |
| Fusion EKF | 70.1% | 136 | 341 | 0.24 m | 0.67 m/s |
| Fusion Stop | 70.8% | 113 | 336 | 0.22 m | 0.05 m/s |
| Fusion Link · 오프라인 | 72.9% | 100 | 339 | 0.23 m | 0.70 m/s |
| Fusion HSV | 70.6% | 112 | 339 | 0.23 m | 0.65 m/s |

- **입력** — YOLOX-s 검출, 보정값, 기록된 차량 자세. Camera는 상자 하단의 평지 투영, Fusion은 상자 안의 LiDAR 깊이 군집과 물체 폭을 이용한 중심 추정. 지지가 부족한 경우 기존 투영 사용. 노란 점은 추정에 쓴 반사점, 회색은 검출이 끊긴 동안의 예측 위치.
- **카메라 전환** — Next view change에서 전후 영상을 열고 모델 행을 바꾸면 같은 대상을 비교. Next missing으로 한쪽 이상에서 대응을 놓친 장면 확인. 흰 원은 3D 라벨 중심을 투영한 위치. 이전 보고서는 Run again으로 갱신.
- **[전환 평가](experiments/surround-crossings.json)** — 750 ms 이내 연속 라벨의 가시성이 모두 60% 이상일 때, 중심과 영상 가장자리 사이의 정규화 여유가 가장 큰 카메라가 바뀐 경우를 집계. 가시성은 장면 단위이며 카메라별 가림이나 촬영 시차에 따른 물체 이동은 별도 보정하지 않음. 양쪽 지정 영상에서 같은 ID가 관측돼야 유지로 인정. 15 m 이내 287건에서 Camera KF는 유지 120·변경 18·미대응 149건, Fusion KF는 유지 211·변경 15·미대응 61건.
- **검수** — Next ID switch는 ID 변경, Parked car drift는 주차 차량 라벨에 연속 대응한 동일 ID의 추정 속도가 0.5 m/s를 넘는 장면. Position error and timing에서 지연 및 오차 확인.
- **평가** — 추적 완료 후에만 정답 사용. 같은 종류·수평 거리 2 m 이내에서 TrackEval 1.3.0의 CLEAR와 Identity로 대응. 추적기마다 대응 표본 수가 다르며 nuScenes 공식 순위용 점수와 별도. Fusion Stop은 위치 변화가 작은 차량의 속도를 0 쪽으로 보정. 30 m에서 실제 변위 기준 속도 1 m/s 초과인 연속 관측 421쌍 중 2쌍을 0.5 m/s 이하로 추정.

**위치 불확실성** · Tracking → Sensors에서 **Camera KF**, **Camera EKF**, **Fusion KF**, **Fusion EKF** 중 하나를 고르고 **Position uncertainty**를 연다. 수평 위치 공분산으로 계산한 95% 타원 안에 정답 중심이 들어간 비율을 관측 갱신과 예측 전용 프레임별로 표시한다. 선택한 15 m 또는 30 m 범위에서 같은 종류·2 m 이내로 대응한 표본만 집계하므로, 검출 누락과 2 m 밖의 오차는 기존 점수에서 확인한다. **Next outside ellipse**는 타원 밖 사례를 공분산으로 정규화한 제곱 오차(NEES) 순으로 최대 100개 보여준다. 탑뷰의 주황색 타원은 추정 위치 범위, 흰 원은 정답 중심이다. 기존 보고서에서는 **Run again**으로 이 항목을 생성한다.

Ubuntu의 nuScenes Mini 전체 10개 씬에서 실제 카메라 영상 2,424장과 LiDAR 404스캔을 처리했다. 15 m 이내에서 관측 갱신의 타원 포함률은 Camera KF 56.5%, Camera EKF 56.3%, Fusion KF 85.9%, Fusion EKF 84.9%였다. Fusion KF의 예측 전용 표본은 155건 중 149건(96.1%)이 타원 안에 들어왔다. [15 m·30 m, 주차장·야간 씬 측정 결과](experiments/surround-position-uncertainty.json)

**융합 3D 검출 추적** · **Datasets → Sources → Driving examples → nuScenes · Camera + LiDAR recovery**의 결과를 만든 뒤 **Analysis → Tracks & tests → Surround tracking → Tracking → 3D detections**에서 실행한다. LiDAR 좌표의 CenterPoint 3D 박스 중심을 기록된 차량 자세와 보정값으로 월드 좌표에 옮겨 차량·보행자 ID를 연결한다. 확정 모드에서 카메라가 복구한 약한 검출로 시작한 ID는 같은 트랙에 두 번째 관측이 연결될 때 표시한다. 추적에는 현재까지의 관측만 사용하며 공식 라벨은 이후 TrackEval 1.3.0 평가에 사용한다. **Next ID switch**로 ID 변경 사례를 검수할 수 있다.

| nuScenes Mini · 10개 씬 · 404프레임 · 30 m 이내 | IDF1 ↑ | ID 변경 ↓ | 누락 ↓ | 오탐 ↓ |
| --- | ---: | ---: | ---: | ---: |
| LiDAR KF | 50.7% | 204 | 3,763 | 410 |
| 융합 KF | 58.2% | 238 | 3,145 | 475 |
| 확정형 융합 KF | 57.2% | 193 | 3,297 | 464 |
| 확정형 융합 EKF | 57.6% | 189 | 3,304 | 465 |

**색 정보로 ID 비교** · Tracking → Sensors → **Fusion HSV → Compare KF**. 전환 결과가 달라진 장면에서 **Fusion KF** 행을 누르면 같은 대상의 기존 추적 결과를 확인할 수 있다. HSV는 위치·속도 조건을 통과한 후보에 대해 직전 관측과 현재 영상의 중앙 영역 색 분포를 비교한다. 여러 카메라에 보일 때는 가장 유사한 조합을 사용한다. 색을 구분하기 어려운 차량, 잘린 상자, 조명 변화에서 잘못 연결될 수 있다.

| 전환 시 ID 유지 | Fusion KF | Fusion HSV | HSV만 성공 | KF만 성공 |
| --- | ---: | ---: | ---: | ---: |
| 15 m | 211 / 287 | 213 / 287 | 15 | 13 |
| 30 m | 345 / 589 | 354 / 589 | 24 | 15 |

[측정 결과](experiments/surround-appearance.json)에서 전체 ID 변경은 30 m 기준 477 → 449건, 15 m 기준 108 → 112건. 기본 선택은 Fusion KF 유지. macOS arm64에서 영상 읽기·색 추출·필터의 중앙값은 직렬 22.5 ms, 3개 작업 스레드 11.7 ms. 검출·깊이 투영 제외. 두 실행의 404프레임 추적 결과가 일치했다.

**CPU 처리 시간** · Tracking → Sensors → Profile CPU에서 Run serial과 Run auto로 OpenCV 병렬 처리 끔·자동 비교. 모델 준비와 1회 예열 후 10개 씬의 첫 3프레임씩 총 30묶음 측정. 각 묶음은 6장 읽기와 디코딩, 캐시 없는 YOLOX-s 순차 추론, LiDAR 읽기·투영, Fusion KF. 영상 표시와 사후 평가 시간 제외. Copy report는 입력 및 가중치 해시와 측정 환경을 포함한 JSON 복사.

[macOS arm64, OpenCV 4.11.0 측정](experiments/surround-profile.json)에서 전체 시간 중앙값은 병렬 처리 끔 2,187 ms, 자동 865 ms. 자동 설정에서 1.15묶음/초, 작업 프로세스 최대 상주 메모리 675 MiB. 실제 사용 스레드 수는 운영체제와 백엔드에 따라 달라짐.

**가림 전후 ID** · Tracking → After occlusion에서 ID가 바뀐 사례부터 전후 영상과 확대 화면 확인. [nuScenes Mini 가시성별 결과](experiments/surround-visibility.json). 동일 씬·거리 안에서 같은 객체의 주석이 연속되고, 가시성이 60% 이상에서 0–40% 구간을 거쳐 60% 이상으로 돌아온 경우만 포함. 양 끝에서 실제로 관측해 정답과 연결한 경우만 ID 유지 여부를 비교. 예측만 이어진 프레임은 제외.

15 m 이내 404프레임에서 가림 구간 27건. Fusion KF는 직전에 24건, 양쪽에서 21건을 관측했고 17건에서 같은 ID를 유지. Camera KF는 각각 12건, 7건, 3건. 가시성 라벨은 사후 평가에만 사용.

**끊긴 ID 연결** · Tracking → Fusion Link → Review links. 같은 씬에서 최대 3초 간격으로 분리된 Fusion KF 궤적을 양방향 속도 예측과 영상 색 분포로 대조. 이후 장면까지 사용하며 관측 위치와 누락 수는 그대로 유지. [30 m 이내](experiments/surround-relink.json) ID 변경 477 → 461회, 가림 전후 ID 유지 35 → 39건(양쪽 관측 64건). 연결 전 KF 기준으로 정답 ID 일치 16건, 불일치 1건, 판정 불가 3건. 불일치부터 양쪽 카메라로 검수.

**겹치는 카메라의 ID 검수** · **Tracking → Camera overlap → Compare overlaps**. 15 m·30 m 범위와 카메라 조합을 고른 뒤 표의 건수를 클릭해 해당 사례로 이동. **Fusion KF**와 **Pair assignment**를 전환해 같은 장면의 ID를 대조. 흰 상자는 투영한 nuScenes 라벨, 청록 상자는 대응 검출. **Case details → Copy case**로 두 방식의 결과와 카메라 촬영 시각 차이, 원본 추적 해시를 복사.

[10개 씬 404프레임](experiments/stradvision-overlapping-cameras.json)에서 30 m 이내 차량·보행자 224건을 비교. 카메라 쌍에 일대일 연결과 역투영 검사를 적용했을 때, 다른 물체에 같은 ID가 붙은 경우는 6 → 4건. 같은 물체가 두 카메라에서 같은 ID로 연결된 경우는 115 → 114건. 기본 추적은 Fusion KF. 평가 대상은 가시성과 투영 상자 크기로 선별하며, 움직이는 객체는 카메라 촬영 시각에 따라 투영 위치가 달라질 수 있음.

**차체 축 추정** · Tracking → Vehicle axis. Fusion KF 차량 중심 반경 2.8 m와 카메라 상자 안의 반사점 사용. 20점 미만, 최소 면적 사각형의 긴 변이 2.4 m 미만, 짧은 변이 2.7 m 초과 또는 장단비가 1.3 미만인 관측은 제외. 정답은 피팅 후 2 m 이내 차량끼리 일대일 대응. 각도 오차는 앞뒤를 구분하지 않는 0–90° 범위. 흰 선은 정답 축, 주황은 최소 면적, 청록은 L자 피팅. 축 길이는 구분용.

[30 m 이내 관측 3,207건](experiments/surround-axes.json) 중 후보 1,408건, 채점 1,262건. OpenCV 최소 면적 사각형과 [PythonRobotics L자 피팅](https://github.com/AtsushiSakai/PythonRobotics/tree/ef64608ceb0012f2a0b3d532fddc80243e807cfa/Mapping/rectangle_fitting)의 중앙값은 각각 4.83°와 1.73°, 90백분위는 56.08°와 60.09°. Next large error는 L자 오차 30° 이상, Next disagreement는 두 방법의 추정 차이 20° 이상인 사례로 이동.

**차량 앞뒤 방향** · **Tracking → Vehicle axis → Heading**. 시속 3.6 km 이상이고 속도 벡터가 L자 축에서 25° 이내면 **Motion sign**으로 앞뒤를 추정한다. **Track continuity**는 연속 두 관측에서 방향이 일치하면 초기화하고, 이후 축 변화가 40° 이내이며 관측 간격이 0.8초 이하일 때 앞뒤를 유지한다. 실제 후진에서도 속도 방향과 차량 앞면 방향이 달라질 수 있어 **Next reversed heading**에서 공식 박스와 영상으로 확인한다. **Next retained heading**은 현재 속도에서 방향 근거가 부족한 사례로 이동한다. 기존 결과는 **Run again**으로 갱신한다.

두 방법 모두 추정한 182건에서 뒤집힌 방향이 각각 5건. 연속 추정으로 추가 표시된 35건에서는 6건이 뒤집혔다. [두 방식의 범위와 오차](experiments/stradvision-heading-slot-shape.json)

**추적 누락 검수** · [객체 점군 누적](#검수-트랙의-객체-점군-누적)에서 **Review gaps → Verify with Mini**로 앞뒤 실측의 객체 ID와 복원 위치 대조.

**주행 영상 분할 검수** · Road and obstacles → Compare with LiDAR labels → 10 scene starts 또는 All 404 frames → Evaluate. [nuScenes lidarseg Mini](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html) 주석 약 1.8 MB를 별도 내려받아 해시 검증. 평가 중단 후 재실행 시 저장된 분할 마스크 재사용.

- **Review most errors** — 표에서 분류 항목을 선택하면 누락과 과검출 합계가 가장 큰 프레임과 그 안의 카메라로 이동. Label errors에서 분홍색은 누락, 노란색은 과검출. 체크를 풀면 분할 영상 확인.
- **집계 단위** — 한 픽셀에 겹친 점 중 가장 가까운 점만 채택. 카메라가 겹치면 광축에 가장 가까운 시점으로 한 번만 집계. 자차와 노이즈 제외. 도로는 주행 가능 표면, 교통 참여자는 사람과 탈것을 묶어 비교. 카메라와 LiDAR의 시차·가림·분류 기준 차이가 포함된 투영 일치도.
- [전체 404프레임](experiments/surround-lidarseg-all.json)에서 영상 2,424장, 유효 점 8,058,182개. 도로 IoU 78.6%, 보도 35.4%, 교통 참여자 64.5%. 보도는 정밀도 57.3%, 재현율 48.0%로 누락이 많음. [10개 씬의 첫 프레임](experiments/surround-lidarseg-scenes.json)만 선택한 결과는 전체 평가의 해당 10개 프레임과 일치.

**차량 앞뒤 근거리 검수** · **Road and obstacles → Segment six views → Near vehicle**. 차량 앞뒤의 좁은 구간에서 범퍼 기준 가장 가까운 높은 반사점과 도로가 관측된 1 m 구간 수를 보여준다. **Corridor settings**에서 폭·거리·범퍼 위치·최소 높이를 조절. 기본 폭 2.2 m, 범퍼 바깥 8 m, 높이 22 cm–2.3 m. 반사점이 없는 영역은 검은 배경으로 남는다.

- **Use road plane**으로 자차 좌표 높이와 주변 도로 평면 기준 높이를 전환. 카메라가 도로로 분류한 위치의 LiDAR 점으로 평면을 맞춘다. 제한된 관측으로 평면을 계산할 수 없으면 자차 좌표 높이 사용.
- **Reference returns**는 별도로 맞춘 공식 도로 평면에서 높이 범위를 적용한 lidarseg 구조물의 위치를 표시. **Compare with LiDAR labels → Near-field evaluation**에서 두 높이 기준의 대응·추가·누락 비교. **Inspect largest reduction**은 선택한 앞 또는 뒤 구간에서 추가가 가장 많이 줄어든 녹화를 연다. 이전 결과는 **Recheck**로 갱신.
- [nuScenes Mini 404프레임 검증](experiments/stradvision-near-field.json)에서 카메라 도로 평면은 400장으로 계산. 앞쪽 추가 반사점은 144 → 10개, 누락 192 → 161개. 뒤쪽 추가 반사점은 1,354 → 248개, 누락 130 → 141개. 녹화된 반사점에 대한 비교로, 데이터에서 관측되지 않은 영역은 별도 확인이 필요하다.

**주차 탑뷰 정합 검수** · **Parking slots → Camera alignment**. 인접 카메라를 선택하고 **Surround view**로 전체 합성 화면에서 겹침 위치를 확인. 각 카메라가 같은 바닥 좌표에 투영한 영상을 나란히 비교. 자동 SIFT 후보는 분리 거리가 큰 순서로 탐색. **Measure manually**에서 같은 바닥 점을 두 영상에 찍으면 픽셀 단위 거리를 표시. 시각이 들어 있는 로컬 `surround.json`은 카메라별 촬영 시차를 보여 주며 프레임을 골라 검사할 수 있음. [네 대의 실제 어안 영상과 원본 보정을 사용한 예제](experiments/parking-avm-alignment.json)

**Save measurement**로 현재 점을 저장하거나 **Save & next**로 다음 프레임에서 계속 측정. **Saved measurements**에서 프레임 번호를 누르면 카메라 쌍과 저장한 점을 복원. **Copy CSV**로 녹화에 저장된 좌표·오프셋·카메라 시차를 복사. 새로 분석한 프레임의 측정값에는 원본 영상과 보정의 해시도 기록해 입력이 바뀐 프레임과 구분한다.

여러 프레임이 있는 녹화는 **Sequence scan**에서 시작·끝·간격을 선택. 카메라 쌍별 대응점 수, 오프셋 중앙값·90백분위, 촬영 시차를 그래프로 비교. 대응점이 세 개 미만인 프레임의 오프셋은 공백으로 표시. **Open largest value**로 가장 큰 값의 프레임을 열거나 그래프에서 선택한 프레임을 검수.

**ParkOcc sample** · Scene 25의 약 156초에서 32개 시점을 추린 예제. 앱에서 네 카메라 영상·원본 보정·LiDAR를 약 95 MB 내려받아 해시 검증. 각 시점의 LiDAR로 바닥을 추정하고, 원본 OCamCalib 모델로 4 cm/px의 탑뷰에 투영. 녹화에는 프레임 시각이 있으며 개별 카메라의 노출 시각은 제공되지 않음. [ParkOcc 32프레임 측정](experiments/parkocc-surround-alignment.json)

**LiDAR-supported matches**는 대응점 양쪽 근처에 바닥 반사점이 있는 후보만 표시. 같은 영상 위치에 더 가까운 높은 반사점이 있으면 제외. 한 프레임 검사와 구간 그래프에서 필터를 전환해 후보 수와 오프셋 분포 비교. ParkOcc의 앞·좌 카메라 후보 185개 중 89개에 바닥 근거가 확인됨. [카메라 쌍별 집계](experiments/parkocc-surround-alignment.json)

**LiDAR map**은 현재 ParkOcc 프레임을 20 cm 격자로 표시. **Obstacle height**에서 바닥 기준 최소·최대 높이를 조절. 흰색은 바닥 반사점이 있는 셀, 검은색은 지정 높이의 장애물 반사점이 있는 셀, 회색은 미확인 셀. **Export map**은 로컬 좌표(+x 전방, +y 왼쪽)의 PGM·YAML과 측정 범위를 저장. [Nav2 지도 파일 형식](https://github.com/ros-navigation/navigation2/blob/main/nav2_map_server/README.md)

**Map from poses**는 ParkOcc에 포함된 자세로 여러 LiDAR 스캔을 같은 좌표계에 누적. 바닥 높이 기준으로 지정한 층 범위의 점만 포함하고, 여러 프레임에서 관측된 장애물을 지도에 표시. 현재 프레임의 바닥 높이를 자동으로 쓰거나 시작 지점 바닥 대비 높이를 직접 선택. 앱에서 녹화 경로를 겹쳐 검수하고 **Copy map folder**로 PGM·YAML과 생성 조건을 복사할 수 있음. [시작 지점과 지하 구간 비교](experiments/parkocc-surround-alignment.json)

**Occupancy labels**는 선택한 ParkOcc 프레임의 공식 차량·벽·도로·주차·보행자 복셀을 내려받아 10cm 탑뷰로 표시. 지정한 바닥 상대 높이 안에서 장애물 라벨과 같은 셀 또는 수평 20cm 이내에 들어온 단일 LiDAR 스캔 반사점을 비교. 라벨 바깥의 반사점은 회색으로 표시하고 비교 분모는 라벨이 있는 셀로 한정. [ParkOcc 원본 규격](https://github.com/yty-sky/ParkOcc/blob/15f15ad3df2ce50879b1e2c72819de309c0a2da2/projects/mmdet3d_plugin/datasets/pipelines/loading.py) · [높이 조건별 실측](experiments/parkocc-surround-alignment.json)

같은 창의 **3D ray evidence**에서 LiDAR 원점부터 각 반사점까지 지나간 10cm 복셀을 계산. 차량·벽·보행자의 라벨 복셀을 직접 반사, 반사점 도달 전 통과, 광선 미통과로 표시. 탑뷰는 위에서 겹쳐 보이는 복셀을 열 단위로 표시하며 표는 원본 3D 복셀을 집계. [Amanatides–Woo 복셀 순회](https://www.eecs.yorku.ca/~amana/research/grid.pdf)

**Add adjacent scans**에서 앞뒤 최대 두 스캔씩 내려받아 ParkOcc가 제공한 자세로 기준 프레임에 정합. **Compare sweeps**에서 단일 스캔과 누적 스캔을 나란히 보고, 같은 기준 라벨 복셀 중 반사가 새롭게 관측된 수를 확인. 각 광선의 시작점은 해당 스캔의 LiDAR 위치를 사용. 이동 객체의 관측도 함께 누적되므로 시간 범위를 화면에 표시. [프레임 448 누적 결과](experiments/parkocc-surround-alignment.json)

**Camera projection**에서 전·후·좌·우 원본 어안 영상에 LiDAR를 거리색으로 투영. 4px 셀에서 카메라에 가장 가까운 반사점을 표시. **Published masks**에서 원본 2D 마스크 ID를 보고, **Cross-camera differences**에서 같은 반사점의 마스크 ID가 카메라 간에 달라지는 위치를 확인. 비교에 들어가는 시각은 ParkOcc의 프레임 그룹 시각. [OCam 투영과 마스크 로딩 코드](https://github.com/yty-sky/ParkOcc/blob/15f15ad3df2ce50879b1e2c72819de309c0a2da2/projects/mmdet3d_plugin/datasets/pipelines/loading.py)

**Occlusion check**에서 같은 영상 위치에 라벨 차량·벽·보행자가 0.50m 이상 앞서 있는 반사점을 표시. 이 후보를 제외한 공통 반사점 수와 마스크 ID가 다른 수를 보고서에 함께 저장. [ParkOcc 프레임 448 결과](experiments/parkocc-surround-alignment.json)

**Export point labels…**에서 현재 프레임을 학습·검수용 NPZ로 저장. `points_xyzi`와 `source_index`는 원본 LiDAR 점과 행 번호. `occupancy_id`는 점이 속한 공식 10cm 점유 복셀 클래스이고 값 `255`는 미라벨. 카메라별 원본 마스크 ID, 투영 여부, 가림 후보는 `camera_mask_id`, `camera_projected`, `camera_potential_occlusion`으로 제공. `metadata_utf8`에는 촬영 시각, 좌표계, 카메라 순서·보정값, 사용한 원본 파일의 SHA-256을 포함. [프레임 448 내보내기 결과](experiments/parkocc-surround-alignment.json)

**Export sequence…**에서 시작·끝 프레임과 간격을 정하고 폴더 선택. 선택 범위의 NPZ를 순서대로 저장하고 `point-labels.jsonl`에 프레임 번호, 기록 시각, 상대 경로, 파일 해시를 기록. Scene 25의 32개 예제 프레임을 한 번에 내보낼 수 있음. [32개 프레임 내보내기 결과](experiments/parkocc-surround-alignment.json)

**3D labels…**에서 같은 프레임의 실제 반사점과 전체 점유 라벨 복셀을 같은 각도로 전환. 차량·벽·보행자 등 원하는 클래스만 골라 회전하거나 탑뷰에서 확인. 화면 범위는 원본 라벨 격자와 같은 LiDAR 주변 20×20m.

### OccTrack360 도로 주행 라벨

**Research → OccTrack360**에서 Drive 06 또는 Drive 09를 골라 **Prepare drive**로 다운로드. 공식 프레임 대응표와 Velodyne 기록 시각으로 Drive 06은 96개 프레임·55초, Drive 09는 240개 프레임·125초를 재생. 원본 20cm 의미·인스턴스 복셀, 전방·좌우 어안 시야와 가시 영역을 확인. **Next observation**에서 같은 ID의 다음 관측으로 이동. [OccTrack360 데이터와 KITTI-360 이용 조건](https://huggingface.co/datasets/YouthZestLin/OccTrack360) · [공식 연구 코드](https://github.com/YouthZest-Lin/OccTrack360) · [Drive 06 실측](experiments/occtrack360-drive6.json) · [Drive 09 실측](experiments/occtrack360-drive9.json)

**Camera + LiDAR…**에서 대응하는 원본 카메라와 Velodyne 스캔을 내려받아 확인. 전방 영상과 좌·우 어안 영상에 공개 보정값으로 투영한 LiDAR 거리색을 표시. **Previous / Next**로 공개 영상이 있는 프레임 사이를 이동하고, **LiDAR pairs only**에서 카메라와 LiDAR가 함께 공개된 프레임만 탐색. 화면에 라벨 번호와 원본 카메라 촬영 번호를 표시. [KITTI-360 센서와 보정 파일](https://www.cvlibs.net/datasets/kitti-360/documentation.php)

인스턴스를 고른 뒤 **Track trail**에서 앞서 관측한 복셀 범위의 중심을 표시. 각 프레임의 중심을 공식 KITTI-360 자세로 같은 세계 좌표계에 모아 현재 LiDAR 좌표계에 다시 표현. 연속 관측 구간은 선으로 연결. [KITTI-360 좌표계와 자세 규격](https://www.cvlibs.net/datasets/kitti-360/documentation.php)

고른 인스턴스를 카메라에서 확인하려면 **Camera + LiDAR… → Selected track label**에서 원본 가시 영역 라벨을 표시. **Track LiDAR returns**에서 같은 ID의 라벨 복셀에 들어온 해당 스캔의 반사점을 표시. **Focus track**으로 표시 영역을 확대하고, 영상에서 휠로 확대·축소하거나 드래그로 이동.

같은 창의 **Projected labels**에서 저장할 카메라 라벨을 영상 위에 미리 확인. **Save training sample…**에서 원본 영상, 보정값, 픽셀별 클래스·인스턴스 ID, 투영된 객체 범위와 공개된 원본 Velodyne 스캔을 내보냄. 공개 복셀을 투영한 픽셀만 유효로 저장하고, 같은 영상 셀에 더 가까운 실제 LiDAR 반사점이 있으면 가려진 라벨을 제외. 카메라별 영상과 라벨 파일 해시, 라벨 근거는 `report.json`에서 확인.

학습 샘플의 `ego-motion.npz`에는 해당 스캔 기준 1초 전부터 3초 후까지 0.25초 간격으로 기록한 자차 자세를 저장. 현재 LiDAR 좌표계에서 X는 전방, Y는 좌측. 보간에 필요한 기록 자세가 부족한 시점은 `valid` 마스크로 표시.

**Ego history…**에서 현재 캡처까지 기록된 자세를 카메라 옆 평면도에서 확인한다. 현재 위치는 흰 화살표, 이전 궤적은 파란색이다. 기록 자세가 비는 구간은 끊어서 표시한다.

재생 화면의 좌표계 메뉴에서 **Fixed frame**을 고르면 첫 스캔의 LiDAR 위치를 원점으로 고정. 스캔과 인스턴스 관측을 KITTI-360 세계 좌표계에 정렬하고, LiDAR 위치·방향과 이동 경로를 표시. **Static map**에서 두 프레임 이상에 등장한 도로·건물·식생 라벨을 40cm 셀로 모아 고정 배경으로 표시. 차량과 보행자는 현재 프레임의 인스턴스 라벨을 사용. **Center LiDAR**로 현재 주행 지점을 확대.

**Static map → 2D map…**에서 도로의 지역별 높이를 기준으로 장애물 높이 범위를 지정. 흰색은 라벨로 확인한 도로·주차면, 검은색은 높이 범위에 들어온 고정 장애물, 회색은 도로 근거가 부족하거나 높이가 겹친 셀. 기본 장애물 높이 0.20–1.65m. **Save map…**으로 40cm 격자 PGM과 ROS 2 Nav2용 YAML을 저장. [Nav2 지도 모드와 임계값](https://docs.nav2.org/rolling/tutorials/general_tutorials/navigation2_with_keepout_filter/navigation2_with_keepout_filter/)

**Export dataset… → LiDAR point labels**에서 프레임 범위와 저장 폴더를 선택. 원본 Velodyne의 XYZI를 그대로 저장하고, 해당 점이 들어간 공식 복셀의 클래스·인스턴스 ID와 카메라 마스크를 NPZ에 기록. 라벨 유효 여부, 원본 촬영 번호, 재생 시각, LiDAR 자세도 함께 저장. 원본 스캔이 공개된 프레임을 내보내고, 빠진 스캔 번호는 결과의 `report.json`에 기록.

**Export dataset… → Camera + LiDAR samples**에서 같은 범위의 학습 샘플을 일괄 저장. 원본 영상과 LiDAR가 모두 공개된 프레임을 모아 투영 라벨과 자차 자세를 저장하고, `samples.jsonl`에 촬영 번호·시각·카메라·샘플 경로를 기록.

**Fill static labels from adjacent scans**를 켜면 바로 앞뒤 프레임을 공식 자세로 정합해, 두 프레임에서 같은 정적 클래스가 확인되는 미라벨 점을 채움. 차량·보행자 주변은 보완 대상에서 제외. NPZ의 `semantic_evidence`에서 미라벨(0), 현재 프레임 원본 라벨(1), 앞뒤 프레임으로 보완한 라벨(2)을 구분.

**Drive 06 → Fixed frame → Compare odometry…**에서 원본 Velodyne 스캔 141개를 받아 ICP·GICP·NDT·KISS-ICP를 실행. 14.63초, 약 93m 구간에서 네 방법에 공통으로 들어온 스캔의 APE와 5m 간격 RPE를 공식 KITTI-360 자세에 대조. 결과 창에서 정렬한 궤적을 비교하고, 오차가 큰 스캔을 LiDAR 뷰어에서 열 수 있음. [KITTI-360 자세 규격](https://www.cvlibs.net/datasets/kitti-360/documentation.php) · [KISS-ICP 원본](https://github.com/PRBonn/kiss-icp) · [Drive 06 도로 주행 실측](experiments/occtrack360-drive6-odometry.json)

**Position error**에서 같은 주행 거리에서의 위치 오차를 비교. **3D map**에서 방법별로 정합한 실제 점군과 추정 궤적을 회전·이동·확대하거나 탑뷰로 확인.

**주차 사진** · [Tongji PS2.0](https://cslinzhang.github.io/deepps/)의 어안 카메라 4대 합성 영상. 최초 실행 때 모델 소스, 가중치, 테스트 자료를 해시로 검증. 약 733 MB 이내, 실행 환경 별도. Quick test는 조건별 2장씩 12장. 모델 원본은 별도 폴더에 설치. 같은 2,338장, 정답 2,168개에서 입구 양 끝점을 각각 10 px 이내로 일대일 대응한 Studio 측정값.

| 검출기 | 정밀도 | 재현율 | 사선 구획 | 점유 상태 일치 | 빈자리 오판 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [DMPR-PS](experiments/parking-vision.json) | 99.0% | 95.5% | 53/81 | 2,043/2,050 | 6 |
| [VPS-Net](experiments/parking-vps.json) | 99.4% | 99.3% | 73/81 | 2,129/2,135 | 5 |

[DMPR-PS](https://github.com/Teoge/DMPR-PS)는 검출한 입구에 직각으로 구획을 가정. [VPS-Net](https://github.com/weili1457355863/VPS-Net)은 원본 YOLOv3 검출기와 67°·90°·129° 분류로 구획 방향을 추정. 대응된 2,153개 구획의 각도 오차는 모두 10° 이내. 점유 판정은 두 방식 모두 VPS-Net의 분류기를 사용. 정답과 연결된 구획에서 자차 등 제외 후 상태를 채점하므로 검출기에 따라 분모가 다름.

**연속 주차 영상** · [ParkRecon3D](https://huggingface.co/datasets/pipa83165/ParkRecon3D)의 지하주차장 합성 영상, 휠 속도, IMU. 선택한 녹화의 필요한 부분만 내려받아 SHA-256 확인. 중앙 1,260 × 1,260 px을 600 × 600 px로 변환. 화면에 두 끝점이 모두 있는 입구를 각 끝점 오차 0.4 m 이내에서 일대일 대응.

| [평가 구간](experiments/parking-temporal.json) | 정답 입구 | 단일 프레임 정밀도 / 재현율 | 여러 프레임 정밀도 / 재현율 |
| --- | ---: | ---: | ---: |
| Data 1 전체 · 1,426프레임 · 147초 · 385 MB | 5,732 | 69.4% / 25.2% | 79.6% / 39.6% |
| Data 3 중 121–1,870프레임 · 전체 188초 · 480 MB | 6,547 | 85.4% / 45.1% | 93.6% / 64.1% |

- **Single frame**은 T자·ㄱ자 도색 방향, 폭, 평행 조건으로 검출. **Offline**은 앞뒤 영상을 정합해 5개 이상 프레임에서 지지받은 입구를 추정. 현재 프레임 단독 근거가 약하면 ~ 표시. **VPS-Net**은 주차 사진과 같은 가중치 사용.
- [이동 보정](experiments/parking-sequence.json)은 휠 속도(km/h 가정)와 IMU 각속도, 양방향 광류와 RANSAC 사용. 센서는 50 ms 이내 값만 대응. 영상 간격 200 ms 초과 또는 이동 보정 실패 시 추적 초기화. 160–500 ms 간격으로 다시 관측한 ID에 + 표시.
- Data 3의 첫 120프레임에서 검출 조건 조정. 나머지 구간과 Data 1은 고정 설정으로 검증. Data 3의 참조점 번호 오류 4프레임은 채점 제외. 구획 ID·점유 변화는 진단용. 두 영상 모두 네 휠이 동시에 후진인 프레임은 없음.

**Scene → Analysis → Past + current** · 촬영 시점까지의 입력만 쓰는 녹화 평가. 최근 0.65초 안에 3프레임 이상에서 같은 입구를 관측하면 표시. 마지막 관측에서 최대 0.21초까지 보완. 센서는 촬영 시각과 같거나 최대 50 ms 앞선 샘플만 사용. 화면의 Nearest sensors와 Camera vs. vehicle motion은 전후로 가장 가까운 센서를 표시하는 별도 진단.

| [녹화 전체](experiments/parking-causal.json) | 단일 프레임 정밀도 / 재현율 | Past + current 정밀도 / 재현율 | 추가 대응 | 대응 누락 |
| --- | ---: | ---: | ---: | ---: |
| Data 1 | 69.4% / 25.2% | 76.6% / 25.8% | 406 | 371 |
| Data 3 | 84.5% / 45.0% | 93.1% / 46.1% | 719 | 643 |

**Sequence scores → Next gain / Next loss**로 단일 프레임과 대응 여부가 달라진 입구 확인. 같은 프레임의 정답 입구를 기준으로 비교하므로 한 장에서 추가와 누락이 함께 발생할 수 있다. 구획별 고유 개수와 구분. Data 3은 위 표에 첫 120프레임도 포함. 이전 결과는 같은 녹화를 다시 실행하면 새 모드가 표시된다.

Scene 기본 화면에는 주차면 검출과 ID를 표시한다. 정답 기준으로 추가·누락을 보려면 왼쪽 **Analysis → Reference errors**를 켠다.

**Scene → Analysis → Slot shape**에서 입구와 안쪽 경계를 겹쳐 확인한다. 흰색은 주석, 청록색은 검출. **Sequence scores**에는 매칭된 구획의 안쪽 방향과 입구 폭 오차가 표시된다. **Largest angle error**로 선택한 방식에서 방향 차이가 가장 큰 프레임으로 이동. 입구 두 점이 각각 0.4 m 이내로 대응하고, 주석 양쪽 선과 기록된 각도가 일치하는 경우만 계산한다.

Data 1·3의 3,296프레임에서 네 방식의 형상 비교 16,589건을 원본 라벨로 대조. VPS-Net의 방향 오차 중앙값은 각각 0.81°·1.05°, 입구 폭은 3.7·3.9 cm. 방식별 검출 범위와 채점 건수는 다르다. [방식별 자세·폭 검증](experiments/stradvision-heading-slot-shape.json)

**Datasets → Sources → Parking recordings → Local recording → Open BEV folder...** · 자차 중심, 전방이 위인 600 × 600 px 합성 영상. 1 m당 약 45.24 px. JPG·PNG 2~3,000장, 파일당 최대 4 MB. 기본값은 파일명 사전순, 10 Hz. 앱에서 **Input format → Copy example row**로 입력 예시 복사.

```json
{"image":"0001.jpg","timestamp_ns":0,"gear":"R","wheel_kmh":[-2,-2,-2,-2],"gyro_z":0.01,"slots":[[50,120,150,120,1]]}
```

- 영상 폴더 안에 선택 파일 `frames.jsonl` 추가. 한 줄당 사진 한 장, 파일명과 증가하는 나노초 시각 필수. `wheel_kmh`는 부호 있는 네 바퀴 속도, `gyro_z`는 rad/s. 센서는 해당 프레임 시각까지 들어온 값을 사용.
- `slots`는 입구의 두 픽셀 좌표와 점유 상태(0 빈자리, 1 점유, null 미상). 왼쪽에서 오른쪽으로 그은 입구라면 주차면 안쪽은 화면 위쪽. `[]`는 입구 없음, 필드 생략은 채점 제외. 주차면 형상도 채점하려면 두 번째 점 쪽 뒤 모서리와 첫 번째 점 쪽 뒤 모서리를 순서대로 붙인다. 예를 들어 `[50,120,150,120,1,150,20,50,20]` 형식. 뒤 모서리는 촬영 범위 밖일 수 있다.
- **Next reverse**는 기어 R과 네 바퀴 각각 −0.9 km/h 이하를 모두 충족한 프레임으로 이동. **Sequence scores**에서 선택 모델의 후진 입구 채점 건수 확인. **VPS-Net → Occupancy error**로 점유 오판 이동. false vacant는 대응된 입구 중 점유 상태를 빈자리로 분류한 건수. 미검출·미분류와 분리.
- 실제 Data 1의 50장으로 로컬 폴더 재입력과 채점 확인. 후진·점유 동시 채점은 테스트용 입력으로 검증. 두 조건의 실제 정답이 함께 있는 녹화 성능은 미측정.

**Scene → Analysis → Camera vs. vehicle motion** · 휠·IMU를 입력하지 않고 연속 영상의 바닥 특징점을 정합해 종방향 속도와 회전율을 추정. **Largest speed gap**으로 휠 환산 속도와 가장 차이가 큰 프레임 이동. 양쪽 속력 모두 0.25 m/s 이상인 경우만 방향 비교. [두 녹화](experiments/parking-motion.json)에서 전체 3,294구간 중 영상 정합 1,545개, 휠과 비교 가능한 구간 1,398개. 절대 속도 차이 중앙값은 두 녹화 모두 약 0.09 m/s, 95백분위는 Data 1에서 1.63 m/s, Data 3에서 0.45 m/s. 센서 간 차이이며 휠 단위는 km/h로 가정. 이전 보고서는 다시 실행하면 표시.

**후진 구간 추적** · **Analysis → Tracks & tests → Surround tracking → Vehicle motion → Reverse tracking**. **Six cameras → Track 3 drives**로 시작. 재실행은 **Run again**. [nuScenes trainval 전방 영상·주석](https://huggingface.co/datasets/Xiaodong/Nuscenes-v1.0-trainval-CAM_FRONT) 약 492 MB와 [CAN](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/can_bus/README.md) 781 MB, YOLOX-s 사용. 이미 받은 CAN과 모델은 재사용.

- **Six cameras**는 [DriveCode 공개 자료](https://huggingface.co/datasets/shiftwilliam/DriveCode-data)의 455 × 256 영상 732장을 추가로 사용. 필요한 파일과 색인 약 75 MB만 다운로드. 위쪽은 전방 3대, 아래쪽은 후방 3대. 클릭으로 확대·복귀. 각 카메라 촬영 시각의 차량 자세와 외부 보정값으로 관측을 전방 기준 시점에 정렬. 최대 시차 36.8 ms. 겹치는 화각에 있는 동일 기준 객체는 한 번만 집계.
- **Front camera**는 1,600 × 900 전방 영상만 사용. 두 모드의 해상도와 평가 대상이 달라 점수 직접 비교는 부적절.

- **Next reverse**로 현재 씬의 후진 프레임 이동. 기어 코드 1과 종방향 속도 −0.15 m/s 이하가 함께 관측된 경우만 후진으로 분류. 영상과 가장 가까운 차량 상태는 260 ms, 속도는 30 ms 이내로 제한. 정체·전환 구간에서 신호가 불명확하면 별도 집계.
- **Reverse scores**에서 주차장·교차로·공사 구간 122프레임 중 후진 18프레임 비교. 카메라 검출 박스 하단과 기록 자세로 지면 위치를 추정. 선택한 카메라 중 한 곳 이상에 중심이 투영된 30 m 이내 차량·보행자에 대해 같은 클래스끼리 평면 거리 2 m 이내 일대일 대응. 가려진 객체도 포함. 연속 두 프레임 모두 대응한 경우만 ID 유지·변경 집계.
- [6방향 결과](experiments/reverse-surround.json)에서 KF 0.35는 205건 중 116건 대응, 누락 89건, 추가 60건. KF 0.15는 120건 대응, 추가 105건, ID 변경 9건. **Next ID change**로 변경 위치 확인. **0778 · Parking lot**의 후진 4프레임은 전방 단독 평가 대상이 없었고, 6방향에서는 28건 중 18건 대응.
- [전방 단독 결과](experiments/reverse-tracking.json)에서 KF와 EKF는 기준 0.35에서 각각 8/31건 대응, 추가 6건, ID 유지 3건. **KF 0.15 → Next ID change**로 공사 구간의 ID 변경 2건 확인. 빨간 원은 놓친 객체의 기준 중심. 세 장면의 진단용 결과이며 공식 nuScenes 추적 점수와 평가 방식이 다름.

**후진 차체 궤적** · **Analysis → Tracks & tests → Surround tracking → Vehicle motion → Reverse tracking**에서 **Compare reverse paths** 실행 후 **Maneuver paths** 선택. 저장된 카메라 추적 결과에서 1초간 차체가 지나는 범위와 기록 자세를 후방 영상 옆에 표시한다. 시간 슬라이더로 0.05초 간격 검수. **Largest endpoint error**로 현재 조향을 유지한 예측의 종점 오차가 가장 큰 사례로 이동.

- **Straight**는 직진 등속, **Hold steering**은 촬영 이전 수신한 조향과 부호 속도를 1초 동안 고정한 자전거 모델. **CAN replay**는 이후 1초 동안 실제로 입력된 속도와 조향을 적분한다. 촬영 시점에서 쓰는 기어·조향·속도는 해당 시각까지의 CAN 기록만 사용. 기본 휠베이스 2.59 m와 조향비 15는 **Path settings → Update paths**로 변경.
- [nuScenes 3개 주행](experiments/stradvision-reverse-maneuver.json)의 후진 18시점 중 17건 채점. 1초 평균 종점 오차는 직진 27.0 cm, 조향 유지 27.0 cm, CAN 기록 재현 13.3 cm. 평균 방향 오차는 각각 1.96°·1.50°·0.36°. 전체 1초 동안 후진 속도를 유지한 10건은 별도 표시. 차체 윤곽은 가정한 치수로 그린 주행 검수용 표시다. [nuScenes CAN 채널 정의](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/can_bus/README.md)

**주차장 관측 공백** · Vehicle motion → Parking gaps. [Dragon Lake Parking](https://zenodo.org/records/10084683) DJI 0001의 421.6초, 10,541프레임 위치 주석 약 73 MB. 5 Hz로 추린 과거 2초 위치만 KF·EKF에 주고 이후 1초·2초 위치는 채점에 사용. Hold는 마지막 위치 유지. Largest error로 두 필터 중 종점 오차가 가장 큰 구간 확인.

[5,235개 구간](experiments/parking-gaps.json)에서 첫 1초 변위가 양 끝 차체 방향의 반대로 각각 0.5 m를 넘으면 후진으로 분류. 차량 3대 18개 구간의 2초 뒤 평균 종점 오차는 Hold 1.277 m, KF 0.431 m, EKF 0.420 m. 구간 간격은 1초로 일부 중첩. 실제 기어 신호와 영상 검출 없이 정답 ID별 위치 예측만 비교.

**자차 운동과 추적** · [동일한 394프레임 비교](experiments/surround-pose-tracking.json). 카메라 6대와 LiDAR의 개별 시각에 휠 속도·조향각을 적분해 센서 간 시차를 보정. 구간 밖이거나 200 ms를 넘는 CAN 공백을 포함하는 데이터는 제외. CAN 추적기는 고정 센서 보정값과 바퀴 궤적만 사용. 추적 결과를 평가할 때 각 시점 차량 기준으로 정렬하고, 자차의 누적 위치 오차는 첫 시점만 정렬해 별도 표시.

| 15 m 이내 · Fusion KF | IDF1 ↑ | ID 변경 ↓ | 카메라 전환 시 ID 유지 | 누락 ↓ |
| --- | ---: | ---: | ---: | ---: |
| 기록 위치 | 72.4% | 82 | 209/281 | 327 |
| CAN 자전거 모델 | 69.1% | 123 | 206/281 | 333 |
| CAN 4륜 모델 | 69.4% | 120 | 207/281 | 332 |

**도로와 차량 운동** · [SegFormer B0](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-768-768)의 19개 클래스 마스크와 높이 0.22–2.3 m의 LiDAR 점으로 [선택 프레임 격자](experiments/surround-semantics.json) 생성. 비상업 연구·평가용 모델. 도로 관측은 통행 안전을 보장하지 않음. [nuScenes CAN](https://www.nuscenes.org/tutorials/can_bus_tutorial.html) [공개 미러](https://huggingface.co/datasets/mitanshu17/Nuscenes)에서 781 MB 다운로드. 조향 보정값과 바퀴별 RPM을 사용해 첫 자세에서 적분. 두 모델 모두 미끄럼 없는 평면 운동을 가정. 축간 거리 2.59 m, 윤거 1.51 m, 반지름 0.30 m, 조향비 15는 실험 기본값. [전진 기어 10개 씬, 394개 자세](experiments/vehicle-motion.json).

### 씨메스로보틱스 3D Vision

3D Vision & Robot Guidance 직무를 참고해 RGB-D 촬영에서 객체 분할, CAD 기반 6D 자세 추정, 로봇 기준 작업 목표 계산까지 재현하는 연구. 여러 시점의 관측을 합쳤을 때 부품 자세와 작업 목표의 오차가 줄어드는지도 검증한다. [잡코리아 공고](https://www.jobkorea.co.kr/Recruit/GI_Read/50465220) · [동일 직무 상세](https://www.wanted.co.kr/wd/366079)

| 작업 | 현재 구현 | 데이터셋 기반 확장 |
| --- | --- | --- |
| 3D 객체 인식 | 원본/ONNX SAM 2.1, PCL·FoundationPose CPU, 고정 BOP 14개 비교, 전체 CAD 꼭짓점의 대칭 고려 MSSD·MSPD와 ADD·ADI | 별도 CUDA 환경의 NVIDIA 원본 FoundationPose를 같은 RGB-D·마스크·CAD 입력으로 실행·비교 |
| 다중 시점 정합·복원 | RGB-D·LiDAR SLAM, 관측 점군 누적·CAD 관측률, 강건 ICP·bundle adjustment·TSDF 메쉬, 소형 NeRF RGB/RGB-D와 Gaussian Splatting CPU 학습·저장 모델 렌더, 분리 촬영 평가와 동일 픽셀 비교 | 다양한 공개 촬영과 원본 CUDA 3DGS 결과를 같은 카메라에서 비교 |
| 센서 보정 | 고정·손목 장착 Hand–eye, SIFT/ORB·원본 SuperPoint/LightGlue 기반 RGB-D 센서 보정, 영상·깊이 held-out 검사와 기준 자세 채점 | 서로 다른 촬영에서 보정이 일반화되는 조건과 저질감·반사·깊이 불일치 실패 원인 비교 |
| 로봇 가이던스 | 저장 자세로 TCP 목표 계산, CAD 대칭에 따른 TCP 위치·회전 편차, XYZ-IBD 같은 촬영의 단일 센서·센서 제외·전체 센서 합의 자세와 가상 TCP 오차 비교 | PhoCaL 등 공개 데이터셋에서 여러 촬영·부품으로 평가 범위 확대 |

**Dataset lab**에서 공개 촬영의 정합·센서 보정·표면 복원과 소형 CPU 모델 학습을 실행한다. 저장 모델을 재렌더하고 별도 평가 촬영에서 RGB·공통 픽셀 깊이·유효 깊이 비율을 확인한다. NeRF 밀도 메쉬도 TSDF와 같은 평가 촬영에서 비교한다. 원본 3DGS용 입력과 평가 카메라를 내보내고 외부 환경의 번호순 RGB 렌더를 가져올 수 있다. 벤치마크 비교에서 개별 자세로 이동하고 결과를 한 폴더로 내보낸다. [데이터셋 기술 실험 사용법과 범위](DATASET_LAB.md)

**CUDA 컴퓨터에서 첫 작업**

1. 공통 빌드 후 **3D Machine Vision → Downloads…**에서 BOP 예제를 준비한다. ITODD의 대칭 부품과 XYZ-IBD의 센서별 빈 피킹 장면부터 확인하고, 기존 14개 고정 사례로 PCL·ONNX CPU 기준선을 재현한다. 보정 검증에는 USDA DS1·DS8, 시점 간 자세 비교에는 PhoCaL을 사용한다. [앱과 기준선 실행법](#3d-machine-vision) · [PhoCaL 원본 데이터](https://www.campar.in.tum.de/public_datasets/2022_cvpr_wang/)
2. [NVIDIA 원본](https://github.com/NVlabs/FoundationPose/tree/a1b694b83e633c2cb6115b9063d940a687759392)과 가중치, CUDA 환경을 준비한다. **3D Machine Vision → Calibration and pose → Pose backend → FoundationPose · NVIDIA CUDA → Set up CUDA…**에서 소스 폴더와 Python 환경을 연결하고 **Compare poses**로 같은 입력을 비교한다.
3. 고정 사례를 재실행할 수 있도록 입력 프레임, 마스크 출처, 코드·가중치 버전과 GPU 환경을 저장한다. 프레임별 자세 오차, 추론 시간, 실패 사유를 남기고 같은 CAD 자세가 앱에서 열리면 CUDA 기준선 완료.

## 빌드

```sh
git clone --recurse-submodules https://github.com/YooJuno/perception_studio.git
cd perception_studio
python3 -m venv .venv
.venv/bin/python -m pip install -r modules/vision/requirements.txt ijson Pillow scipy shapely matplotlib safetensors evo==1.38.3
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --target perception_studio perception_track_review_test --parallel 4
ctest --test-dir build -R '^(perception_(version|session|review_bundle|track_review|industrial|vehicle_alignment|data)|vision_runtime|lidar_runtime)$' --output-on-failure
```

빌드한 앱은 이 저장소의 `tools/`와 configure에서 지정한 Python 환경을 사용한다. Dataset lab의 NeRF·Gaussian CPU와 SuperPoint·LightGlue 환경은 앱의 **Downloads…**에서 준비한다.

macOS에서 GLFW, GLEW, nlohmann-json, PCL, OpenCV, Assimp, Boost, Eigen, Ceres, TBB, libarchive, SQLite와 OpenSSL을 설치한다. CMake가 keg-only 패키지를 찾지 못하면 아래 경로를 configure에 추가한다.

```sh
-DCMAKE_PREFIX_PATH="$(brew --prefix libarchive);$(brew --prefix hdf5);$(brew --prefix)" \
-DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"
```

macOS에서는 `open "build/Perception Studio.app"`으로 실행한다. Ubuntu·Windows는 각 모듈의 [LiDAR 빌드 안내](https://github.com/YooJuno/lidar_studio/blob/dev/docs/guide.md)와 [Vision 빌드 안내](https://github.com/YooJuno/vision_studio/blob/main/docs/building.md)의 시스템 의존성을 참고한다. 이 통합 리비전은 macOS arm64에서 빌드했다.

### Ubuntu 24.04 설치 패키지

Ubuntu 24.04의 [빌드 의존성](#새-컴퓨터에서-빌드와-cuda-확인)에 더해 `dpkg-dev`와 `file`을 설치한다.
위 빌드의 CMake 설정에 `-DLIDAR_VIEWER_ENABLE_ROSBAG=OFF`를 추가하면 ROS 없이 빌드한다.
빌드한 후 다음 명령으로 패키지를 만들고 설치한다.

```sh
cpack --config build/CPackConfig.cmake -G DEB
sudo apt install ./build/packages/perception-studio_0.1.0_amd64.deb
perception_studio vision --runtime-check
perception_studio
```

설치 패키지에 Vision·LiDAR의 실행 라이브러리와 데이터 처리 도구를 포함한다.
APT가 시스템 라이브러리와 기본 Python 패키지를 설치한다. 예제 데이터와 모델 가중치는
앱 메뉴에서 사용자 데이터 폴더로 내려받는다. 개발용 서브모듈과 별도 환경을 요구하는 연구 기능은
소스 빌드에서 사용한다.

## 3D Machine Vision

**Research → 3D machine vision**에서 **Local examples** 또는 **Open… → BOP dataset folder…**를 선택한다. 씬·센서·프레임·객체를 고르고 **Fit CAD**를 누르면 측정 점군과 정합한 CAD를 회전 가능한 3D 뷰에서 비교할 수 있다. **Downloads…**에서 BOP·USDA 예제와 분석 모델을 한곳에서 준비한다. 다운로드를 다시 실행하면 검증한 파일을 재사용한다. 작업 화면은 스크롤할 수 있고 상태와 닫기 버튼은 아래에 유지한다.

| 데이터셋 | 비교할 장면 |
| --- | --- |
| ITODD | 산업 부품의 고해상도 단색 영상과 깊이, 대칭 부품 |
| XYZ-IBD | 같은 빈 피킹 장면의 Photoneo·RealSense·XYZ 깊이 비교 |
| T-LESS | 무늬가 적은 산업 부품과 혼잡한 장면 |
| LM-O | 여러 물체가 서로 가리는 연속 촬영 |
| YCB-Video | 다양한 일상 물체를 담은 영상 시퀀스 |
| IPD | 동일한 빈 피킹 장면을 여러 RGB-D 카메라와 Photoneo로 관측 |
| ITODD-MV | 3D-LONG 센서의 산업 부품 깊이·단색 영상 |

[BOP 데이터와 원본 라이선스](https://bop.felk.cvut.cz/datasets/) · [XYZ-IBD](https://xyz-ibd.github.io/XYZ-IBD/)

**Annotated fit**은 BOP visible mask로, **Automatic segmentation**은 원본 RGB-D에서 만든 후보 마스크로 CAD 자세를 계산한다. 깊이 기반 분할, EfficientSAM-Ti, SAM 2.1 Tiny를 선택할 수 있다. **Downloads… → SAM 2.1 Tiny (Meta PyTorch)**에서 Meta가 공개한 고정 리비전의 소스 ZIP과 Tiny 체크포인트를 받는다. 소스와 체크포인트는 약 212 MB이며 모델 전용 PyTorch CPU 환경도 설치한다. 다운로드 메뉴에서 양자화된 ONNX 모델도 선택할 수 있다. [Meta SAM 2 코드](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) · [Meta Tiny 체크포인트](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) · [EfficientSAM](https://github.com/yformer/EfficientSAM)

**Fit candidate**는 자동 마스크와 선택한 CAD로 자세를 구한다. **Compare with reference**는 같은 물체의 두 마스크에 FPFH·RANSAC·ICP를 각각 실행한다. 비교 결과에 마스크 IoU, 위치·회전 오차와 대칭을 고려한 오차를 저장한다. 비교 대상 자동 후보는 분할이 끝난 뒤 기준 마스크와의 IoU로 대응시킨다.

**Downloads… → FoundationPose ONNX CPU**에서 연구용 모델과 전용 Python 환경을 받는다. **Compare poses**는 같은 BOP 프레임의 깊이, visible mask, CAD로 기존 PCL 정합과 FoundationPose 자세를 비교한다. FoundationPose는 깊이에 정합된 컬러 또는 단색 영상도 사용한다. 표에는 객체 대칭을 고려한 위치·회전 오차와 실행 시간이 표시되고, 기준은 20 mm 및 15° 이하다. 측정 점군 위에서 두 CAD 자세를 바꿔 볼 수 있다. 모델은 [SpatialHub ONNX 가중치](https://huggingface.co/SpatialHub/foundationpose)를 다운로드하며 [NVIDIA의 비상업 연구·평가 라이선스](https://github.com/NVlabs/FoundationPose/blob/main/LICENSE)를 따른다. macOS Apple Silicon에서 ONNX Runtime CPU와 OpenGL로 검증했다.

**Automatic segmentation → Compare poses**에서는 화면에서 고른 자동 마스크 한 개와 CAD를 두 방식에 공통으로 넣는다. 측정 점군 위의 오버레이, 두 자세의 차이, 처리 시간을 확인할 수 있다. BOP 형식의 카메라 보정·RGB-D·CAD가 있으면 주석이 없는 프레임도 열 수 있다. CLI에서는 마스크 번호 또는 영상 좌표 `--target-pixel X,Y`로 후보를 고른다. `--instance`를 함께 지정하면 선택한 후보의 IoU와 자세 오차를 BOP 주석으로 채점한다.

**Point prompt (Meta PyTorch)** 또는 **Point prompt (ONNX)**를 선택하고 영상의 물체를 클릭하면 마스크 후보를 생성한다. 클릭과 연결된 영역이 후보 면적의 95% 이상이면 떨어진 작은 조각을 제거한다. CAD 지름 정보가 있으면 깊이에서 측정한 후보의 3D 크기를 기준으로 정렬하고, 지름 정보가 없으면 SAM 점수 순서로 표시한다. 후보를 바꿔 보거나 다른 점을 클릭해 다시 생성할 수 있다. Meta 실행기는 원본 `SAM2ImagePredictor`에 영상과 프롬프트를 전달한다. [원본 SAM 2 이미지 예측기](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/sam2_image_predictor.py)

YCB-Video에서는 **Pose CSV and published results → Published YCB-V results**에서 연구팀이 제출한 3PTv2, CIPE-6D++, WAPR v2.1, FoundationPose-SRTP 결과를 골라 CAD 자세와 정답 오차를 열 수 있다. **Compare published poses**는 선택한 프레임과 CAD의 최고 점수 예측을 한 표에서 비교한다. **Pose CSV and published results → Open pose CSV…**는 같은 BOP 형식의 단일 센서 좌표계 결과를 읽는다. [3PTv2](https://bop.felk.cvut.cz/sub_info/44629/) · [CIPE-6D++](https://bop.felk.cvut.cz/sub_info/55975/) · [WAPR v2.1](https://bop.felk.cvut.cz/sub_info/36523/) · [FoundationPose-SRTP](https://bop.felk.cvut.cz/sub_info/55081/)

**Open calibration / pose job…**은 `schema_version`이 `1`, `units`가 `"meters"`인 JSON을 연다. `calibration.mount`는 손목 장착 `eye_in_hand` 또는 고정 장착 `eye_to_hand`로 지정한다. Hand–eye를 구하려면 `samples`에 각 프레임의 `T_base_tool`, `T_camera_target`를 넣는다. 보드 사진이나 코너를 입력하는 경우 보드 규격과 카메라 내부 파라미터도 지정한다. `held_out: true` 샘플은 보정 결과의 검증에만 사용한다. 기존 보정값을 쓰려면 `samples` 자리에 손목 장착의 `T_tool_camera` 또는 고정 장착의 `T_base_camera`를 넣는다.

Hand–eye를 풀기 전에 피팅 촬영의 로봇과 카메라 타깃이 각각 두 독립 축으로 충분히 회전했는지 확인한다. 보고서에는 두 입력의 축별 회전량을 `fitting_motion`에 저장한다. 추정 오차 기준만 확인한 작업은 **Fit only**, 별도로 남긴 촬영을 평가한 작업은 **Held-out** 오차와 함께 표시한다.

`object`에는 CAD `model`과 `model_scale_m`, 정합된 `depth`·`mask`·`camera_matrix`·`depth_scale_m`을 넣는다. PCL 정합은 `point_cloud`도 받을 수 있다. `pose_method`를 `foundationpose`로 지정하면 정합된 `color` 영상도 필요하다. `mask` 대신 `automatic_mask`에 `method`와 `candidate`를 지정해 마스크를 생성할 수 있다. SAM 2.1의 `method`는 Meta PyTorch의 `sam2.1-meta-tiny` 또는 ONNX의 `sam2.1-tiny`다. `point`에 깊이 영상과 정합된 `[x, y]` 픽셀을 넣는다.

FoundationPose 결과 화면의 **Apply robot setup…**에서 `calibration`과 필요한 `object` 좌표 정보가 담긴 같은 형식의 JSON을 열면 현재 자세를 재사용한다. 저장한 FoundationPose 리포트는 새 작업의 `pose_report` 경로로 지정해 재사용할 수 있다. 원본 CAD·깊이 영상·마스크 입력을 함께 지정하고 `restore_preview`를 `true`로 설정하면 점군 미리보기도 복원한다. 손목 카메라는 `object.T_base_tool_at_capture`가 필요하다. `camera_timestamp_ns`와 `robot_timestamp_ns`를 함께 넣으면 두 시각의 차이를 확인한다. 기본 허용 범위는 30 ms이며 `calibration.max_timestamp_skew_ms`로 지정한다. 필요하면 `object.min_depth_inlier_score`에 깊이 일치율 하한을 추가할 수 있다.

사용 가능한 보정과 자세에서 `T_base_object`를 계산한다. `object.T_object_tcp`에 물체 기준 공구 목표를 지정하면 `T_base_tcp_goal`을 계산하고 측정 점군 위에 TCP 좌표축을 표시한다. 저장한 보정을 재사용할 때 `calibration.accepted`가 `false`면 목표 계산을 건너뛴다. `T_목적지_출발`은 출발 좌표를 목적지 좌표로 변환하는 4×4 행렬이다. 결과를 **Save report…**에서 JSON으로 저장할 수 있다.

기준 TCP가 있는 기록은 `object.tcp_validation`에 `T_base_tcp_reference`, `max_position_error_m`, `max_rotation_error_deg`를 넣어 비교한다. 허용 오차를 넘으면 `T_base_tcp_candidate`로 표시한다. FoundationPose의 깊이 일치율은 회전 정확도를 직접 측정하지 않는다.

BOP 자세 결과의 **CAD symmetry**에서 CAD가 허용하는 대칭 중 TCP 위치를 가장 크게 바꾸는 자세를 관측 점군 위에 표시한다. 최대 회전각은 별도로 계산한다. 로봇 설정이 없으면 CAD 기준 가상 TCP를 밀리미터 단위로 옮겨볼 수 있다. ITODD 부품 12번의 실제 깊이 영상에서 CAD 중심 기준 30 mm 오프셋의 최대 위치 변화 60 mm와 최대 회전 180°를 확인했다. [BOP 대칭 정의](https://github.com/thodan/bop_toolkit/blob/master/bop_toolkit_lib/misc.py)

**3D Machine Vision → Multi-view fusion**은 움직이지 않은 같은 부품의 FoundationPose 리포트를 비교한다. 각 촬영에 Hand–eye를 적용해 저장한 뒤 **Add pose report… → Compare and fuse**로 실행한다. 기본 비교 범위는 20 mm·15°다. 과반의 시점이 서로 모두 일치하면 해당 그룹의 깊이 점군을 촬영 당시 카메라 궤적으로 로봇 베이스 좌표계에 누적한다. 시점마다 CAD에 점군을 다시 맞추지 않는다. 새 RGB-D 결과에는 선택한 마스크의 관측점과 고정 CAD 표면 표본을 저장한다. 과거 리포트에 관측점이 없으면 자세 비교는 유지하고 누적에서 제외한 사유를 표시한다.

**Check held-out depth**는 같은 부품의 촬영 3~12개에서 한 촬영씩 제외하고 나머지 깊이로 CAD 자세를 PCL ICP로 보정한다. 제외한 촬영을 기준으로 보정 전후의 RMSE·inlier 비율과 점군 겹침을 비교한다. **XYZ-IBD example → Run XYZ-IBD pose check**는 Photoneo·RealSense·XYZ의 공개 깊이, 마스크와 카메라 외부 보정을 앱에서 준비해 실행한다. BOP 주석 자세와의 위치·회전 오차도 확인할 수 있다. 작업 JSON에서는 `pose_consistency.fusion.check_held_out: true`로 같은 검사를 추가한다. 이 검사의 보정 자세는 검수 보고서에 저장되며, 로봇 TCP 명령으로 내보내지 않는다. [XYZ-IBD](https://xyz-ibd.github.io/) · [PCL ICP](https://pcl.readthedocs.io/projects/tutorials/en/master/iterative_closest_point.html)

**3D Machine Vision → Grasp review**에서 [GG-CNN·GG-CNN2](https://github.com/dougsm/ggcnn/tree/0c50aa7600e8a30d44c5c85cebd6e3394a81f30e)의 파지 후보와 [GraspNet 충돌 검사](https://github.com/graspnet/graspnet-baseline/blob/280c215129f759ed8649cb4e89fc5dfee55f4f80/utils/collision_detector.py) 결과를 비교한다. **Run GraspNet example**은 단일 RGB-D 예제다. **XYZ-IBD → All 21 parts → Find grasps**은 Photoneo·RealSense·XYZ 중 두 센서로 파지 후보를 고르고 나머지 한 대로 검사한다. 촬영과 **Compare selection methods**의 방법을 바꾸면 같은 그리퍼가 세 화면에 투영된다. **Inspect candidates**에서는 원래 모델의 후보와 손가락·손바닥·접근 구간별 점유율을 볼 수 있다.

**Check arm reach**로 현재 파지 후보의 가상 UR5e 접근 경로를 확인한다. **Arm setup…**에서 설치 위치와 공구 길이를 변경하고 **Back to sensor views**로 같은 후보의 영상에 돌아간다. 두 센서로 폭과 깊이를 고른 후보에 팔이 닿지 않으면 다음 순위의 자세를 검사한다. **Review alternatives**에서 대체 후보를 열고 **Show original**로 원래 자세와 비교한다. **Retreat**로 손끝이 수직으로 100mm 올라가는 경로를 확인한다. **Retreat blocked**는 접근 후 후퇴가 막힌 경우만 보여준다. **Arm setup… → Add equipment box**에서 가상 설비를 추가한 후 재검사하면 **Equipment contact**에서 팔·공구 접촉 위치를 확인할 수 있다. **Between poses**에서는 저장된 자세 사이에서 발견한 접촉을 따로 검토한다. [10 mm 장애물 예제](DATASET_LAB.md#관절-자세-사이의-설비-접촉) · [기둥·선반 실험](DATASET_LAB.md#가상-설비와의-접촉-검사) · [가상 로봇 검사 범위와 결과](DATASET_LAB.md#가상-로봇의-접근-검사)

XYZ-IBD 장면 30의 1,008개 조건에서 한 센서로 깊이를 골랐을 때 204건, 두 센서로 깊이와 폭을 골랐을 때 315건이 평가용 센서 검사를 통과했다. 같은 형상의 부품 21개를 촬영한 오프라인 평가로, 로봇 파지 성공률은 측정하지 않았다. [실험 조건과 재현 절차](DATASET_LAB.md#파지-후보의-센서별-검증) · [모델별 결과](experiments/xyzibd-grasp-sensor-holdout.json)

같은 BOP 촬영의 세 센서 이상이 있고 저장 보고서가 같은 CAD 기준 TCP를 지정하면 **Score virtual TCP…**에서 원본 데이터셋 폴더를 선택한다. 주석 자세에 동일한 CAD 기준 오프셋을 적용한 위치와 각도를 기준으로 단일 센서, 해당 센서 제외, 전체 센서의 TCP 오차를 확인한다. [평가 범위와 사용법](DATASET_LAB.md#가상-tcp-평가)

화면에서 voxel과 CAD 허용 거리를 조절하고, 단일 시점의 최대 CAD 표본 관측률과 누적 관측률, CAD 표본까지의 전체 RMSE·inlier 비율을 비교한다. 관측하지 않은 표면을 채우지 않으며 이 지표는 실제 표면 정확도나 로봇 실기 오차가 아니다. 같은 `T_object_tcp`의 유효한 목표가 있는 촬영은 TCP 위치·회전 변동도 표시한다. 저장한 누적 보고서는 원본 깊이 파일 없이 **Open…**으로 다시 열 수 있다. 작업 JSON의 `pose_consistency`에는 `reports` 경로 배열, 선택적으로 `max_position_difference_m`, `max_rotation_difference_deg`, `fusion: {"voxel_m": 0.001, "correspondence_m": 0.005}`를 넣는다. `fusion.enabled: false`면 자세만 비교한다. `recording.capture_id`, `robot_base`, `object_instance`로 중복 촬영과 기준점·부품 혼입을 검사한다. 카메라·로봇 시각이 제공되면 고정·손목 카메라 모두 기본 30 ms 한계를 적용한다.

```sh
app="$PWD/build/Perception Studio.app/Contents/MacOS/Perception Studio"
.venv/bin/python tools/industrial_data.py ycbv --split test_all --scene 48 \
  --frames 600 --max-mb 1500 --output "$HOME/Datasets/ycbv"
"$app" --bop "$HOME/Datasets/ycbv"
"$app" --bop "$HOME/Datasets/ycbv" --view 0 --image 41 --output cad-pose.json
"$app" --bop "$HOME/Datasets/ycbv" --view 0 --image 41 --segmentation sam2.1-tiny --compare
"$app" --bop "$HOME/Datasets/ycbv" --view 0 --image 36 --pose-csv /path/to/result.csv
"$app" --bop "$HOME/Datasets/ycbv" --view 0 --image 41 --foundationpose --output pose-comparison.json
"$app" --bop "$HOME/Datasets/ycbv" --view 0 --image 151 --foundationpose --segmentation sam2.1-tiny --model 20 --target-pixel 339,323 --instance 4
"$app" --bop "$HOME/Datasets/ycbv" --view 0 --image 151 --foundationpose --segmentation sam2.1-tiny --model 20 --prompt-pixel 339,323 --instance 4
"$app" vision --industrial-open "$HOME/Datasets/ycbv" --industrial-segmentation sam2.1-meta-point
"$app" --industrial-job /path/to/robot-job.json --output robot-report.json
```

**Downloads… → Fixed 14 pose cases**는 비교에 필요한 ITODD·XYZ-IBD·T-LESS·LM-O·YCB-Video 프레임과 마스크를 공식 BOP 아카이브에서 받는다. Linux의 `dataset_cache`는 `~/.local/share/perception-studio/datasets/industrial/pose-baseline-14`다. `python3 tools/industrial/python/benchmark_foundationpose.py "$app" "$dataset_cache" ./pose-evaluation`으로 PCL·ONNX CPU를 같은 14개 입력으로 비교한다. `--segmentation sam2.1-tiny`를 붙이면 CAD 투영 박스 중심으로 자동 마스크 후보를 고르고, `--point-prompt`까지 붙이면 해당 좌표에서 마스크를 생성한다. 후보·데이터 누락과 추론 실패도 전체 집계에 포함한다. 결과에는 마스크 IoU, 대칭 고려 자세 오차, 시간, 실패 사유와 입력·마스크 해시, 실행 파일 해시, 코드·가중치·런타임 버전을 남긴다. 주석 마스크 자체를 사용할 때 IoU 1.0은 분할 성능 측정값이 아니다.

**NVIDIA FoundationPose 연결**

1. [원본 설치법](https://github.com/NVlabs/FoundationPose/tree/a1b694b83e633c2cb6115b9063d940a687759392)에 따라 고정 리비전의 소스와 refiner·scorer 가중치, CUDA 확장을 준비한다. Apple Silicon에서는 **FoundationPose · ONNX CPU**를 사용한다.
2. **Calibration and pose**에서 BOP 데이터를 열고 **Pose backend → FoundationPose · NVIDIA CUDA → Set up CUDA…**를 선택한다. **FoundationPose folder…**에는 `estimater.py`와 `weights/`가 있는 원본 폴더를, **Python environment…**에는 해당 환경의 루트 폴더를 지정한다.
3. **Check and save**로 소스 리비전과 가중치 파일, CUDA 초기화, 원본 모듈 로딩을 검사한다. 검사 실패 시 기존 설정은 유지된다. **Compare poses**로 PCL과 선택한 FoundationPose를 비교한다. 실제 CUDA 추론과 CPU 대비 평가는 CUDA 장비에서 검증해야 한다.

YCB-Video의 CAD 텍스처가 누락된 기존 캐시는 **Downloads…**에서 다시 받는다. 메시가 참조하는 텍스처의 해시는 `inference.inputs.cad_texture`에 기록한다. 텍스처를 찾지 못한 경우 비교 화면에 파일 이름을 표시한다. [YCB-Video 48번 장면의 151번 프레임 대조](experiments/ycbv-cad-texture.json)는 입력 일치 확인용이다.

터미널 등록과 고정 14개 사례 일괄 평가는 다음 명령으로 실행한다.


```sh
.venv/bin/python tools/industrial/python/foundationpose_nvidia.py \
  --repository /path/to/FoundationPose --python /path/to/cuda-env/bin/python \
  --cache "$HOME/.local/share/perception-studio/datasets/industrial"
python3 tools/industrial/python/benchmark_foundationpose.py "$app" "$dataset_cache" \
  ./pose-evaluation-cuda --backend nvidia-cuda
```

앱의 **Pose backend**에서 CPU/CUDA를 선택하거나 CLI에 `--foundationpose-backend nvidia-cuda`를 추가한다. 두 실행기는 크기 변경 없이 동일한 RGB·깊이·선택 마스크·내부 보정·CAD를 받는다. 벤치마크는 데이터셋·센서별 BOP CSV와 `.csv.meta.json`을 만든다. **Pose CSV and published results → Open pose CSV…**로 같은 프레임을 열어 CAD 자세를 다시 확인할 수 있다. XYZ-IBD는 CSV의 센서 메타데이터가 선택한 카메라와 일치해야 한다.

이번 Linux CPU 실행에서는 같은 주석 마스크를 사용한 14개 사례 모두 PCL·ONNX 추론을 완료했다. 20 mm·15° 기준 통과는 PCL 0/14, FoundationPose 13/14였다. FoundationPose의 대칭 고려 위치·회전 오차 중앙값은 2.89 mm·1.78°다. 소수의 고정 사례에 대한 로컬 비교이며 공식 BOP 전체 평가 점수는 아니다. USDA DS1·DS8의 네 카메라 중 세 카메라가 보정 기준을 통과했고, DS8 Senz3D는 held-out 위치 RMSE 132.15 mm로 제외됐다.

XYZ-IBD scene 30, image 12의 동일한 부품(instance 2)을 Photoneo·RealSense·XYZ에서 관측한 점군도 비교했다. BOP 카메라 외부 보정으로 세 CPU 추정 결과를 같은 데이터셋 월드 좌표계에 놓았을 때 자세 차이는 최대 6.61 mm·1.48°였다. CAD 표본 관측률은 단일 시점 최대 81.30%에서 누적 95.56%로 늘었고, 1 mm voxel로 18,182점을 저장했다. 전체 CAD 표본 잔차 RMSE는 6.98 mm, 5 mm 안의 inlier RMSE는 1.59 mm다. 데이터셋 보정을 이용한 검증이며 실제 로봇 Hand–eye·TCP 정확도를 측정한 결과가 아니다. 로컬 작업·리포트는 `datasets/industrial/xyzibd-multiview-check`에 저장했다.

[USDA 로봇 보정 원본](https://catalog.data.gov/dataset/data-from-solving-the-robot-world-hand-eyes-calibration-problem-with-iterative-methods)의 DS1 또는 DS8 폴더는 `tools/industrial_handeye_data.py DATASET --camera N --output JOB.json`으로 준비한다. DS1은 Sony 카메라 한 대, DS8은 JAI 두 대와 Senz3D의 촬영 기록을 제공한다. 보드가 완전히 보이는 프레임을 짝지으며 카메라별로 결과를 검증한다.

## 녹화와 teacher 라벨 후보

| 데이터셋 | 연결 범위 |
| --- | --- |
| [KITTI Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) | 공식 **synced + rectified** 드라이브. 최대 4개 카메라와 Velodyne을 연속 프레임으로 가져온다. 여러 주행 폴더를 한 번에 선택하거나 원하는 구간만 내려받을 수 있다. |
| [nuScenes](https://www.nuscenes.org/data-format) | mini, trainval, test에서 여러 씬을 선택. LiDAR와 6개 카메라 키프레임, 센서별 보정과 ego pose를 사용한다. 1000개 씬은 약 20초씩이며 씬 경계를 보존한다. 공식 배포를 내려받아 로컬 경로를 지정한다. |

앱의 **Datasets → Sources → Driving examples → Import nuScenes folder…**에서 압축을 푼 원본 폴더를 선택한다. 릴리스와 씬을 고르면 LiDAR·카메라 세션과 공식 3D 박스·객체 트랙이 연결된다. Test는 센서 기록만 가져온다. 원본 파일은 제자리에 두고 인덱스와 라벨을 가져오기 캐시에 저장한다. 저장한 세션은 **Imported nuScenes**에서 다시 열 수 있다. 같은 릴리스와 씬을 다시 가져오면 이전 세션과 검수본을 사용한다.

가져온 씬의 **Scene detection…**에서 설치된 모델과 최소 점수를 선택해 실행한다. 기본은 키프레임 검출이고, **Track at full LiDAR rate**를 켜면 중간 LiDAR 스윕과 트래킹까지 처리한다. 공식 주석이 있는 씬에서는 precision·recall과 누락·오검출 프레임을 확인할 수 있다. 프레임을 선택한 뒤 **Show dataset annotations**로 같은 카메라에서 공식 주석과 예측을 전환한다. 검수본은 모델 실행별 폴더에 저장된다.

macOS에서는 아래처럼 앱의 실행 파일을 지정한다. 그 외 플랫폼에서는 빌드 디렉터리의 `perception_studio` 또는 `perception_studio.exe`를 사용한다.

```sh
app="$PWD/build/Perception Studio.app/Contents/MacOS/Perception Studio"
python=.venv/bin/python
data=tools/perception_data.py

"$python" "$data" fetch-kitti 2011_09_26_drive_0005 --frames 16 \
  --output "$HOME/Datasets/kitti"
"$python" "$data" kitti "$HOME/Datasets/kitti/2011_09_26/2011_09_26_drive_0005_sync" \
  --lidar-height 1.73 --output "$HOME/Datasets/kitti-prepared"

# nuScenes는 공식 압축을 푼 데이터 루트에서 씬을 선택한다.
"$python" "$data" nuscenes "$HOME/Datasets/nuScenes" --version v1.0-mini \
  --scene scene-0103 --scene scene-0916 --output "$HOME/Datasets/nuscenes-prepared"
```

KITTI 다운로드는 `--start`, `--frames`, `--max-mb`로 조절한다. 추가 구간은 같은 데이터 경로를 사용한다. 준비와 추론에는 새 출력 경로를 사용한다. LiDAR 작업 공간에서 teacher 모델을 설치한 뒤 아래 순서로 실행한다. 투영 이미지의 JPG를 Vision에서 열고, `scene.json`으로 해당 프레임의 3D 박스를 확인할 수 있다.

도심 주행은 `2011_09_26_drive_0005`, 주거 도로의 연속 주행은 `2011_09_30_drive_0027`을 사용할 수 있다. 예를 들어 0027의 처음 620프레임을 받으려면 같은 출력 경로에 `--start 0 --frames 310 --max-mb 1900`과 `--start 310 --frames 310 --max-mb 1900`을 각각 실행한다. KITTI의 [전체 주행 목록](https://www.cvlibs.net/datasets/kitti/raw_data.php)에서도 다른 환경을 선택할 수 있다.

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

연속 스윕을 포함한 nuScenes 벤치마크에서 검출한 박스를 투영할 때는 `project`에 벤치마크의 `--run-manifest /path/to/run/frames.tsv`를 넘긴다. 준비된 카메라 기록과 일치하는 LiDAR 키프레임만 가져오고, 검출기에 적용된 센서 회전과 장착 높이를 역변환해 박스를 LiDAR 좌표로 복원한다. `--exclude-ego-vehicles`를 추가하면 기록된 차량 원점을 평면에서 포함하는 차량 박스를 후보 라벨에서 제외하고 그 수를 보고한다. 원본 검출 결과와 벤치마크 집계는 유지된다.

**Open prepared recording…**에서 `frames.jsonl`을 열고 프레임을 선택한다. **Open LiDAR scene**을 누르면 선택한 씬 전체를 Scans에서 재생하고 Mapping에 사용할 수 있다. Vision으로 전환하면 LiDAR에서 보고 있던 프레임의 카메라 영상을 연다. 실행 파일에서 같은 씬을 바로 열려면 `"$app" lidar --session "$prepared" --session-frame 57 --session-scene`처럼 실행한다.

준비된 세션에서 **Analysis → Tracks & tests → Open candidate labels folder**로 위 `project` 출력 폴더를 선택하면 Vision의 **Mapping**에서 같은 프레임의 3D 박스를 연다. 촬영 시각이 일치하는 투영 미리보기가 있으면 **Camera Viewer**에서 영상 위의 후보를 볼 수 있다.

**Driving examples**에 설치된 주행이 표시된다. `frames.jsonl` 옆의 `labels/`에 라벨이 있으면 세션을 열 때 자동으로 연결한다. **Analysis → Tracks & tests → Review session labels**에서 박스 중심·크기·yaw·클래스를 수정하면 영상 위 투영이 갱신된다. **Accept box**, **Reject box**로 검수한 뒤 **Export revision**을 누르면 `labels/<scene>/<frame>/reviews/vN/review.json`을 생성한다. 원본 스냅샷, 검수 판정, 승인한 3D 박스와 카메라별 투영을 함께 저장한다. 같은 프레임을 다시 열면 최근 검수본을 불러온다.

nuScenes **Scene detection… → Export reviewed frames…**에서 저장한 검수본 중 승인 박스가 있는 프레임을 선택하고 저장할 폴더를 고른다. 새 묶음에 LiDAR 원본, 카메라 영상과 보정, 승인한 3D 박스와 2D 투영, 모델 실행 정보와 판정 이력이 담긴다. 묶음의 `frames.jsonl`을 **Open prepared recording…**으로 다시 열 수 있다. 카메라 라벨은 LiDAR 박스의 기하 투영이며, 미검수 영역의 객체 유무와 가림은 미확정 상태로 둔다.

승인 라벨 묶음의 **2D labels**는 승인한 박스만 표시. 새 묶음의 `projected-labels.jsonl`에 카메라 보정값과 검수본 경로를 저장하며, 기존 묶음은 프레임별 `cameras.json`에서 읽음.

**2D labels → Export COCO**는 박스가 있는 카메라 영상을 객체 검출 형식으로 저장. 검수 묶음은 승인 박스를 사용하고, 원본 투영 묶음은 각 박스에 미검수 상태를 기록. JSON의 영상 경로는 녹화 폴더 기준이며, 원본 3D 객체 ID로 추적 가능. [COCO 데이터 형식](https://cocodataset.org/#format-data)

검수 창의 **Attach road labels…**에서 같은 녹화로 생성한 도로 라벨 `report.json`을 고른다. 선택한 프레임의 BEV 마스크·도로 벡터·카메라 투영만 묶음에 추가된다. 프레임 시각과 카메라 보정이 일치해야 한다. 옮긴 묶음을 **Camera + LiDAR**로 열면 승인 박스와 도로 라벨을 함께 볼 수 있다. 도로 라벨의 출처는 공식 지도 투영으로 기록된다.

```python
from tools.reviewed_scene_dataset import ReviewedSceneDataset

sample = ReviewedSceneDataset("scene-0916-reviewed")[0]
points = sample["lidar_xyzi"]
boxes = sample["boxes_3d"]
front = sample["cameras"]["CAM_FRONT"]
road = sample.get("road_labels")  # 첨부했으면 bev_drivable, bev_vectors_xy_m, cameras 포함
```

`python tools/reviewed_scene_dataset.py ./scene-0916-reviewed`로 이동한 묶음의 센서 파일, 프레임 시각, 승인 라벨 연결을 검사할 수 있다. 스크립트에서 같은 묶음을 만들려면 실행 파일의 `--export-reviewed-scene RECORDING --labels RUN/result/labels --scene NAME --output NEW_DIR`를 사용한다. `--frame LIDAR_TOKEN`을 반복해 프레임을 지정하고 `--road-labels REPORT.json`으로 도로 라벨을 첨부할 수 있다.

nuScenes Mini와 Trainval의 공식 주석은 준비한 기록에 연결할 수 있다. `sample_token`으로 키프레임을 검증하고 공식 3D 박스를 LiDAR 좌표로 변환한다. **Analysis → Tracks & tests → Review session labels**에서 각 카메라에 투영한 박스를 볼 수 있고, **Analysis → Tracks & tests → Dataset tracks**에서 같은 객체의 공식 ID로 프레임을 따라갈 수 있다. 검수본은 씬의 `labels/<scene>/track-reviews/` 아래에 저장된다. [nuScenes 주석 형식](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)

```sh
nusc="$HOME/Datasets/nuscenes-prepared"
"$python" tools/nuscenes_labels.py "$HOME/Datasets/nuScenes" "$nusc" --version v1.0-mini
"$app" vision --session "$nusc" --session-review labels
"$app" vision --session "$nusc" --session-review dataset-tracks
```

Mini-val에서 CenterPoint tiny와 두 트래커 설정을 비교한 실행은 아래와 같다. 연속 LiDAR 스윕을 처리하고 공식 주석이 있는 키프레임에서 점수를 계산한다.

```sh
"$python" modules/lidar/tools/benchmark_perception.py --dataset "$HOME/Datasets/nuScenes" \
  --runner "$app" --studio-runner --output ./mini-val-centerpoint \
  --split mini_val --no-ground --detector tiny --score .35 \
  --track studio:3:0.8 --track longer:2:1.8
```

Boreas Objects의 공식 학습 구간에서는 128채널 LiDAR와 실제 카메라 촬영 시각의 pose, 공개 3D 박스를 연결한다. `--continuous`는 공식 주석 사이의 긴 공백에 같은 기록의 카메라와 LiDAR 프레임을 넣어 재생을 잇는다. 라벨 편집기의 **Previous labeled**, **Next labeled**는 주석이 있는 프레임으로 이동한다. [Boreas 데이터 형식](https://github.com/utiasASRL/pyboreas/blob/8e100ff82ecd4992511da61b016398dbd230f205/DATA_REFERENCE.md) · [공식 학습 구간](https://github.com/utiasASRL/pyboreas/blob/8e100ff82ecd4992511da61b016398dbd230f205/pyboreas/data/splits.py)

```sh
dataset_root="$HOME/Library/Application Support/Perception Studio/datasets"
.venv/bin/python tools/boreas_recording.py long-71s --continuous --cache "$dataset_root/boreas-objects-raw" \
  --output "$dataset_root/prepared-boreas-continuous-71s"
.venv/bin/python tools/boreas_recording.py long-59s --continuous --cache "$dataset_root/boreas-objects-raw" \
  --output "$dataset_root/prepared-boreas-continuous-59s"
```

## BEVFormer-Tiny 원본 평가

BEVFormer-Tiny는 ECCV 2022 모델의 비교 기준선으로 사용한다. `tools/bevformer_inference.py`는 원본 리비전 `846fb5bcf0ff746f4f50dfa436c7ccbf7e3122bd`와 공식 24 epoch 체크포인트를 확인한 뒤, 저자의 변환기·모델·출력 변환을 사용한다. 현재 실행 범위는 nuScenes Mini의 공식 `mini_val` 2개 씬·81프레임이다. [BEVFormer 원본](https://github.com/fundamentalvision/BEVFormer/tree/846fb5bcf0ff746f4f50dfa436c7ccbf7e3122bd)

모델 전용 Python 3.8 환경에는 PyTorch `1.9.1+cu111`, torchvision `0.10.1+cu111`, mmcv-full `1.4.0`, mmdet `2.14.0`, mmdet3d `0.17.1`, mmsegmentation `0.14.1`, NumPy `1.19.5`, numba `0.48.0`을 사용한다. 공식 평가기는 Studio 도구를 실행할 수 있는 Python 3.10 이상과 `nuscenes-devkit==1.2.0`·`ijson` 환경에서 실행한다. CAN bus 확장은 `canbus_root/can_bus/`에 둔다. [원본 설치 안내](https://github.com/fundamentalvision/BEVFormer/blob/846fb5bcf0ff746f4f50dfa436c7ccbf7e3122bd/docs/install.md) · [CAN bus 데이터](https://www.nuscenes.org/tutorials/can_bus_tutorial.html)

```sh
"$bevformer_python" tools/bevformer_inference.py prepare \
  --upstream "$bevformer_checkout" --checkpoint "$bevformer_weights" \
  --dataset-root "$nuscenes_mini" --canbus-root "$canbus_root" --output ./bevformer-inputs
"$bevformer_python" tools/bevformer_inference.py run \
  --upstream "$bevformer_checkout" --checkpoint "$bevformer_weights" \
  --prepared ./bevformer-inputs --recording "$prepared_mini_val" \
  --evaluation-python "$evaluation_python" --device cpu --output ./bevformer-mini-val
```

CPU 모드는 저자의 PyTorch attention 경로를 사용한다. GPU 실행은 `--device cuda:0`으로 선택한다. 입력 변환은 평가 프레임 전체와 씬 연결·6카메라·CAN bus를 검사하고 원본 표·영상·가중치의 SHA-256을 남긴다. 실행 결과에는 `results_nusc.json`, 프레임별 forward 시간·평균·p95, CUDA 메모리 사용량, 실행 장치·라이브러리 버전과 공식 mAP·NDS를 저장한다. 처음 5프레임은 시간 요약에서 제외하며 영상 읽기와 평가 시간은 forward 시간에 포함하지 않는다. 결과의 `results_nusc.json`은 **Camera + LiDAR → Open results…**에서 바로 열 수 있다. 프레임을 이동하며 카메라 단독 검출과 공식 주석·실측 LiDAR를 함께 보고, 누락·오검출 숫자에서 해당 사례로 이동한다. 같은 화면에서 `evaluation/provenance.json`을 열면 공식 mAP·NDS가 보고서에 추가된다. **Compare another…**로 LiDAR 단독 또는 카메라·LiDAR 결과를 나란히 비교한다.

Ubuntu CPU에서 `mini_val` 81프레임을 실행해 공식 mAP 26.56%·NDS 32.79%를 얻었다. 8스레드에서 forward 평균은 1.85초, p95는 1.90초였다. 앱에서 첫 프레임의 검출 박스와 같은 프레임의 실측 LiDAR 34,752점을 함께 확인했다. CUDA 실행과 전체 `val` 평가는 후속 검증이다.

원본 학습 경로도 CPU/CUDA를 선택해 실행할 수 있다. `--include-training`은 공식 `mini_train` 323프레임·8개 씬과 `mini_val` 81프레임·2개 씬이 겹치지 않는지 검사하고, 양쪽 영상·시간 연결·CAN bus·주석 해시를 저장한다. 원본 데이터 증강·모델·손실·AdamW·학습률 스케줄과 MMCV runner를 사용한다. CPU에서는 MMCV scatter가 추가한 차원을 제거하고 GridMask의 명시적 CUDA 이동을 입력 장치로 연결한다. 원저자 체크아웃은 수정하지 않는다.

```sh
"$bevformer_python" tools/bevformer_inference.py prepare \
  --upstream "$bevformer_checkout" --checkpoint "$bevformer_weights" \
  --dataset-root "$nuscenes_mini" --canbus-root "$canbus_root" \
  --include-training --output ./bevformer-training-inputs
"$bevformer_python" tools/bevformer_inference.py train \
  --upstream "$bevformer_checkout" --checkpoint "$bevformer_weights" \
  --prepared ./bevformer-training-inputs --device cpu --iterations 4 --output ./bevformer-finetune
"$bevformer_python" tools/bevformer_inference.py run \
  --upstream "$bevformer_checkout" --checkpoint "$bevformer_weights" \
  --prepared ./bevformer-training-inputs --trained-run ./bevformer-finetune \
  --recording "$prepared_mini_val" --evaluation-python "$evaluation_python" \
  --device cpu --output ./bevformer-finetune-evaluation
```

`--iterations`를 생략하면 원본 설정의 24 epoch를 실행한다. 출력은 옵티마이저 상태를 포함한 `trained.pth`, 매 갱신의 손실·학습률, 파라미터 해시와 입력 출처다. 재평가는 체크포인트·학습 기록·준비 데이터의 연결을 확인한다. CPU에서 4회 갱신에 33.35초가 걸렸고, 재평가 mAP 25.51%·NDS 31.17%로 원본 가중치보다 낮았다. 이는 제한한 학습 경로의 실행 검증이며 전체 학습이나 성능 향상 결과가 아니다.

## MonoIA 원본 추론 — CVPR 2026

`tools/monoia_inference.py`는 MonoIA 원본 리비전 `69d6ee30ca5e44848727387dd44af6d56d62c24f`와 공식 KITTI Val 체크포인트·내부 보정 임베딩을 확인한 뒤 저자의 전처리·모델·후처리를 실행한다. 현재 공개 설정은 KITTI이며 nuScenes·Waymo 설정은 원저자가 아직 공개하지 않았다. [MonoIA 원본](https://github.com/alanzhangcs/MonoIA) · [공식 가중치](https://huggingface.co/zhihao406/MonoIA/tree/e9c56d4f474bda66de8926f9dae8008c656addf7)

별도 Python 3.9 환경에서 PyTorch `2.4.1`·torchvision `0.19.1`·NumPy `1.26.4`·Pillow `9.5.0`·SciPy·scikit-image·scikit-learn·OpenCV·numba·PyYAML·tqdm을 사용한다. CPU는 저자가 제공한 `ms_deform_attn_core_pytorch`를 호출한다. 원본의 명시적 CUDA 텐서 이동과 사용하지 않는 손실 생성은 CPU 입력 장치로 연결하고, CUDA 전용 평가기는 추론에서 불러오지 않는다. CUDA 모드는 저자의 확장 빌드가 필요하다. 원저자 체크아웃은 수정하지 않는다.

```sh
"$monoia_python" tools/monoia_inference.py --upstream "$monoia_checkout" \
  --checkpoint "$monoia_kitti_val_weights" --dataset-root "$kitti_object_root" \
  --split val --device cpu --output ./monoia-kitti-review
./build/perception_studio vision --session ./monoia-kitti-review --session-frame 1 \
  --scene ./monoia-kitti-review/scenes/000008.json
```

KITTI 형식의 `ImageSets/{test,val}.txt`, `{testing,training}/image_2`, `calib`를 사용하며 `val`은 대응 `label_2`도 필요하다. `--frame`을 반복해 같은 분할의 특정 프레임만 고를 수 있다. 원본 KITTI 검출 파일, 전체 정밀도의 `detections.json`, 프레임별 forward 시간과 LiDAR 좌표계 `SceneSnapshot`을 저장한다. 대응 XYZI 파일이 있으면 실제 스캔을 참조하는 `frames.jsonl`도 내보낸다. 촬영 시간이 없는 KITTI object 데이터는 `unspecified`와 0을 미기록 시간으로 표시하며, 시계열 매핑용 시각으로 만들지 않는다. 선택한 원본 영상·보정·라벨·표시용 스캔과 코드·가중치의 SHA-256을 기록한다.

원본의 불확실성 가중 `score`는 1을 넘을 수 있다. KITTI 파일과 `detections.json`에는 그대로 보존하고, 0–1 범위의 값만 장면의 `confidence`에 넣는다. 공개 KITTI 3프레임의 CPU 실행에서 첫 프레임의 박스 7개를 확인했다. 전체 KITTI AP와 CUDA 실행은 아직 검증하지 않았다. `--official-evaluation`은 CUDA에서 제공한 `val.txt` 전체를 저자의 KITTI 평가기로 처리하며 사용한 분할 해시와 샘플 수를 남긴다.

## SpatialRetrievalAD 지도 입력 준비

`tools/spatial_retrieval_inputs.py`는 원저자의 NuGeo SDK와 MapTRv2+Geo 변환기를 수정 없이 실행한다. 데이터는 고정된 Hugging Face 리비전에서 Mini에 필요한 위성 지도 4장과 파노라마 116장만 내려받는다. 공개 메타데이터와 영상의 SHA-256을 확인하고, 새 출력 폴더에서 거리뷰·위성 조각을 생성한다. [원본 지도 모델](https://github.com/SpatialRetrievalAD/Online-Mapping/tree/cc463405f514159a2afd0056090cdd0e5237d4df) · [원본 SDK](https://github.com/SpatialRetrievalAD/SpatialRetrievalAD-Dataset-Devkit/tree/2e772f42a2dd7cd9866fa8b685f85ab67c6cecef) · [지리 데이터](https://huggingface.co/datasets/SpatialRetrievalAD/nuScenes-Geography-Data/tree/8dd272d343c8da0f9d713d1d4d78a8b47dad7f4d)

```sh
"$nuscenes_python" tools/spatial_retrieval_inputs.py fetch \
  --dataset-root "$nuscenes_mini" --assets ./nugeo-assets
"$nuscenes_python" tools/spatial_retrieval_inputs.py geography \
  --dataset-root "$nuscenes_mini" --assets ./nugeo-assets \
  --devkit "$nugeo_checkout" --output ./nugeo-prepared
"$maptr_python" tools/spatial_retrieval_inputs.py mapping \
  --dataset-root "$nuscenes_mini" --geography ./nugeo-prepared --devkit "$nugeo_checkout" \
  --upstream "$spatial_mapping_checkout" --checkpoint "$maptrv2_geo_24ep_weights" \
  --canbus-root "$canbus_root" --output ./maptrv2-geo-inputs
```

NuGeo 실행에는 `nuscenes-devkit`, NumPy·Pillow·OpenCV·tqdm·SciPy가 필요하다. 지도 입력 변환은 원본 MMDetection3D 환경에서 실행하며 원본 nuScenes map expansion v1.3도 필요하다. 선택한 offline 지도 데이터셋에 맞춰 저자의 `tools/maptrv2/custom_nusc_map_converter.py`를 사용하며, 일반 nuScenes 변환기에 없는 `annotation` 필드를 검사한다. 검증한 변환 환경은 NumPy 1.22.2·Shapely 1.8.5.post1·NetworkX 2.8.8이다. 소스·데이터 리비전, 공식 24 epoch 가중치 해시, 학습·검증 씬 분리, 영상·보정 행렬·출력 파일을 검사해 `provenance.json`에 남긴다.

실제 Mini 404프레임에서 위성 조각 404장과 거리뷰 2,190장을 생성했다. 학습 분할의 거리뷰 234개 결측은 그대로 유지하며 검증 81프레임은 6개 뷰가 모두 있다. 원본 변환기가 생성한 검증 벡터는 divider 465개·ped_crossing 76개·boundary 287개이며, 3개 클래스 모델이 사용하지 않는 centerline 531개도 입력에 보존했다. 이 단계는 원본 모델용 입력 준비이며 MapTRv2+Geo의 CUDA 추론·학습·벡터 AP 검증은 아직 수행하지 않았다.

## SpatialRetrievalAD 원본 지도 추론

`tools/spatial_retrieval_inference.py`는 같은 원본 리비전과 [공식 MapTRv2+Geo 24 epoch 가중치](https://drive.google.com/file/d/1AHya2zP9H50DrHA2DN6WiNj0x1cJQEkt/view)를 사용한다. SHA-256 `0fce0c51b913d8851fee5b45e55ed58cc50cddbdc7fca9bee16ee9097db647b5`를 검사하고 **41,969,312개 파라미터를 strict load**한다. 원본 6카메라·6거리뷰·위성 입력, LSS·지리 검색 융합·decoder·출력 변환·Chamfer AP 평가기를 사용한다. 모델의 2D BEV 벡터는 높이 복원 결과와 구분한다.

검증 환경은 Python 3.8.20, Torch 1.10.0+cu113, torchvision 0.11.0+cu113, mmcv-full 1.4.0, mmdet 2.14.0, 저자의 저장소에 포함된 mmdet3d **0.17.2**, NumPy 1.22.2, Shapely 1.8.5.post1, NetworkX 2.8.8이다. mmdet3d는 `mmdetection3d/`에서 별도로 빌드하며 설치된 Python 패키지 파일을 원본과 대조한다. 저자가 제공한 `QuickCumsum` PyTorch pooling·attention CPU 경로를 사용하고, 공개된 pooling 값·미분 예제로 검사했다. 선택하지 않은 GKT·VoVNet은 import하지 않는다. 원본 loader의 위성 투영 행렬 하나를 원본 encoder가 기대하는 한 뷰 목록으로 감싸고, MMCV CPU 영상 배치 차원을 맞춘다. 원본 체크아웃은 수정하지 않는다. CUDA 실행·CPU/CUDA 수치 일치는 아직 검증하지 않았다.

```sh
"$maptr_python" tools/spatial_retrieval_inference.py --upstream "$spatial_mapping_checkout" \
  --checkpoint "$maptrv2_geo_24ep_weights" --prepared ./maptrv2-geo-inputs \
  --geography ./nugeo-prepared --device cpu --output ./maptrv2-geo-evaluation
# 중단한 경우 같은 명령에 --resume 추가.
.venv/bin/python tools/research_results.py map "$prepared_recording" \
  ./maptrv2-geo-evaluation/original-results/nuscmap_results.json \
  --sample "$sample_token" --model MapTRv2+Geo --output ./map-scene.json
./build/perception_studio vision --session "$prepared_recording" --session-frame 1 --scene ./map-scene.json
```

실제 첫 프레임에서 원본 벡터 50개를 생성했고 앱의 실제 LiDAR 34,752점 위에 표시했다. 화면은 기본 score 0.5 이상인 6개 벡터를 보여주며, `--min-score 0`으로 전체 표시를 선택할 수 있다. 원본 예측과 AP 평가는 항상 필터 없이 유지한다. 실제 첫 2프레임에서 중단·재개와 연속 실행의 모든 원본 tensor 및 벡터 값이 정확히 일치했다. 공식 Mini-val 2씬·81프레임 전체의 원본 Chamfer mAP는 **89.94%**이며 divider 95.19%·ped_crossing 98.15%·boundary 76.47%다. 부분 실행에서는 AP를 만들지 않는다. Mini-val은 전체 nuScenes validation의 일부이며 전체 벤치마크 결과로 간주하지 않는다.

`--without-retrieval`은 **같은 가중치**에서 저자의 `use_streetview`·`use_satellite` 스위치를 끄는 ablation이다. 동일 입력·보정·분할·가중치를 유지하고 보고서에 조건을 명시한다. 별도로 학습한 카메라 전용 모델 성능으로 해석하지 않는다. 같은 81프레임의 mAP는 **14.10%**였다. 두 실행의 씬·시각·가중치·영상 해시와 생성된 정답 파일이 같은지 확인했다. [결과·해시·조건](experiments/maptrv2-geo-mini-val.json) 학습과 원본 CUDA 검증은 후속 작업이다.

준비한 녹화를 연 뒤 **Research → Vector map review → Evaluate MapTR output**에서 `nuscmap_results.json`과 원본 변환기가 출력한 지도 정답 JSON(`GTs`)을 선택한다. 같은 샘플끼리 연결해 원본 Chamfer 코드로 0.5·1.0·1.5m에서 채점한다. **AP by class**에서 씬별 점수를 보고, **Compare**의 **Worst first**에서 프레임별 누락과 오검출을 확인한다. 화면의 점수 필터는 표시용이며 AP에는 모든 예측이 들어간다. [원본 평가 코드](https://github.com/SpatialRetrievalAD/Online-Mapping/tree/cc463405f514159a2afd0056090cdd0e5237d4df/projects/mmdet3d_plugin/datasets/map_utils)

## Occ3D 정답 데이터 준비와 검수

`tools/occ3d_inputs.py`는 Occ3D의 Mini 404프레임을 추출하고 원본 nuScenes의 LiDAR 시각·ego pose와 6카메라 촬영 시각·보정·영상 이름을 대조한다. XYZ 200×200×16 격자, 0.4m voxel, 18개 의미 클래스와 LiDAR·카메라 가시성 마스크를 검사한다. [Occ3D 원본 설명](https://github.com/Tsinghua-MARS-Lab/Occ3D)

원저자 Drive의 다운로드 한도로 인해 현재 입력은 공개 [재배포본](https://huggingface.co/datasets/RoyYao233/occ3d-nuscenes-transfer/tree/b679e0ace1dc03d0a86737cb73fa790df03a0ad5)을 사용한다. 리비전·파일 크기·SHA-256을 고정했으며, 원저자 아카이브의 체크섬과 일치하는지는 확인하지 못했다. `provenance.json`은 재배포 출처를 명시하고 모든 입력·출력 해시를 저장한다. 학습·추론 결과로 간주하지 않는다.

```sh
.venv/bin/python tools/occ3d_inputs.py fetch --source ./occ3d-downloads
.venv/bin/python tools/occ3d_inputs.py prepare --source ./occ3d-downloads \
  --dataset-root "$nuscenes_mini" --output ./occ3d-mini
.venv/bin/python tools/occ3d_inputs.py scene --source ./occ3d-mini \
  --recording "$prepared_recording" --sample "$sample_token" --output ./occupancy-labels.json
./build/perception_studio vision --session "$prepared_recording" --session-frame "$frame_number" \
  --scene ./occupancy-labels.json
```

`scene`은 선택한 녹화 프레임과 정답의 시각·자세·해시가 같은 경우만 내보낸다. 카메라에서 관측된 occupied voxel을 최대 40,000개까지 희소 표시하며 free·미관측 voxel은 화면에서 생략한다. 실제 Mini 첫 검증 프레임에서는 정답 voxel 12,601개를 앱에서 확인했다. 화면에는 **Dataset labels**로 표시한다. 원본 404개 정답 NPZ와 전체 가시성 마스크는 그대로 보존한다.

## LiDAR 누적과 3D 점유 비교

**Research → Occupancy review**에서 시작한다. 데이터가 없으면 **Prepare data**로 nuScenes Mini와 Occ3D 라벨을 받는다. 이전 결과는 **Last results**로 연다.

- **LiDAR coverage → Compare scans**에서 현재 스캔과 최대 5개 키프레임을 비교한다. 같은 씬의 이전 4개 스캔을 현재 차량 좌표로 옮기고 씬이 바뀌면 이력을 비운다.
- **LiDAR / labels**에서 현재 관측은 하늘색, 누적으로 추가된 관측은 초록색, 정답상 비어 있는 곳에 남은 점은 주황색이다. **Camera projection**은 촬영 시점별 자차 위치를 보정해 현재 스캔을 6개 카메라에 투영한다.
- **Class scores**에서 선택한 프레임과 전체 결과를 비교한다. 관측률은 카메라에 보이는 점유 복셀 중 LiDAR 점이 하나 이상 들어간 비율이다. 같은 복셀의 여러 점은 한 번만 세고 미관측 영역은 제외한다.

[Mini 검증 2개 씬·81프레임 결과](experiments/occ3d-lidar-coverage.json)에서 관측률은 16.75%에서 35.22%로 늘었다. 빈 공간에 점이 찍힌 복셀도 4,441개에서 36,953개로 늘었다. 움직이는 물체의 과거 위치가 남을 수 있으므로 관측률만으로 모델 정확도나 가려진 형상의 복원 품질을 판단할 수 없다.

**Object motion → Largest change**는 빈 공간과 충돌한 복셀의 변화가 가장 큰 프레임을 열고, 변화가 집중된 16 m 구역을 확대한다. 왼쪽은 자차 이동만 보정한 결과, 가운데는 차량·보행자의 이동까지 보정한 결과, 오른쪽은 Occ3D 라벨이다. 주황색은 빈 공간과 충돌한 곳이다. 수치는 확대 영역 밖도 포함한다.

nuScenes의 정답 박스로 동일 객체를 찾아 과거 점을 현재 자세로 옮겼다. 둘 이상의 박스에 속하거나 현재 대응하는 객체가 없는 점은 그대로 유지했다. 81프레임에서 빈 공간과 충돌한 복셀은 36,953개에서 21,243개로 줄었다. 정답 박스가 필요한 오프라인 비교이며 자동 추적 정확도를 측정하지 않는다.

**LiDAR coverage · saved tracks**는 앱에서 저장한 검출·추적 결과로 같은 실험을 반복한다. **Scene detection… → Track at full LiDAR rate**를 켜고 두 씬을 같은 모델과 점수 기준으로 처리해 둔다. 두 씬에 공통인 설정 중 최신 실행 쌍을 선택하고 원본 스캔 목록·캘리브레이션을 대조한다. 키프레임에서 실제 검출로 확인한 박스만 쓰고 관측이 끊겨 예측으로 이어진 박스는 건너뛴다.

CenterPoint tiny(0.35)로 보정했을 때 충돌 13,076개가 사라지고 2,271개가 새로 생겼다. 합계는 36,953개에서 26,148개로 29.2% 감소했다. **Object motion → Most new conflicts**에서 새 충돌이 가장 많은 프레임을 확인한다. 새 충돌과 사라진 충돌은 같은 프레임에서도 함께 발생할 수 있다.

## 원본 Occupancy 추론과 진행 중 결과 검수

같은 화면에서 **BEVFormer-Occ → Python environment…**로 원본 전용 환경을 고른다. **CAN bus folder…**에서 Mini의 10개 `scene-*_pose.json`이 들어 있는 `can_bus` 폴더를 선택한 뒤 **Run inference**를 누른다. 원본 코드와 가중치는 자동으로 받는다. 다운로드 한도에 걸리면 **Model files → Weights…**에서 보유한 공식 가중치를 선택한다. 원본 검증이 끝난 뒤 저장된 시간 이력이 있으면 **Resume inference**로 이어서 실행할 수 있다.

`tools/cvt_occ_inference.py`는 [CVT-Occ 원본](https://github.com/Tsinghua-MARS-Lab/CVT-Occ/tree/42c1d4e49d5f170840e991db1c3d73f56791d53f)의 **BEVFormer occupancy 기준선**을 실행한다. 최신 모델을 재현했다는 의미는 아니다. 원본 config `projects/configs/cvtocc/bevformer_nuscenes.py`, ResNet101 DCNv2, 6층 encoder, 7프레임 시간 이력, 200×200×16 출력과 원본 전처리를 사용한다. [공식 24 epoch 가중치](https://drive.google.com/uc?id=1x81JjFIALkVq_U6ZVUaTkVedyH5rTrjQ)의 SHA-256은 `ee78c17c93c90e662109c002fdb145206008c482a9432cc0bf78692f9cd600ed`이며 63,251,664개 파라미터를 strict load한다.

검증 환경은 Python 3.8.20, Torch 1.10.0+cu113, torchvision 0.11.1+cu113, mmcv-full 1.4.0, mmdet 2.22.0, mmdet3d 0.17.1, mmsegmentation 0.14.1, detectron2 0.6, NumPy 1.19.5, numba 0.48.0, SciPy 1.10.1이다. MMDetection3D는 원본 `f1107977dfd26155fc1f83779ee6535d2468f449`, detectron2는 `d1e04565d3bec8719335b88be9e9b961bf3ec464`에서 빌드했다. CPU에서는 저자의 PyTorch attention 경로와 DCNv2 CPU 구현을 사용한다. 선택한 원본 모듈만 import해 무관한 SOLOFusion 의존성을 건너뛰고, MMCV CPU scatter의 영상 차원 및 원본 평가기의 사용하지 않는 CUDA 임시 할당만 맞춘다. 원본 저장소는 수정하지 않는다. CUDA 실행과 CPU/CUDA 수치 일치는 아직 검증하지 않았다.

```sh
"$occ_python" tools/cvt_occ_inference.py prepare --upstream "$cvt_occ_checkout" \
  --checkpoint "$bevformer_occ_24ep_weights" --labels ./occ3d-mini \
  --dataset-root "$nuscenes_mini" --canbus-root "$canbus_root" --output ./occ-original-inputs
"$occ_python" tools/cvt_occ_inference.py run --upstream "$cvt_occ_checkout" \
  --checkpoint "$bevformer_occ_24ep_weights" --labels ./occ3d-mini \
  --prepared ./occ-original-inputs --device cpu --output ./occ-evaluation
# 중단한 경우 같은 명령에 --resume 추가. 입력·가중치·런타임과 이전 예측 해시가 같아야 한다.
.venv/bin/python tools/occupancy_review.py --run ./occ-evaluation --prepared ./occ-original-inputs \
  --labels ./occ3d-mini --recording "$prepared_recording" --output ./occ-review --watch
./build/perception_studio vision --occupancy-review ./occ-review
```

공식 Mini 학습 323프레임·검증 81프레임의 씬 분리와 입력 해시를 검사한다. 원본 모델의 시간 특징을 저장해 재개하며, 실제 첫 2프레임에서 중단·재개와 연속 실행의 예측 및 원본 confusion matrix가 완전히 일치했다. **전체 Mini-val 2씬·81프레임의 camera-visible nonfree mIoU는 33.81%**다. 원본 평가기의 카메라 가시성 마스크와 free 제외 mIoU를 사용하고, 검수 도구가 NumPy로 관측 voxel 10,536,444개의 confusion matrix를 독립 대조했다. `--max-frames`로 제한한 실행은 전체 검증으로 표시하지 않는다. [전체 결과와 해시](experiments/bevformer-occ-mini-val.json)

Vision 메뉴의 **Occupancy review**에서 원본 6카메라, 같은 좌표의 예측·정답·오류, 클래스별 IoU를 전환한다. 실행 중 완료한 프레임은 자동 갱신하며 이전 프레임을 선택하면 자동 추적을 멈춘다. 화면은 위에서 본 표시용 투영이고 점수는 3D 전체 격자로 계산한다. 미관측 voxel은 오류·정답으로 만들지 않는다. 원본 가중치·dense 예측·정답 마스크는 보존한다. 학습, CUDA 및 전체 nuScenes validation 평가는 후속 검증이다.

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

CPU로 실행할 수 있는 [멀티카메라 모방학습 기준선](../tools/imitate.py)도 있다. 각 카메라의 저해상도 밝기 특징에서 전체 미래 경로를 회귀한다. 주행 씬을 통째로 나눠 학습·평가하며, 학습과 평가에 같은 씬을 넣으면 실행을 중단한다.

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

여러 주행을 넣고 한 번에 비교하려면 `planner_benchmark.py`를 사용한다. 평가할 주행 하나를 통째로 빼고 나머지 주행으로 두 카메라 모델을 학습한다. 비교 보고서에는 프레임 전체 평균과 주행별 동일 가중치 평균, 장면 조건별 ADE·FDE가 들어 있다. 궤적 구간 안에 pose 공백이 있으면 제외한다.

```sh
python tools/planner_benchmark.py city-drive residential-drive highway-drive --output planning-run
python tools/planner_review.py city-drive residential-drive highway-drive \
  --benchmark planning-run --output planning-run/review
perception_studio vision --trajectory-review planning-run/review
perception_studio vision --trajectory-review planning-run/comparison.json
```

기록 pose에서 정차·정지 진입·재출발·좌우 회전을 분류한다. 정차 기준은 0.5 m/s 이하, 재출발과 정지 진입의 이동 기준은 1 m/s 이상이다. 시작 전과 예측 구간 끝의 0.5초를 비교한다. 회전은 2 m 이상 이동하면서 처음 방향 대비 15° 이상 바뀐 경우다. 회전과 속도 변화가 한 프레임에서 겹칠 수 있다. 보고서에는 프레임 수와 함께, 같은 조건이 이어진 구간의 개수와 구간별 동일 가중치 평균을 기록한다. 중간에 조건이 바뀌거나 시각 차이가 750 ms를 넘으면 구간을 나눈다. 첫 화면의 **Trajectory analysis**에서 등속·카메라 예측 궤적과 원본 영상, 기록 궤적을 함께 검수한다. 평가 폴더에서 생성한 `review`를 열면 **View scores**에서 동작별 ADE·FDE와 구간 수를 비교할 수 있다.

nuScenes Mini는 `--all-scenes`로 준비한 폴더 하나를 두 도구에 전달한다. 10개 씬의 339개 평가 프레임에서 3초 ADE는 등속 1.35 m, 카메라 직접 예측 8.39 m, 카메라 잔차 예측 2.19 m였다. 재출발은 1개 구간에서 2프레임이 집계됐다.

`--motion-ablation`은 동일한 ridge 잔차 모델에 과거 1.5초의 ego 위치·yaw·속도만 넣은 결과와 카메라를 함께 넣은 결과를 비교한다. 충분한 과거·미래 pose가 모두 있는 프레임만 평가하며, 표준화와 학습은 평가 씬을 제외한 기록에서만 수행한다. 추가 입력은 12×6 흑백으로 축소한 카메라별 현재 영상이다. 카메라 기록과 예측 원점의 시각 차이도 보고서에 범위로 남긴다.

```sh
python tools/planner_benchmark.py "$prepared" --motion-ablation --output motion-comparison
python tools/planner_review.py "$prepared" --benchmark motion-comparison --output motion-comparison/review
perception_studio vision --trajectory-review motion-comparison
```

점수 화면에 정차 중 예측 이동을 표시한다. 기록상 정차이며 원점에서 0.5 m 이내로 움직인 프레임을 기준으로, 각 모델이 예측 구간 안에서 0.5 m를 넘긴 횟수와 최대 이동 거리 P95를 집계한다. 3초 ADE는 nuScenes Mini 305프레임에서 등속 1.07 m, 과거 움직임 1.02 m, 과거 움직임 + 카메라 2.60 m였다. KITTI Raw 0018·0051·0084를 추가한 9개 주행 2,063프레임에서는 각각 1.83 m, 3.17 m, 4.30 m였다. 재출발 5개 구간의 79프레임에서는 각각 1.69 m, 1.49 m, 2.97 m였다.

#### 카메라·LiDAR 주행 궤적 비교

**Driving examples → Download nuScenes Mini…**에서 장면을 두 개 이상 가져온 뒤 **Trajectory analysis → Compare cameras + LiDAR**를 누른다. **All frames**에서 정차·정지 진입·좌회전·우회전 등 기록에 있는 조건을 고른다. **View cases**에서 전방 영상에 투영한 LiDAR와 실제·예측 궤적을 확인한다. 점선 원은 정차 시 0.5 m 기준이다.

Mini 10장면에서 1.5초 이력과 3초 정답이 있는 305개 구간 중 카메라가 LiDAR보다 늦은 78개를 제외했다. 227개 구간을 모든 모델에 공통 사용하고 한 장면씩 학습에서 제외해 예측했다. 0.5초 간격 6개 지점의 평균 거리 오차가 ADE, 마지막 지점의 오차가 FDE다.

| 입력 | ADE (m) | FDE (m) |
|---|---:|---:|
| 등속 외삽 | 1.155 | 2.498 |
| 과거 움직임 | 1.067 | 2.355 |
| 움직임 + 카메라 6대 | 0.960 | 2.141 |
| 움직임 + LiDAR | 1.090 | 2.400 |
| 움직임 + 카메라 6대 + LiDAR | 0.970 | 2.165 |

영상은 카메라별 12×6 밝기, LiDAR는 차량 좌표계 4 m 격자의 높이 두 구간별 반사점 수를 사용한다. 이 특징을 과거 움직임과 결합해 등속 예측의 잔차를 ridge 회귀로 학습한다. 학습 장면으로만 표준화하며 카메라와 LiDAR의 각 특징 묶음은 차원 수의 제곱근으로 나눈다. 직전 속도가 1 m/s보다 낮으면 센서 입력 가중치를 속도에 비례해 줄인다.

같은 Mini에서 입력 가중치를 조정한 탐색 실험이다. 정지 진입은 1회에 해당하는 5개 구간뿐이며 재출발은 없었다. 융합 모델은 정차 42개 구간 중 19개에서 0.5 m를 넘는 움직임을 예측했다. 이 비교는 기록된 주행의 개방루프 예측이다. 같은 모델을 모의 차량에 적용하는 방법은 [센서 피드백 주행](#센서-피드백-주행)에 정리했다.

#### KITTI Raw 주행별 검증

KITTI Raw 녹화를 열고 **Trajectory analysis → Compare installed KITTI drives**를 누른다. 현재 녹화와 앱 데이터셋 폴더(`prepared*/frames.jsonl`)의 다른 주행을 묶는다. 같은 주행의 여러 녹화 중 가장 긴 하나를 사용하고, 현재 주행은 열어 둔 녹화를 우선한다. 서로 다른 주행이 두 개 이상 필요하다.

- 카메라 4대, Velodyne 원본 XYZI, 차량 자세 사용. 차량 자세 시각 이후에 기록된 영상이나 스캔은 제외한다. 센서 시각의 자세를 보간해 차량 좌표계로 옮긴다.
- **Filter poses**는 선택 사항이다. 녹화 중 [OXTS 위치 불확실성 필드](https://github.com/utiasSTARS/pykitti/blob/master/pykitti/utils.py)가 1 m를 넘거나 패킷이 누락된 주행을 통째로 제외한다. 1 m는 이 비교에 사용한 기준이다. 결과에 제외한 주행과 사유를 표시한다.
- **Fusion + low-speed prior**는 직전 속도가 1 m/s 미만일 때 등속 예측에 더 큰 가중치를 준다. 원래 융합 결과와 나란히 표시한다. **Stationary drift**에서 정차 편차를, **All frames → Restarting**에서 재출발 오차를 확인할 수 있다.

| 3초 ADE (m) | 주행 수 | 구간 수 | 등속 | 움직임 + 카메라 | 움직임 + LiDAR | 융합 | 저속 보정 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KITTI 전체 | 9 | 1,047 | 1.847 | 3.361 | 3.138 | 3.198 | 3.139 |
| KITTI 위치 필터 적용 | 8 | 987 | 1.399 | 1.542 | 1.397 | 1.425 | 1.383 |
| nuScenes Mini | 10 | 227 | 1.155 | 0.960 | 1.090 | 0.970 | 0.942 |

KITTI 주행은 2011-09-26의 0005·0018·0019·0035·0051·0084·0093, 09-30의 0027, 10-03의 0042에서 확보한 구간이다. 위치 필터는 0093(18.67–44.35 m)을 제외한다. 학습과 평가 구성이 함께 바뀌므로 두 행의 차이로 모델 개선 폭을 판단할 수 없다.

위치 필터를 적용한 KITTI에서 저속 보정 후 정차 중 0.5 m를 초과한 예측은 164개 중 161개에서 10개로 줄었다. 재출발 4회에 걸친 38개 구간의 ADE는 1.41 m에서 1.65 m로 증가했다. 두 데이터셋 모두 기록을 확인하며 보정 방식을 조정한 결과다.

#### 센서 피드백 주행

**Trajectory analysis**에서 위의 nuScenes 또는 KITTI 비교를 마친 뒤 **Run options → Run sensor feedback**을 누른다. 첫 실행의 **Prepare Waymax and run**은 전용 실행 환경도 설치한다. 구간과 모델을 선택하고 **Play**를 누르면 전방 카메라와 점군 위에 기록 차량(주황), 모의 차량과 3초 계획(초록)이 표시된다. **All segments**에서 전체 구간의 종료 사유를 확인한다.

평가 장면을 학습에서 제외한 모델을 그대로 불러온다. 과거 1.5초의 기록으로 시작한 뒤 매번 3초 경로를 예측하고 1초 지점을 따라 [Waymax 자전거 모델](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py)로 다음 센서 시각까지 이동한다. 다음 예측에는 모의 차량의 이동 이력이 들어간다.

- **Motion only**는 이동 이력만 사용한다. **Fixed sensors**는 매 시각 원래 위치에서 기록한 영상과 점군을 그대로 사용한다.
- **Reprojected fusion**은 모의 차량 위치로 점군을 옮기고, LiDAR 깊이로 카메라 시점을 근사해 두 센서의 특징을 다시 계산한다. 깊이가 없는 곳은 회전만 반영한다. **Fusion + low-speed prior**는 여기에 저속 보정을 적용한다.
- 0.75초 넘는 센서 공백에서 구간을 나눈다. 최소 2초가 필요하며 6초에 도달한 첫 프레임에서 구간을 끝낸다. 위치 차이 3 m 또는 방향 차이 15° 초과, 재투영한 카메라들의 평균 화면 채움률 70% 미만, nuScenes 주석 박스와의 겹침에서 조기 종료한다.

| 공통 시간대의 구간 평균 ADE (m) | 이동 이력 | 기록 센서 | 재투영 융합 | 융합 + 저속 보정 | 재투영 융합 완주 |
|---|---:|---:|---:|---:|---:|
| nuScenes Mini 9장면 | 0.863 | 0.779 | 0.783 | 0.766 | 10/21 |
| KITTI Raw 위치 필터 적용 7주행 | 0.877 | 0.860 | 0.854 | 0.707 | 8/32 |

**Plan shift**는 재투영한 카메라 또는 LiDAR 특징 한쪽만 기록 시점의 값으로 되돌렸을 때, 3초 계획의 여섯 지점이 평균 몇 cm 이동하는지 보여 준다. 차량 이력과 다른 입력은 유지한다. 값이 클수록 해당 입력의 변화에 민감하다. [데이터셋별 측정값](experiments/sensor-feedback.json)

각 구간에서 네 방식이 모두 진행한 시점까지만 시작점 이후의 위치 오차를 평균했다. 재투영 융합은 nuScenes에서 자세 차이로 6회, 화면 채움률로 5회 중단됐다. KITTI에서는 각각 20회, 4회였다. 두 데이터셋에서 연속 관측이 부족한 장면을 하나씩 제외했다.

주변 차량은 기록을 따라가며, 새로 드러난 표면은 복원하지 않는다. nuScenes는 키프레임에서만 차량·보행자 주석과 가정한 자차 크기(4.5 × 1.9 m)의 평면 겹침을 검사한다. KITTI의 이 녹화에는 해당 주석이 없어 겹침을 평가하지 않는다. 이 실험은 센서 입력과 경로 오차의 관계를 살펴보는 용도다.

#### 카메라·LiDAR 융합 신경망 학습

**Map → Odometry & reports → Trajectory analysis**에서 저장된 궤적 비교를 연다. 새로 분석하려면 **Run options**를 누른다. 저장한 결과가 없으면 실행 옵션이 바로 보인다. 별도 파일 선택 없이 **Saved results**에서 데이터셋과 결과를 변경할 수 있다.

- **Prediction vs. actual** → **KITTI Raw** 또는 **nuScenes** → **Next case**로 카메라·LiDAR 조합에 따른 3초 예측 경로와 실제 궤적 비교
- **Simulation** → **Fusion network** → **Play**로 가장 긴 구간부터 재생. **Input check**에서 카메라·LiDAR 특징을 학습 구간의 평균값으로 바꾼 실험과 비교

**Trajectory analysis**에서 센서 비교를 마친 뒤 **Run options → Baseline models → + Fusion network · CPU**를 선택하고 **Run sensor feedback**을 누른다. 앱이 NAVSIM 전용 Python 환경을 준비한다. **+ Fusion network · CUDA**를 선택하면 기존 CUDA용 NAVSIM 환경 폴더를 지정할 수 있다. 데이터는 현재 비교에 사용한 nuScenes Mini 또는 KITTI Raw 녹화를 그대로 쓴다.

- 각 주행을 한 번씩 평가용으로 남기고 나머지 주행에서 10 epoch씩 학습한다. 카메라별 48×24 흑백 영상, LiDAR 2 m 격자(26×20, 높이 두 구간), 과거 이동 1.5초가 입력이다.
- Studio의 합성곱 인코더와 경로 예측부 사이에 [NAVSIM TransFuser의 GPT 융합 블록](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/agents/transfuser/transfuser_backbone.py#L263)을 연결했다. 등속 경로를 기준으로 0.5초마다 6개 지점의 보정량을 학습한다. 사전 학습 가중치를 쓰지 않은 Studio 실험 모델이다.
- 학습한 가중치를 비교 폴더의 `fusion-*.npz`로 저장하고, 다시 읽은 모델의 예측이 저장 전과 일치하는지 확인한다. 상단 **3 s forecast**는 기록된 위치에서 예측한 값이다. 아래 표의 ADE는 다섯 방식이 함께 주행한 시간만 사용하므로 네 방식으로 실행한 보고서와 평가 시간이 달라질 수 있다.
- 구간 목록의 **Largest network loss**와 **Largest network gain**은 재투영 융합 대비 위치 오차가 가장 많이 늘거나 줄어든 구간으로 이동한다. 같은 시점에서 모델을 바꿔 영상과 경로를 비교할 수 있다.

| CPU 검증 | 3초 예측 ADE 기존 → 신경망 | 모의 주행 공통 ADE 기존 → 신경망 | 완주 기존 → 신경망 |
|---|---:|---:|---:|
| nuScenes Mini 227프레임 | 0.970 → 1.242 m | 0.712 → 0.960 m | 10 → 8 / 21 |
| KITTI Raw 위치 필터 적용 987프레임 | 1.425 → 1.520 m | 0.687 → 0.873 m | 8 → 3 / 32 |

기존 모델은 저속 보정을 추가하지 않은 재투영 융합이다. 두 데이터셋 모두 기존 모델의 오차가 더 작았다. [저장 모델 입력별 검증](experiments/fusion-network.json)에서 KITTI의 영상만 학습 구간의 평균 영상으로 바꾸면 ADE가 1.398 m로 줄었고, LiDAR만 평균 격자로 바꾸면 1.623 m로 늘었다. 입력을 바꾼 실험은 해당 센서 없이 다시 학습한 모델의 성능을 뜻하지 않는다. CUDA 실행은 미검증이다.

#### Scene 3D에서 Alpamayo 경로 계산

카메라와 자차 자세가 들어 있는 녹화를 열고 **Scene 3D → View → Plan with Alpamayo**를 누른다. Alpamayo 1.5가 현재 시점 이후 6.4초의 경로를 계산한다. 주황색 선이 현재 프레임의 3D 화면에 표시된다. **Alpamayo path**에 마우스를 올리면 모델의 판단 설명을 볼 수 있다.

- 모델에는 현재까지 관측한 카메라별 이미지 4장과 최근 1.5초의 자차 자세 16개를 전달한다. 카메라 촬영 시각과 원본 시각을 모두 검사한다. 프레임을 이동하면 경로 표시를 지운다.
- 추론 환경은 [NVIDIA Alpamayo 1.5 설치 안내](https://github.com/NVlabs/alpamayo1.5#prerequisites)를 따른다. Hugging Face 모델 접근 권한과 CUDA GPU가 필요하다. 앱을 시작할 때 `PERCEPTION_ALPAMAYO_PYTHON`에 이 환경의 Python 실행 파일 경로를 지정한다. 앱은 PyTorch SDPA로 실행한다.

#### Alpamayo 결과 파일 검수

Alpamayo 2 Edge에서 추론한 결과는 `safetensors`를 설치한 뒤 가져온다. 매칭 파일 JSONL에 `scene`, `frame`, `timestamp_ns`, `timestamp_domain`, `output`을 한 줄씩 기록한다. `output`은 해당 t0의 공식 `output.safetensors` 경로다. `--step-ms`에는 사용한 모델의 예측 간격을 지정한다. 다중 후보의 `--trajectory-set`과 `--sample`은 평가 전에 정한다.

**Trajectory analysis → Import Alpamayo output**에서 매칭 파일과 후보 번호를 선택할 수 있다. 공식 0.1초 간격 출력과 차량이 기록한 3초 궤적을 비교해 ADE/FDE를 표시한다. 같은 폴더에 공식 `output.json`이 있으면 선택한 후보의 설명과 당시 내비게이션 입력도 함께 표시한다. [NVIDIA 원본 출력 형식](https://github.com/NVlabs/alpamayo2-edge/blob/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e/src/alpamayo2_edge/inference.py)

```sh
"$python" -m pip install safetensors
"$python" "$research" alpamayo targets.jsonl vla-manifest.jsonl \
  --step-ms 100 --output vla-predictions.jsonl
"$python" "$research" trajectory-metrics targets.jsonl \
  --predictions vla-predictions.jsonl --model Alpamayo2-Edge
```

외부 모델별 실행 환경과 가져오기 방식은 [앱 실행 범위](#앱-실행-범위)에 정리했다. CenterPoint를 이용한 카메라 라벨 후보 생성을 실제 KITTI에서 확인했다. ADE/FDE는 기록 기반 오프라인 궤적 오차다.

## NAVSIM 원본 모방학습 기준선

**Research → Train a planner**.

1. **Vehicle state**를 선택하고 **Prepare NAVSIM**을 누른다. 앱이 Python 3.9 CPU 환경과 OpenScene Mini를 설치한다. 기존 warmup 지도가 원본과 일치하면 재사용한다. 처음부터 설치할 때는 여유 공간 7 GB를 권장한다.
2. **Train and evaluate**로 학습한다. 기본 100 epoch. **Training settings**에서 횟수와 CPU 스레드를 바꾸거나, 별도로 준비한 Python 3.9 환경을 연결하고 CUDA를 선택할 수 있다.
3. 저장 모델을 다시 불러와 전체 검증 궤적을 대조한 뒤 검수 창이 열린다. **Last results**로 같은 모델의 최근 결과를 다시 연다. 체크포인트 저장 후 검증이 중단됐다면 **Finish validation**으로 이어간다.

Mac CPU에서 학습 2,482장면과 별도 기록의 검증 533장면을 사용했다. 4초 예측의 평균 위치 오차(ADE)와 마지막 위치 오차(FDE)는 등속 1.07 / 2.54 m, 학습 후 0.51 / 1.32 m. 저장 모델의 예측 533개가 모두 일치했다. 지도와 시간별 오차 그래프에서 등속보다 오차가 커진 사례도 확인할 수 있다. [실행 기록](experiments/navsim-studio-mini-training.json)

### 스크립트로 재현

`tools/navsim_training.py`는 고정한 NAVSIM 원본 `EgoStatusMLPAgent`, feature·target builder, Lightning 모듈과 Adam·L1 손실로 학습한다. 원본 train/validation 목록에 속하는 로그만 사용하고, 같은 원본 주행의 다른 구간이 두 분할에 섞이는 경우도 거부한다. 카메라 인코더를 사용하지 않는 차량 상태 기반 기준선이다. [원본 모델](https://github.com/autonomousvision/navsim/blob/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/agents/ego_status_mlp_agent.py)

Python 3.9에서 검증한 CPU 의존성은 `tools/requirements/navsim-cpu.txt`에 고정했다. `pip install -r tools/requirements/navsim-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu`로 별도 환경에 설치한다. CUDA는 원본 NAVSIM 환경의 PyTorch 2.0.1을 사용하고 `--device cuda:0`으로 선택한다. 아래 준비 도구는 원본 OpenScene Mini 메타데이터와 nuPlan 지도 약 1.5 GB를 내려받아 SHA-256·아카이브 경로·CRC를 확인한다. 이 기준선은 카메라·LiDAR 영상이 필요하지 않다.

```sh
.venv/bin/python tools/navsim_training_data.py --cache ./navsim-downloads --output ./navsim-mini
"$navsim_python" tools/navsim_training.py --logs ./navsim-mini/navsim_logs/mini \
  --sensors ./navsim-mini/sensor_blobs/mini --maps ./navsim-mini/nuplan-maps-v1.0 \
  --epochs 100 --device cpu --output ./navsim-training
"$navsim_python" tools/navsim_training.py --logs ./navsim-mini/navsim_logs/mini \
  --sensors ./navsim-mini/sensor_blobs/mini --maps ./navsim-mini/nuplan-maps-v1.0 \
  --verify-run ./navsim-training --device cpu --output ./navsim-checkpoint-check
"$navsim_python" tools/navsim_training_review.py ./navsim-checkpoint-check --output ./navsim-training-review
./build/perception_studio vision --trajectory-review ./navsim-training-review/comparison.json
```

실제 Mini의 학습 로그 44개·2,482장면, 검증 로그 10개·533장면에서 원본 설정의 100 epoch·3,900회 갱신을 실행했다. CPU 8스레드의 학습 시간은 약 74.6초이며 데이터 준비와 평가 시간은 제외했다. 검증 ADE/FDE는 원본 등속 기준 1.07/2.54m, 학습한 EgoStatusMLP 0.51/1.33m다. `trained.ckpt`에 옵티마이저도 저장하고, 체크포인트를 다시 읽어 원본 로그에서 검증 533개 궤적 모두를 오차 없이 재현했다. 이 수치는 저장 궤적의 4초 위치 오차이며 EPDMS나 폐루프 성능으로 집계하지 않는다. 카메라 공동학습은 아래의 별도 원본 모델 실행이며 RL·VLA는 후속 범위다.

학습 전후 파라미터 해시·전체 손실·로그/지도 해시·분할 토큰·검증 예측을 저장한다. 검수 내보내기는 악화가 큰 사례와 남은 큰 오차 사례를 선택하고 원본 지도의 객체·기록 궤적·등속·모델 궤적을 함께 표시한다. 앱에서 전체 점수와 사례를 함께 보고 **Previous case / Next case**로 이동한다. 실제 카메라 영상이 없는 검수에는 카메라 전환을 표시하지 않는다. 이전의 세 모델 궤적 비교와 NAVSIM 반응형 장면 검수도 같은 창에서 연다.

## NAVSIM 원본 카메라·플래너 공동학습

같은 **Train a planner** 창에서 **Three cameras + vehicle state**를 선택한다. **Prepare NAVSIM**이 전방 영상과 공개 초기 가중치를 준비한다. 처음부터 설치하고 학습하려면 14 GB 이상의 여유 공간을 권장한다. **Training settings**에서 갱신 횟수와 배치 크기를 정한다. 기본 8회 갱신은 동작 확인용이다. 이 경로의 실제 학습 수치는 아래의 별도 실행 기록에서 가져왔다.

`tools/navsim_training_cameras.py`는 고정된 OpenScene 원본 아카이브의 크기·SHA-256을 확인하고 서로 다른 학습·검증 기록의 실제 전방 영상 4,554장을 준비한다. `--agent latent-transfuser`는 같은 고정 NAVSIM의 원본 이미지 전처리·Latent TransFuser·손실·Adam을 사용한다. 실제 LiDAR를 입력하지 않는 구성이다. 카메라 전용 모드에서 존재하지 않는 LiDAR 특징을 요구하는 원본 표시용 callback만 제외한다. [원본 모델](https://github.com/autonomousvision/navsim/tree/0a380a9063d7162ec93d0f51e9990ebac585f720/navsim/agents/transfuser)

```sh
"$navsim_python" tools/navsim_training_cameras.py --inputs ./navsim-mini \
  --cache ./navsim-camera-downloads --output ./navsim-mini-cameras
"$navsim_python" tools/navsim_training.py --agent latent-transfuser \
  --logs ./navsim-mini-cameras/navsim_logs/mini --sensors ./navsim-mini-cameras/sensor_blobs/mini \
  --maps ./navsim-mini/nuplan-maps-v1.0 --checkpoint "$latent_transfuser_checkpoint" \
  --batch-size 4 --max-steps 8 --device cpu --output ./navsim-joint-training
"$navsim_python" tools/navsim_training.py \
  --logs ./navsim-mini-cameras/navsim_logs/mini --sensors ./navsim-mini-cameras/sensor_blobs/mini \
  --maps ./navsim-mini/nuplan-maps-v1.0 --verify-run ./navsim-joint-training \
  --device cpu --output ./navsim-joint-check
"$navsim_python" tools/navsim_training_review.py ./navsim-joint-training --output ./navsim-joint-review
./build/perception_studio vision --trajectory-review ./navsim-joint-review
```

검증 실행은 원본 학습 57장면·다른 기록의 검증 51장면이며 **8회 갱신, 완료한 epoch는 0**이다. 공개 `autonomousvision/navsim_baselines`의 `ltf/ltf_seed_0.ckpt`에서 시작했고 가중치 리비전·SHA-256을 기록했다. 영상 인코더와 궤적 헤드 모두 매 갱신에서 유한한 0이 아닌 gradient를 받았고 실제 파라미터 해시가 바뀌었다. 전체 검증 ADE/FDE는 초기 **0.762/1.865m → 추가 학습 후 1.327/2.895m**로 악화됐으며 등속은 2.161/5.007m다. 성능 향상이나 완전한 원본 학습으로 집계하지 않는다. 공개 가중치의 전체 사전학습 기록과 이번 검증 기록의 중복 여부는 별도로 입증하지 않았다. 저장 모델 재실행으로 검증 51개 예측이 최대 차이 0으로 재현됐으며 기존 EgoStatusMLP의 533개 예측 재현도 유지했다. [결과와 해시](experiments/navsim-mini-joint-training.json)

학습 검수 화면은 등속·학습 전·후 점수와 같은 장면의 궤적을 비교한다. **Camera input**으로 모델에 실제 입력한 원본 crop/stitch/resize 영상을 확인한다. 갱신 후 악화된 사례를 우선 선택하며 다른 장면·카메라 전환과 640px·1280px 창을 실제 앱에서 확인했다. EPDMS·폐루프·RL·VLA와 원본 CUDA 검증은 별도 범위다.

## Waymax 폐루프 평가

**Research → Closed-loop driving → Prepare Waymax**에서 Waymax의 고정 리비전과 전용 Python 환경을 설치한다. **Traffic response → Run official example**은 원본 저장소의 예제 TFRecord를 사용한다. **Recording**에서 보유한 Waymo Open Motion TFExample 파일과 시작 위치를 선택할 수 있다. [Waymax 원본 저장소](https://github.com/waymo-research/waymax/tree/a64dfec9be8576b60d9cecc94f406d9812d4a7d0) · [비상업 연구 라이선스](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/LICENSE)

같은 자차 제동 입력에서 기록을 따르는 주변 차량과 원본 IDM으로 반응하는 주변 차량을 동일한 지도에서 10 Hz로 재생한다. 각 스텝에 자차 박스 겹침과 도로 이탈 결과를 표시하고, 같은 정책으로 제동을 주지 않은 실행과 비교해 주변 차가 얼마나 달라졌는지 계산한다. Waymax 예제 6개를 CPU에서 42스텝씩 검증했고, 기록 재생 차량의 위치 변화는 0 m였다. IDM 실행 2개에서 주변 차량 위치가 달라졌으며 최대 5.56 m였다. [원본 다중 에이전트 예제](https://waymo-research.github.io/waymax/docs/notebooks/multi_actors_demo.html)

### V-Max 폐루프 주행 정책 비교

**Closed-loop driving… → Driving policies → Prepare V-Max**에서 전용 환경을 준비한다. **Experiment**에서 비교할 정책을 고르고 **Training settings**에서 학습량과 장면 수를 정한 뒤 **Train and evaluate**를 누른다. Waymo 장면 ID로 중복을 제거하고 학습과 검증을 분리한다. **Held-out scene**에서 궤적과 중단 원인, 진행률, 승차감, V-Max 점수를 확인한다. **Step p95**는 매 장면 첫 스텝을 제외한 정책 실행과 시뮬레이터 갱신 시간의 95백분위수다. [V-Max 논문](https://arxiv.org/abs/2503.08388) · [원본 평가 방식](https://github.com/valeoai/V-Max/blob/a0c1b8e1a24817c9d741b38f8299957b1b532176/docs/6_evaluation.md)

**IDM vs PDM → Compare planners**는 학습 없이 같은 장면에서 원본 Expert·IDM·PDM을 실행한다. PDM 행은 첫 스텝에서 시작한다. **15 proposals**로 4초 후보 궤적과 최고점 경로(녹색)를 확인한다. 제동이 우선하면 해당 후보를 주황색으로 표시한다. 경로 선택에는 기록에서 추출한 도로 정보가 들어간다. 카메라와 LiDAR 원본을 쓰는 예측 실험은 **Trajectory analysis**에 있다.

나머지 정책 행을 누르면 첫 박스 겹침·도로 이탈·신호 위반 시점으로 이동한다. 이벤트가 없으면 마지막 스텝을 보여준다. **Replay incident**는 직전 최대 1초를 재생하고 첫 이벤트에서 멈춘다. 지도에는 선택한 정책의 주변 차량만 표시한다. 다른 정책의 주행이 먼저 끝나면 해당 자차의 궤적만 남긴다. 박스 겹침 판정은 V-Max 결과를 유지하고, 저장한 평면 박스로 겹친 차량 ID를 찾을 수 있을 때만 주황색으로 강조한다.

**ADE**는 초기 상태를 제외하고 세 궤적이 모두 존재하는 시간 동안 Expert와의 평면 위치 차이를 평균한 값이다. 표 위에서 비교 시간을 확인할 수 있다. **Run details**에서 학습량과 실행 환경을 확인한다.

공식 Waymax 예제의 첫 6장면에서 Expert·IDM·PDM 모두 5장면을 8초씩 완료했다. `eab2de2609a088cb`에서 각 1.7초·1.6초·1.5초에 차량 박스가 겹쳤다. 평균 V-Max 점수는 각각 0.816·0.773·0.723이었다.

학습 정책은 공식 예제에서 4장면으로 학습하고 2장면으로 검증했다. Expert는 두 장면을 8초씩 완료했다.

- **PPO checkpoints** — 192스텝, 6회 갱신. 초기·최종 PPO 모두 두 장면에서 차량 박스가 겹쳐 종료됐다.
- **Imitation vs BC + SAC** — [원본 BC-SAC 학습기](https://github.com/valeoai/V-Max/blob/a0c1b8e1a24817c9d741b38f8299957b1b532176/vmax/agents/learning/hybrid/bc_sac/bc_sac_trainer.py)로 정책당 1,280스텝, 모방학습 80회와 모방학습 40회·SAC 40회를 비교했다. 첫 에포크 체크포인트 해시가 일치했다. 첫 장면에서 각각 3.7초와 3.9초에 도로를 벗어났고, 두 번째 장면에서는 0.5초와 2.2초에 차량 박스가 겹쳤다. 두 정책 모두 완주한 장면은 없었다. 두 번째 장면에서 겹친 차량은 두 경우 모두 #1695였다. 공통 구간인 처음 0.5초의 ADE는 각각 0.30 m, 0.16 m다.

CPU 시뮬레이션에서 실행 경로를 확인한 소규모 실험이다. 장면 ID, 체크포인트 SHA-256, 원본 평가 CSV, 학습 로그와 다시 열 수 있는 `vmax-pilot.json`을 결과 폴더에 저장한다.

### STRIDE-QA 카메라 이력 비교

**Research → Spatial reasoning**에서 STRIDE-QA의 차량·대형 차량·보행자·자전거 녹화 네 구간을 가져온다. Apple Silicon에서는 고정한 Qwen3-VL 2B 4-bit MLX 체크포인트로 현재 전방 영상 한 장과 과거 1.5초를 포함한 네 장을 비교한다. 두 조건에서 같은 질문과 같은 목표 물체 마스크를 사용한 뒤, 원본 STRIDE-QA의 거리·방위 허용 오차로 채점한다. **Score responses…**에서는 외부 추론기가 만든 `responses.json`을 동일한 질문 ID에 연결한다. **Open report…**에서 입력 프레임, 정답, 모델 응답과 시간대별 점수를 확인한다. [STRIDE-QA 원본 벤치마크](https://github.com/turingmotors/STRIDE-QA-Dataset/tree/f0bcd7b5f63dd17822406ec6b943c8043445075a/benchmarks/STRIDE-QA-Bench) · [원본 평가 데이터](https://huggingface.co/datasets/turing-motors/STRIDE-QA-Bench/tree/8ac9abe8ccaadb3bf403b9db26f3a93c3fdaf681) · [사용한 MLX 가중치](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit/tree/9c4f5209e57b31f4b9dfba735de3fb983739c9cc)

실제 20개 질문의 거리·방위 32항목에서 한 장은 **2/32**, 네 장은 **3/32**가 허용 오차에 들었다. 두 조건 모두 거리와 방위를 함께 맞힌 항목은 0/16이었다. Apple Silicon에서 질문당 추론 시간 중앙값은 각각 약 1.6초, 4.5초였다. 응답마다 처리한 이미지 수와 프롬프트 토큰 수를 저장한다. 소규모 비교이며 주행 명령이나 궤적을 출력하는 모델의 평가에는 기존 VLA 궤적 검수를 사용한다.

### DriveMA 행동·궤적 검수

**Research → Driving action review → Run Waymo baseline**에서 공개 검증 주석 479건을 내려받아 등속 궤적을 채점한다. **Import DriveMA JSONL…**은 원본 추론기의 `sample_id`, `generation_turn1`, `generation_turn2`를 받아 같은 장면의 기록·등속 궤적과 겹쳐 표시한다. 5초 ADE/FDE는 기록과의 거리, Rater Feedback Score는 원본의 사람 평가를 사용한 점수다. 원본 행동 분류 규칙으로 행동 라벨과 모델 출력, 모델의 행동 설명과 생성 궤적도 각각 비교한다. [원본 평가 코드](https://github.com/Tsinghua-MARS-Lab/DriveMA/tree/de20e6c64878bc3413d26d69362c3be9b3a91533/tools/eval) · [검증 주석](https://huggingface.co/datasets/zwc2003/DriveMA_Datasets/tree/3c802648a3b0930ea4af70c12e11520094cd449e)

Linux NVIDIA 환경의 **DriveMA-2B CUDA inference**는 `images/val/`이 있는 Waymo 폴더에서 전방 좌·중·우 영상이 모두 있는 장면을 선택한다. vLLM 환경이 별도라면 `PERCEPTION_DRIVEMA_CUDA_PYTHON`에 그 환경의 Python 경로를 지정한다. **Run original DriveMA**는 지정한 체크포인트를 검증하거나 공개 2B 체크포인트를 받고, 원본 추론 스크립트의 두 응답과 각 입력 영상의 SHA-256을 저장한다. [원본 추론기](https://github.com/Tsinghua-MARS-Lab/DriveMA/blob/de20e6c64878bc3413d26d69362c3be9b3a91533/tools/infer_scripts/run_vllm_infer_mutil_turn.py) · [DriveMA-2B](https://huggingface.co/zwc2003/DriveMA-2B/tree/d5f4905d2032da943a7ae8f22d5b2b8efbe4b0f7)

### Occ3D 점유 예측 기준선

**Research → Occupancy forecast**에서 nuScenes 녹화와 검증한 Occ3D 라벨 폴더를 연결한다. 현재 ego 좌표의 격자를 그대로 복사하는 방법, 월드 좌표에 고정하는 방법, 최근 4프레임으로 미관측 셀을 보강하는 방법을 1·2·3초 뒤 실제 라벨과 비교한다. **Add measured tracks…**에서 검수 트랙을 추가하면 최근 실측 박스의 속도로 차량과 보행자 복셀을 이동하는 기준선도 비교할 수 있다. 미래 ego 자세는 정답과 같은 좌표로 채점할 때만 사용한다. [Occ3D 원본 데이터](https://github.com/Tsinghua-MARS-Lab/Occ3D) · [OccWorld 점유 예측 연구](https://arxiv.org/abs/2311.16038)

nuScenes Mini 검증 두 씬의 96개 예측에서 3초 점유 IoU는 ego 좌표 복사 **16.65%**, 월드 좌표 복사 **55.30%**, 과거 4프레임 **67.98%**였다. 트랙 속도를 적용했을 때 차량·보행자 계열 IoU는 월드 좌표 복사 대비 1초 **36.11% → 37.46%**, 3초 **21.13% → 20.71%**였다. 87개 예측에 실측 트랙 이동을 적용했다. 현재 점유 입력은 Occ3D 라벨과 관측 마스크를 사용한다. 검수 트랙의 개별 속도는 현재 이전 관측으로만 계산하며, 저장된 ID에는 사후 검수 결과가 포함될 수 있다.

같은 창에서 **Prepare Occ3D labels**로 nuScenes Mini 원본과 대조해 점유 라벨을 준비한다. **Run robustness check**는 원본 OccStress의 누락 생성, 자세 오차와 채점 함수를 사용한다. 현재·최근 두 프레임·과거 프레임에서 각각 관측을 지우거나 과거 자세를 틀어, 0.5~3초 뒤 점유 예측에 미치는 영향을 비교한다. Mini 두 씬의 16개 기준 시점에서 3초 IoU는 정상 **70.55%**, 현재 프레임 강한 누락 **47.04%**, 최근 두 프레임 강한 누락 **44.23%**였다. Occ3D 카메라 관측 마스크와 기준 시점의 격자 범위를 적용한 Mini 실험이다. [OccStress 평가 절차](https://github.com/InSAI-Lab/OccStress/blob/2cd4a954acf0ee534e27ad5ff5b54d1fc437e28d/docs/FORMAL_EVALUATION.md)

### LO-World 점유·LiDAR 예측

**Research → Occupancy forecast → Run LO-World**는 전용 CPU 환경과 원본 6프레임 체크포인트를 준비한다. 과거 4프레임과 현재의 Occ3D 점유 라벨·실제 LiDAR를 원본 인코더에 넣고, 기록된 자차 이동과 과거 속도로 만든 등속 이동을 각각 조건으로 사용한다. **Occupancy**는 미래 격자를, **LiDAR**는 같은 좌표로 맞춘 생성·실측 점군을 보여준다. 카메라 관측이 있는 공통 격자에서 점유 IoU·mIoU를 비교하고, LiDAR는 양방향 최근접점 거리 제곱의 평균 합으로 채점한다. [원본 모델](https://github.com/lzzzzzm/LO-World/tree/1221014aa69ce526d9e0684d7c1863b5a77a9a79) · [6프레임 체크포인트](https://huggingface.co/JimmyLiaoo/LO-World/tree/b247490cca2ab797c83934f933069830af16197f)

nuScenes Mini 두 씬의 기준 시점 4개에서 3초 점유 IoU는 월드 고정 **68.86%**, LO-World 기록 이동 **70.43%**, LO-World 등속 이동 **65.26%**였다. 같은 순서의 3초 LiDAR Chamfer는 **7.060, 2.081, 2.998 m²**였다. 원본 가중치 645개 텐서를 엄격히 일치시켜 읽었고, Mac에서는 MMCV의 내장 PyTorch deformable attention으로 실행했다. 이 실험에서 기록 이동 조건은 미래 자차 자세를 입력으로 받는다.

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

`python tools/navsim_evaluation.py compare reference.csv candidate.csv --output comparison.json`은 공식 단계별 점수와 토큰별 단순 평균(`mean_token_score`), 개선·악화된 토큰을 기록한다. 공식 2단계 점수는 모델의 1단계 종료 지점에 가까운 후속 장면에 더 큰 가중치를 준다. [NAVSIM 가중치 계산](https://github.com/autonomousvision/navsim/blob/main/docs/metrics.md#pseudo-closed-loop-aggregation)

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

`score --branch-details`를 사용하면 원본 채점기가 적용한 후속 장면별 가중치와 1단계 예측 궤적의 마지막 지점부터 후속 장면 시작점까지의 거리를 `branches.json`으로 저장한다. 각 장면의 기여도를 합산해 공식 종합 점수와 일치하는지 확인한다. `epdms_loss`는 같은 가중치와 1단계 점수에서 해당 후속 장면이 만점을 받았을 때 추가되는 점수다. 두 모델의 부가 파일이 있으면 `compare`가 기여도가 가장 많이 줄어든 장면과 평가 대상 모델의 감점이 가장 큰 장면을 함께 출력한다.

평가 후 점수가 크게 떨어진 장면은 같은 토큰의 카메라 영상, BEV 지도와 두 모델의 궤적을 한 장으로 비교할 수 있다. `--token`을 추가하면 특정 장면을 고른다.

```sh
"$python" tools/navsim_review.py "$OPENSCENE_DATA_ROOT" --maps "$NUPLAN_MAPS_ROOT" --stage first \
  --baseline baseline/first.jsonl --candidate learned/first.jsonl \
  --baseline-scores baseline/scores.csv --candidate-scores learned/scores.csv \
  --selection regressions --count 3 --output navsim-review
```

**Trajectory analysis → Open folder…**에서 `navsim-review` 폴더를 선택한다. 점수가 크게 떨어진 장면부터 찾아 전방 영상과 BEV 궤적을 비교하고, **Original camera**로 원본 영상을 볼 수 있다. `perception_studio vision --navsim-review navsim-review`로 바로 열 수 있다. 각 장면의 `metrics.json`에는 공식 하위 점수가 있고, 원본 주행의 기록 궤적은 `reference.json`에 저장된다.

두 모델을 `--branch-details`로 평가했다면 `navsim_review.py --stage second --selection weighted-loss`로 종합 점수 손실이 큰 장면을 고른다. 검수 창의 **Score details**에서 차로 유지, 통행 가능 영역과 승차감 점수를 비교한다. 해당 장면의 앞선 1단계 장면도 같은 폴더에 내보내면 **Open Stage 1**에서 바로 이동할 수 있다.

### NAVhard 시나리오 그룹 평가

`groups`로 공식 그룹 ID를 확인한다. `--group`을 반복하면 원본 주행 두 시점과 연결된 모든 반응형 후속 장면을 그룹 단위로 묶는다. 평가·비교와 장면 검수에는 동일한 그룹 ID를 사용한다. 점수는 로컬에서 선택한 그룹의 결과다. [NAVSIM 데이터 분할](https://github.com/autonomousvision/navsim/blob/main/docs/splits.md)

```sh
python tools/navsim_evaluation.py --split navhard_two_stage groups
group=557a287c11cc5960
dataset=/path/to/navhard/dataset
run=/path/to/navhard/las-vegas
python tools/navsim_navhard_data.py /path/to/openscene "$dataset" --group "$group" --fetch
python tools/navsim_evaluation.py --split navhard_two_stage --group "$group" \
  cache "$dataset" --output "$run/metric_cache"
python tools/navsim_evaluation.py --split navhard_two_stage --group "$group" \
  predict "$dataset" --agent latent-transfuser --checkpoint /path/to/ltf_seed_0.ckpt --output "$run/ltf"
python tools/navsim_evaluation.py --split navhard_two_stage --group "$group" \
  score "$run/ltf/first.jsonl" "$run/ltf/second.jsonl" --metric-cache "$run/metric_cache" --output "$run/ltf/scores"
```

데이터 준비에는 OpenScene `navsim_logs/test`와 nuPlan 지도 디렉터리가 필요하다. 이 두 디렉터리에 상대 심볼릭 링크를 연결하므로 컨테이너에서 실행할 때 소스와 출력의 공통 상위 디렉터리를 마운트한다. 공식 v2.2 장면 메타데이터의 SHA-256을 확인하고, 선택한 장면에서 Latent TransFuser가 쓰는 최신 전방 영상 세 장씩 저장한다. 압축 아카이브에서 뒤쪽에 위치한 장면은 앞부분까지 읽어야 한다. [OpenScene NAVSIM v2 원본](https://huggingface.co/datasets/OpenDriveLab/OpenScene/tree/a76f840b65e972bc45e56c2adced897498e9a026/navsim-v2)

## 주행 세션 품질과 재처리

**Datasets → Sources → Session quality**에서 현재 세션을 검사하거나 `frames.jsonl`을 선택한다. 씬별로 카메라·ego pose의 LiDAR 대비 시간차, 누락 영상·스캔, 보정·pose 메타데이터를 확인할 수 있다. 기본 시간차 기준은 20 ms이며, 로컬 타임스탬프의 클록이 다르면 별도로 표시한다. 같은 씬에서 LiDAR 간격이 중앙값의 세 배를 넘는 구간도 찾는다. 이상 항목의 **Scan** 또는 **Image**를 누르면 해당 스캔이나 카메라 원본을 연다.

시간차 항목의 **Overlay**에서 해당 카메라와 스캔에 점군을 겹쳐 확인. 카메라별 **Max skew** 값으로 가장 큰 시간차가 기록된 프레임을 바로 열기. **Point alignment**로 자차 움직임 보정 전후를 비교하고, **Back to quality**로 기존 검사 결과에 복귀.

**Export JSON**으로 검사가 끝난 시점의 시간차 기준값, 센서별 통계, 해당 프레임을 보고서에 저장. **Copy report path**로 저장 경로 복사.

같은 검사를 배치로 실행하면 JSON 보고서가 출력된다.

```sh
perception_studio --session-quality "$prepared" --max-skew-ms 20 > quality.json
```

nuScenes Mini 전체를 인덱싱하려면 `--scene` 대신 `--all-scenes`를 사용한다. 데이터셋 캐시의 `nuscenes-mini/prepared`에 인덱스를 저장하면 앱의 **Driving examples → nuScenes · Mini**에서 열 수 있다.

준비된 투영을 원본 nuScenes devkit의 픽셀 좌표·깊이와 비교할 수 있다. 카메라와 LiDAR를 같은 시각으로 가정했을 때의 픽셀 이동량은 양쪽 투영에 공통으로 보이는 점에서 계산한다. 이 값은 촬영 시각별 ego pose 적용의 효과를 나타내는 좌표 차이다. [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/nuscenes.py)

```sh
root="$HOME/Datasets/nuScenes"
prepared="$HOME/Datasets/nuscenes-mini-prepared"
"$python" "$data" nuscenes "$root" --version v1.0-mini --all-scenes --output "$prepared"
audit_env="$HOME/.venvs/nuscenes-audit"
python3.12 -m venv "$audit_env"
"$audit_env/bin/python" -m pip install nuscenes-devkit==1.2.0 certifi ijson
"$audit_env/bin/python" tools/nuscenes_projection_audit.py "$root" "$prepared" \
  --output ./nuscenes-mini-audit
```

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

## 트랙 단위 검수

준비된 주행에서 **Analysis → Tracks & tests → Latest saved tracks**를 열면 세션 폴더의 `tracklets.jsonl`이나 최근 검수본을 불러온다. 다른 트래커 결과는 **Open track file…**에서 선택한다. KITTI 도심과 고속도로 예제에는 CenterPoint 트랙을 연결했다.

LiDAR 평면에서 현재 박스를 살펴보고, **Join to selected ID**로 끊긴 두 ID를 일치시킨다. 같은 프레임에 각각 검출된 트랙이나 이미 승인된 박스가 충돌하는 트랙은 합칠 수 없다. **Propose gaps**는 양쪽 검출 사이의 짧은 구간을 월드 좌표에서 보간하고, 스캔별 LiDAR 좌표로 다시 변환한다. LiDAR 연속성이 끊기거나 보정된 스캔 자세가 없는 구간은 제외한다.

검출, 트래커 예측, 보간은 별도로 표시한다. **Accept box**와 **Reject box**로 검수한 뒤 **Export revision**을 누르면 `track-reviews/vN/tracks.json`을 만든다. 원본 ID 연결 관계와 판정을 보존하고, 승인한 박스만 `accepted_labels`에 넣는다.

### nuScenes 트래킹 평가와 검수

가져온 씬에서 **Scene detection… → Track at full LiDAR rate**를 켜고 실행한 뒤 **Review tracks…**를 연다. 트래커는 연속 스윕을 처리하고 검수와 평가는 카메라 키프레임에서 진행한다. ID 변경·재관측 행에서 이전과 현재 박스로 이동한다. **Keep ID**로 같은 객체의 ID를 합치고, **Propose gaps**로 누락 프레임의 보간 박스를 제안한 뒤 승인 여부를 정한다.

**Coverage → Evaluate tracking coverage**에서 nuScenes 주석의 박스 안 LiDAR 점 수와 6카메라 가시성 등급별로 트랙을 비교한다. 검출에 붙은 트랙, 예측으로 유지된 트랙, 누락을 집계하고 사례 행을 눌러 프레임의 주석과 예측을 연다. LiDAR 점이 없는 주석은 기존 평가 기준대로 별도 집계한다. [nuScenes 주석 형식](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md#sample_annotation)

**Export revision → Return to evaluation → Compare saved revision**에서 원래 검출 점수와 같은 공식 주석으로 IDF1·ID 변경·누락·오검출을 다시 계산한다. **Export approved track boxes…**로 승인한 프레임을 내보내면 Python `ReviewedSceneDataset`의 `track_targets`에서 트랙 ID·관측 근거·보간 앵커를 읽을 수 있다.

CenterPoint tiny로 nuScenes Mini 두 씬의 788스캔을 처리했다. 검증용으로 ID를 한 쌍씩 병합하고 보간 후보를 검수했을 때 `scene-0103`의 ID 변경은 14 → 13회, IDF1은 52.94 → 53.22%였다. `scene-0916`은 16 → 15회, 43.47 → 44.07%였다. 두 씬의 누락과 오검출 수는 같았다.

### Boreas 트래킹 평가

Boreas Objects 주행을 연 뒤 **Analysis → Tracks & tests → Tracking evaluation → Evaluate CenterPoint tiny**로 실행한다. 한 번 검출한 박스로 기본 설정(3프레임 확인, 0.8초 유지), 조기 확인(2프레임), 장기 예측 유지(1.5초)를 비교한다. 첫 실행에서 평가용 Python 환경에 TrackEval 1.3.0을 설치한다. 결과에서 차량·보행자의 HOTA·IDF1·ID 변경·누락·오검출을 확인하고, ID 변경 행에서 이전 또는 변경된 LiDAR 스캔을 연다. [TrackEval](https://github.com/JonathonLuiten/TrackEval) · [Boreas 데이터셋](https://doi.org/10.1177/02783649231160195)

트래커는 주행 전체를 처리하고, 평가는 원본 ID 주석이 있는 스캔에서만 수행한다. 센서로부터 차량 50m, 보행자 40m까지 평가한다. IDF1과 CLEAR ID 변경에는 방향이 있는 3D 박스 IoU 0.5를 적용하며, HOTA에는 원본 TrackEval 임계값 범위를 사용한다. 실험은 검출 점수 0.5와 LiDAR 장착 높이 1.9m를 사용했다. 이 비교는 Studio의 주행 검증 프로토콜이다.

71.9초와 58.7초 주행에서 총 632스캔을 재생하고 384스캔을 평가했다. 장기 유지 설정에서 보행자 ID 변경은 각각 118 → 69회, 57 → 35회였다. 보행자 오검출은 두 주행 모두 늘었고, 차량 HOTA는 두 주행 모두 낮아졌다.

ID 변경 행의 **Review IDs**는 변경 전후의 박스를 트랙 검수 화면에서 연다. **Keep ID**로 이전 ID에 병합한다. 같은 스캔에 두 검출이 남아 있으면 겹친 스캔을 열어 잘못된 관측을 반려한 뒤 병합할 수 있다. **Export revision**은 해당 평가 폴더에 버전별 수정본을 저장한다. 평가 화면으로 돌아가 **Compare saved revision**을 누르면 같은 정답 스캔에서 IDF1, HOTA, ID 변경, 누락, 오검출을 다시 계산한다. 반려한 박스는 평가에서 제외하고, 보간 박스는 승인한 경우에만 포함한다.

Boreas 71.9초 주행에서 9번과 18번 스캔의 차량을 검토해 #151을 #42에 병합했다. 차량 ID 변경은 26 → 25회, IDF1은 73.97 → 74.01%였다. 검출 수·누락·오검출은 같았다.

## 움직이는 객체를 제외한 점군

KITTI Raw, nuScenes, Boreas Objects 세션에서 **Map → Odometry & reports → Static map and objects**로 열거나, Boreas 트래킹 평가에서 수정본을 저장한 뒤 **Static map…**을 누른다. 저장한 수정본이나 원본 트랙을 연다. 현재 씬에 있는 트래커 프로필이 여러 개일 때만 목록에서 선택한다. 여러 시각에서 움직임이 확인된 검출 박스의 내부 점을 제외한다. 반려한 박스·트래커 예측·보간 박스는 제거에 사용하지 않는다. **Approved detections only**를 켜면 삭제할 박스를 승인한 검출로 한정한다.

**Original**과 **Filtered**는 같은 스캔 시각의 기준 자세와 같은 복셀 크기로 만든 지도다. **Open filtered session**에서 필터링한 녹화를 열어 다른 매핑 알고리즘을 실행할 수 있다. Boreas 71.9초 주행에서 348스캔을 같은 자세로 누적했고, 346스캔에서 2,202,060점을 제외했다. 공개 차량·보행자 박스로 움직임을 분류할 수 있었던 192스캔에서 이동 박스 내부 점의 80.75%가 제거됐고, 정지 박스 내부 점의 99.80%가 남았다.

**Map and filter settings**에서 정지·이동 판정 속도와 제거 박스 여유를 조절한다. 기본 설정은 0.30 m/s·1.00 m/s·0 m이며, 실제 값은 결과 보고서에 저장한다. 새 필터 결과 폴더를 옮겨도 원본 데이터와 연결해 앱에서 스캔·지도·주석 평가를 열 수 있다. 별도로 실행하는 검출기의 `scans.tsv`는 생성 위치의 절대 경로를 저장한다.

nuScenes 검출 결과의 **Review tracks... → Static map and objects…**에서 트랙을 불러오거나 검출 실행 폴더의 `track-review/tracklets.jsonl`을 직접 고를 수 있다. 원본 트랙에서 객체 누적을 끈 경우 **Map and filter settings → Use measured nuScenes sweeps for motion**을 지원한다. 확인된 실측 스윕에서 속도를 계산하고 선택한 키프레임의 박스만 필터링한다. 저장한 수정본을 불러오면 검수 상태를 기존 방식으로 처리한다. 실측 스윕을 쓴 결과에는 지원 스윕 수와 입력을 식별할 수 있는 해시를 저장한다.

```sh
"$python" tools/session_runs.py tracks "$prepared" "$run/tracks.tsv" \
  --align-scan-time --output tracklets.jsonl
"$python" tools/static_scene.py "$prepared" tracklets.jsonl --output /tmp/static-drive
"$app" lidar --compare-static-maps /tmp/static-drive --voxel 0.4
"$app" lidar --session /tmp/static-drive --session-scene
```

`motion.jsonl`에서 관측마다 추정 속도와 상태를 확인한다. 현재 스캔 자세와 LiDAR 박스 중심으로 월드 좌표를 계산한다. 둘 중 하나가 없는 관측은 제외하고 결과 화면에 개수를 표시한다. 출력 세션의 프레임 ID, 영상, 보정과 시각으로 원본과 지도 결과를 비교할 수 있다.

### 원본 DUFOMap 정적 지도 평가

**Map → Odometry & reports → Static map benchmark**에서 KITTI 00·05, Argoverse 2, 반실내, KTH 캠퍼스, 실내 복층 예제를 선택한다. 공식 아카이브의 체크섬을 확인한 뒤 풀며, 직접 준비한 KTH 형식의 월드 좌표 PCD 폴더도 연다. **Prepare DUFOMap**은 Docker에서 고정 리비전의 원본 DUFOMap과 KTH 평가기를 빌드하고, **Run DUFOMap**은 등록된 전체 스캔을 처리한다. 정답 파일이 있으면 정적 점 보존율과 동적 점 제거율을 계산한다. 같은 지도 좌표에서 잘못 지운 정적 점과 남은 동적 점을 각각 검수할 수 있다. [DUFOMap 원본](https://github.com/KTH-RPL/dufomap/tree/9e239ddd5995136e14f5212f33382a6ebc59e518) · [KTH 데이터와 평가](https://kth-rpl.github.io/DynamicMap_Benchmark/evaluation/) · [공식 데이터 다운로드](https://zenodo.org/records/10886629)

KITTI 00 예제의 141개 스캔에서 정적 지도 15,987,036점을 생성했다. KTH의 5cm 평가 기준으로 정적 점 보존율은 **97.96%**, 동적 점 제거율은 **98.72%**, 두 값의 기하평균은 **98.34%**였다. 정답 17,362,230점의 판정을 별도 최근접 검색으로 대조했고 차이는 0건이었다. `dynamic-map.json`에서 스캔 수, 설정·지도·정답 해시와 실행 이미지 ID를 확인할 수 있다.

### 가려진 배경 복원 검증

**Map → Odometry & reports → Static map benchmark → Boreas revisit**에서 같은 도로를 서로 다른 날짜에 촬영한 주행 비교. 처음에는 **Install Boreas revisit**, 이후 **Recover from**에서 복원할 주행을 고르고 **Check against** 실행. 표의 행을 눌러 같은 위치에서 방식 전환. 주황은 시야를 가린 점, 초록은 다른 날짜에 확인된 후보, 빨강은 빈 공간과의 충돌, 하늘색은 복원하지 못한 기준 복셀.

- **입력** · 2020년 11월 275스캔, 2021년 7월 250스캔. 공통 ENU 위치와 개별 레이저 발사 시각으로 움직임 보정. 13번째부터 20스캔 간격으로 평가. 기준 시점 직전 10스캔으로만 후보 생성. Ray checked는 두 스캔 이상에서 관측한 복셀 중 과거 두 스캔 이상에서 빈 공간으로 관측된 곳을 제외.
- **검증** · 다른 날짜의 가장 가까운 위치에서 진행 방향으로 2·4·6·8·10 m 이동한 시점 5개 사용. 첫 반사점보다 65 cm 이상 뒤에 있고 40 m 이내인 표면 중 두 스캔 이상에서 같은 16 cm 복셀을 관측한 곳을 기준으로 설정. 현재 스캔에서 이미 보이는 곳을 빼고 25 cm 이내 복원 여부 집계. 중첩 구간 부족으로 11월 마지막 표본 1건 제외.
- **해석** · [25개 구간의 결과](experiments/boreas-background.json)는 시점별 관측의 합계. 도로 변화, 차량 이동, 계절 차이와 위치 오차도 충돌에 영향. 움직이는 물체의 정답 라벨이 없어 정적 배경의 절대 정확도는 판단할 수 없음.

| 복원 → 검증 | 방법 | 복원 / 기준 복셀 | 빈 공간 충돌 / 추가 후보 |
| --- | --- | ---: | ---: |
| 11월 → 7월 | 전체 누적 | 33,270 / 112,458 | 13,953 / 341,317 |
| 11월 → 7월 | 반복 관측 | 24,086 / 112,458 | 3,432 / 158,200 |
| 11월 → 7월 | Ray checked | 22,415 / 112,458 | 2,433 / 147,288 |
| 7월 → 11월 | 전체 누적 | 93,858 / 237,374 | 36,026 / 383,608 |
| 7월 → 11월 | 반복 관측 | 65,362 / 237,374 | 17,846 / 192,574 |
| 7월 → 11월 | Ray checked | 63,903 / 237,374 | 15,719 / 182,888 |

**Static map benchmark… → Check background recovery**에서 움직이는 물체 뒤의 배경을 비교한다. KTH 정답으로 현재 스캔의 가림 영역을 정하고 과거 10개 스캔으로만 후보를 만든다. 이후 5개 스캔에서 드러난 배경 중 현재 스캔에 없던 지점을 기준으로 25cm 이내 복원 여부를 판정한다. 표에서 방법을 바꾸면 같은 위치에서 결과를 볼 수 있다. **All scans in table**을 끄면 선택한 스캔만 집계한다.

| KITTI 00 예제 8개 구간 | 복원한 기준 복셀 / 2,593 | 확인된 후보 | 빈 공간과 충돌한 후보 | 미확인 후보 |
| --- | ---: | ---: | ---: | ---: |
| 과거 전체 누적 | 2,005 | 2,562 | 598 | 1,607 |
| 2개 이상 스캔에서 관측 | 1,422 | 1,430 | 64 | 609 |
| DUFOMap | 2,001 | 2,553 | 516 | 1,573 |

한 기준 복셀에 여러 후보가 대응할 수 있다. 확인되지 않은 후보 중 이후 두 스캔 이상에서 광선이 해당 위치를 45cm 넘게 통과하면 빈 공간과 충돌한 것으로 집계한다. **Missed**는 복원하지 못한 기준 복셀이다. `background.json`과 함께 방법별 전체 후보를 `*-additions.pcd`로 저장한다.

### 검수 트랙의 객체 점군 누적

**Map → Odometry & reports → Static map and objects**에서 원본 `tracklets.jsonl` 또는 검수본 `tracks.json`을 열고 **Build object clouds and review gaps → Build map and objects**를 선택한다. 원본을 쓰면 별도 작업 사본을 생성한다. 기존 검수본과 승인 상태는 그대로 유지된다. 복셀 크기·박스 여백은 **Map and filter settings**에서 조절한다.

- **Object clouds**에서 객체와 관측을 고른 뒤 단일 스캔과 누적 형상을 비교한다. **Review this gap**을 누르면 해당 관측으로 이동한다.
- **Review gaps**에서 예측·보간 박스와 점이 없는 관측을 연속 구간으로 확인한다. **Before and after**는 직전과 직후에 모두 실측이 있는 구간만 표시한다. 같은 시계 기준 50 ms 이내의 보정된 카메라 영상이 있으면 박스와 라이다 반사점 표본을 겹쳐 표시한다. 영상 클릭으로 확대, **Overlay**로 표시 전환, **Open source scan**으로 원본 확인.
- **Maps**에서 같은 자세와 복셀 크기로 만든 원본·동적 점 제거 지도를 비교한다. **Open saved result…**에서 이전 결과의 `summary.json`을 다시 연다.

주황색은 박스 앞, 녹색은 내부, 파란색은 뒤의 반사점이다. 경계 10 cm 이내는 별도 집계한다. 분류 가능한 반사점이 5개 이상이고 한 위치의 비율이 80% 이상이면 그 위치를 표시한다. 회색 점군은 다른 관측에서 누적한 형상이다. 앞쪽 반사점이 많으면 가림 후보로 검토한다. 박스 위치 오류도 같은 양상을 보일 수 있다. [관측 모델](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/hornung13auro.pdf#page=4) · [nuScenes 두 씬 검증 결과](experiments/nuscenes-gap-review.json)

**추적 누락 구간 복원** · Review gaps에서 직전·직후 스캔에 모두 실측이 있는 구간을 선택.

- **Reconstruct** — 앞뒤 객체 점군을 객체 좌표계에서 합치고, 실측 시각에 따라 월드 좌표의 중심과 회전을 보간. 원본 파일과 승인 상태 유지. **Original pose**로 같은 점군을 기존 박스 위치에 놓고 카메라 투영과 3D 결과 비교.
- **Verify with Mini** — 복원과 함께 [nuScenes Mini의 객체별 주석](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/panoptic/generate_panoptic_labels.py) 약 2.1 MB를 받아 해시 확인. 앞뒤 박스에서 같은 클래스의 단일 객체가 각각 3점 이상이면서 과반인 경우만 ID 판정. **ID changed**로 서로 다른 객체를 연결한 후보 확인.
- **ID verified** — 해당 객체에 속한 실측점과 복원 점군의 대응 확인. 가운데 영상에서 녹색 점은 선택한 자세의 복원 점군과 20 cm 이내, 붉은 점은 20 cm 초과. **Original pose**를 전환해 카메라와 점군에서 같은 위치를 비교한다. 영상에는 해당 영역에 들어온 표본을 표시하고 3D 점수는 해당 객체의 실측점 전체로 계산한다.
- **Lower coverage**로 대응점이 줄어든 사례 이동. 기존 검증 결과는 **Refresh verification**으로 점별 대응을 다시 계산한다. **Reconstruction**을 끄면 기존 반사점 검수로 복귀.

[Mini 검수본 두 장면](experiments/nuscenes-gap-reconstruction.json)의 39개 구간, 객체별 44프레임 중 36건을 채점. ID 불일치 2건, 근거 부족 4건, 해당 객체의 실측점이 없는 2건은 제외. 대응점은 475/808개에서 565/808개로 증가. 19건 개선, 14건 동일, 3건 악화. 이 수치는 관측된 표면에 대한 위치 일치도이며, 완전히 가려진 면의 정확도는 알 수 없다. 결과는 객체 폴더의 `reconstruction/runs`에 저장.

**Seen in 2+ scans**는 다른 관측의 반사점이 복셀 길이 두 배 안에 있는 형상만 표시한다. **Held-out scan check**는 마지막 실측 스캔을 두 템플릿에서 빼고, 그 스캔의 복셀을 전체 누적과 반복 관측 형상에 각각 대조한다. nuScenes Mini 두 씬의 94개 비교 가능한 트랙에서 6cm 안에 들어온 시험 복셀은 전체 누적 2,607/7,797, 반복 관측 829/7,797이었다. 반복 관측 조건이 형상의 범위를 크게 줄인 사례다.

nuScenes 결과의 **Annotation check → Evaluate official boxes**에서 같은 스캔의 원본과 필터 결과를 공식 객체 박스에 대조한다. 가져오기 정보에서 데이터셋을 찾거나 **Choose nuScenes folder…**로 원본을 선택한다. 움직임 속성이 있는 박스의 제거율, 정차·주차·정지 속성이 있는 박스의 보존율, 전체 점 중 두 평가 집단의 비율을 표시한다. 겹치는 박스, 속성을 판단할 수 없는 박스, 박스 밖의 점은 분모에서 제외한다. **Object-level results**는 단독 박스 안에 측정점이 있는 객체마다 같은 비중을 주며, 제거된 점이 없는 이동 객체 수도 보여준다. `annotation-audit/run-N/result/`에 보고서, 촬영별 `frames.csv`, 객체·움직임 속성별 `instances.csv`를 저장한다. 표의 스캔 번호를 선택하면 해당 필터 스캔으로 이동한다.

**Browse saved audit...**에서 같은 원본 스캔과 공식 주석으로 평가한 `report.json`을 열면 현재 A와 저장 B의 이동점 제거율·정지점 보존율·참조 밖 제거점 수를 나란히 확인한다. 두 보고서에 같은 방식의 객체별 집계가 있으면 평균도 표시한다.

**Missed moving objects**는 점이 전부 남거나 일부 남은 이동 객체를 구분해 남은 점이 많은 순으로 각각 최대 10개를 보여준다. 객체마다 점이 가장 많이 남은 스캔을 골라 **Original**과 **Filtered**로 같은 프레임을 연다. 스캔 뷰어는 nuScenes 원본과 필터 결과를 모두 점당 5필드 형식으로 읽는다. 이전 보고서는 공식 박스 평가를 다시 실행하면 이 목록이 생긴다.

### 차량별 자세 정합과 검증

**Static map and objects… → Object clouds → Vehicle alignment**에서 실측 스캔이 세 장 이상인 승용차·트럭·버스를 선택한다. 표에서 방법을 바꾸면 같은 시점에서 마지막 스캔과 맞는 점과 어긋난 점을 확인할 수 있다. 마지막 스캔은 정합 기준 선택과 보정 계산에서 제외한다. 사용자가 승인한 박스와 원본 트랙은 그대로 유지한다.

- **Original poses** — 앞선 스캔별 복셀 중심을 원래 객체 좌표에서 누적한다. 방법 간 점 수를 맞추기 위해 전체 점군을 다시 복셀화하지 않는다.
- **PCL ICP** — 앞선 스캔 중 점이 가장 많은 관측에 정합한다. 후보마다 점의 20%를 별도로 남겨 개선 여부를 검사한다. 이동 20cm·회전 7°를 넘거나 관측이 부족하면 원래 자세를 유지한다.
- **Stationary axis / Stationary pose** — 1초 이상에 걸친 앞선 관측 5개 이상에서 월드 중심과 방향이 일관될 때만 표시한다. 방향만 맞추거나 중심까지 중앙값으로 맞춘다. 원래 차량의 앞뒤 방향은 유지한다.

**Annotation check → Evaluate official boxes**에서 보정 전후의 3D 중심·방향·차체 축 오차를 공식 nuScenes 주석과 대조한다. 원래 박스의 XY 중심 2m 이내에 같은 종류의 참조 객체가 하나만 있고 기준 스캔과 같은 인스턴스일 때 채점한다. 중복 배정은 제외한다. **Copy vehicle report path**로 변환 행렬, 보정 제외 사유, 관측별 오차를 담은 `vehicle-alignment.json` 경로를 복사한다.

| nuScenes Mini 검증 두 장면 | 원래 자세 | PCL ICP | 방향만 조정 | 중심·방향 조정 |
| --- | ---: | ---: | ---: | ---: |
| 전체 차량 78개 트랙, 6cm 안에 일치한 복셀 / 7,657 | 2,539 | 2,511 | — | — |
| 정차 조건을 만족한 16개 트랙, 일치한 복셀 / 3,329 | 1,389 | 1,403 | 1,401 | 955 |
| 정차 차량 관측 122건, 평균 중심 오차 | 21.41cm | — | 21.41cm | 22.52cm |
| 같은 122건, 평균 차체 축 오차 | 2.56° | — | 1.85° | 1.85° |

ICP가 보정을 제안한 202건 중 공식 박스와 대응한 194건의 평균 중심 오차는 19.66cm에서 19.73cm로 늘었다. 별도 스캔의 점과 잘 맞아도 공식 박스 오차가 커질 수 있어 결과는 검수용으로 제공한다. [장면별 평가 결과](experiments/vehicle-alignment-mini-val.json)

[별도 주행 scene-0655](experiments/vehicle-alignment-0655.json) · 기존 두 검증 장면과 겹치지 않는 Mini 학습 분할의 한 장면. CenterPoint tiny, 점수 0.35로 396스캔을 추적하고 41개 키프레임에서 객체 점군을 생성했다. 공식 박스와 대응한 보정안은 모두 정차 상태였다. 주행 중인 차량으로 일반화할 수 없다.

| 정차 조건을 만족한 21개 트랙 | 원본 | PCL ICP | 방향 보정 | 중심·방향 보정 |
| --- | ---: | ---: | ---: | ---: |
| 마지막 실측과 6 cm 내 대응 / 425복셀 | 88 | 79 | 90 | 76 |

- 방향 보정과 중심·방향 보정은 각각 149건 중 143건 채점. 평균 축 오차는 2.34° → 1.89°. 중심까지 보정한 경우 평균 중심 오차는 31.73 → 31.37 cm.
- 전체 57개 트랙의 형상 대응은 원본 276/1,580개, ICP 213/1,580개. ICP의 자세 보정 118건 중 99건 채점. 평균 중심 오차 29.54 → 29.48 cm, 축 오차 1.16° → 1.96°. 앞뒤가 뒤집힌 경우가 두 조건 모두 27건이므로 축 오차와 진행 방향 오차를 구분해야 한다.

#### 차량 라벨 검수

1. **Review frame corrections**에서 보정 방법과 프레임을 고른다. 다른 차량으로 이동해도 선택이 유지된다. 각 프레임에는 한 방법만 적용할 수 있다. 미검수 실측 박스 중 마지막 실측 프레임과 보간 기준 프레임을 제외한다.
2. **Save draft → Review saved corrections**로 원래 박스(주황)와 제안 박스(초록)를 위와 옆에서 대조한다. 두 화면은 원래 박스 좌표계로 표시한다. **Browse drafts…**에서 같은 결과 폴더의 검수 초안을 다시 열 수 있다. 원본 녹화와 점군 파일이 필요하다.
3. **Accept correction**은 보정한 박스를 승인하고 **Keep original**은 기존 박스와 미검수 상태를 유지한다. 모든 결정을 마친 뒤 **Export revision**을 누른다. 초안과 검수 결과는 각각 결과 폴더의 `alignment-reviews/vN/tracks.json`에 새 버전으로 저장된다. `vehicle_alignment.summary`에 방법별 승인·유지 건수와 승인한 박스의 총 이동량·회전량을 기록한다. 이 값은 검수 비용이나 정확도 개선을 직접 측정한 수치가 아니다.

선택을 재현할 때는 `perception_studio --draft-vehicle-alignment RESULT PICKS.json`을 실행한다. 입력은 `scene`, `profile`, `track_id`, `frame`, `method` 문자열을 담은 JSON 객체 배열이다. 방법은 `icp`, `oriented`, `stationary` 중 하나다. 앱에서 원본 점군으로 보정값을 재계산한다. 출력된 초안은 `perception_studio vision --vehicle-draft FILE`로 연다.

#### 차량 라벨 검수 시간과 수정량 비교

**Datasets → Sources → Driving examples → Vehicle pose comparison**에서 앱이 관리하는 최근 초안을 연다. 이 메뉴는 저장된 초안이 있을 때 표시된다. 직접 고르려면 **Object clouds → Vehicle alignment → Browse drafts… → Compare effort**. 새로 만든 초안은 **Save draft** 직후 같은 버튼으로 시작할 수 있다.

1. **Start frame**으로 시작. 원본과 자동 보정안 중 하나만 표시된다. 위·옆에서 점군을 확인하고 아래 숫자를 드래그해 전후·좌우·높이와 방향을 조정한다. **Flip heading**은 앞뒤 반전, **Reset pose**는 해당 시도의 시작 자세 복구.
2. **Done**으로 확정하거나 근거가 부족하면 **Skip**. 같은 프레임이 두 번 나오며 두 번째에는 다른 자세에서 시작한다. 순서를 섞고 보정 방법별로 원본과 보정안이 먼저 나오는 횟수 차이를 1건 이내로 제한한다.
3. **Save comparison**으로 초안 아래 `studies/vN/effort.json` 저장. 원래 트랙 및 승인본은 유지된다. 결과에는 시작·종료 박스, 점군과 초안의 해시, 각 시도의 시간과 수정 건수, 방법별 집계가 포함된다.

**Camera**를 켜면 위에서 본 점군 옆에 같은 차량의 카메라 영상이 표시된다. 영상의 큰 원은 박스 전면 중앙을 가리킨다. 사진을 클릭하면 표시를 숨기거나 다시 켤 수 있다. **Flip heading**으로 앞뒤를 바꾸기 전 실제 차량의 전조등·후미등과 비교한다.

- LiDAR와 동일한 시간 기준, 시각 차이 ±50 ms 이내, 보정 정보가 있는 카메라만 사용. 여러 방향에 걸친 차량은 전면 중앙이 화면 안에 투영되는 카메라를 우선하고, 그중 화면 내 박스 면적이 가장 큰 영상을 표시한다. 다른 방향도 직접 선택할 수 있다. 전면 위치가 화면 밖이면 **Front outside view** 표시. 마우스를 올리면 시각 차이가 표시된다.
- 두 조건은 최초 검출 박스에서 같은 화면 범위를 정한다. 검수 중에는 현재 박스만 표시하며 공식 박스는 채점 후에만 확인할 수 있다. 움직이는 차량의 촬영 시차는 남아 있을 수 있다.
- **LiDAR overlay**로 초록 박스와 같은 방향의 LiDAR 점을 영상에 표시. 각 점을 향한 카메라 시선이 회전된 박스를 통과하는 깊이 구간을 계산한다. 파란색 **Box depth**는 해당 구간 안쪽과 앞뒤 15 cm 이내, 빨간색 **Nearer**는 구간보다 15 cm 넘게 가까운 점이다. 화면에 보이는 점만 센다. 지면과 시각 차이, 박스 오차로도 빨간 점이 생길 수 있다. [원본 스캔 대조 결과](experiments/vehicle-returns-0655.json)
- **Frames with camera**는 영상이 실제 표시된 검수 횟수다. 각 시도의 `camera_channels`에 열어 본 카메라, `overlay_channels`에 점군을 켠 카메라를 기록한다. 영상 로딩과 텍스처 업로드, 점군 투영 계산 시간은 검수 시간에서 제외한다.

한쪽이라도 건너뛴 경우 두 시도를 모두 집계에서 제외한다. **Edited boxes**는 최종 위치나 방향 조정값이 남은 건수, **Edits**는 수치 조정 완료·반전·초기화 횟수다. **Active time**은 클릭 후 점군이 준비된 시점부터 측정한다. 일시정지, 창 포커스 이탈, 30초 무입력, 2초를 넘는 화면 갱신 공백에서 자동 측정이 중단된다. 입력이 멈춘 뒤 최초 30초까지는 포함한다. 시간과 수정량 비교에는 같은 장면을 기억하는 효과가 남을 수 있다. 실제 단축 여부는 사람의 검수 결과로 판단한다.

#### 검수 후 차량 자세 채점

1. **Save comparison → Check final poses**로 공식 nuScenes 박스와 대조. 이전 검수본은 같은 초안의 첫 화면에서 **Open saved comparison...**으로 `studies/vN/effort.json` 선택. 원본 데이터 경로가 바뀌면 **Choose nuScenes folder...** 사용.
2. **All methods**에서 ICP·방향·중심과 방향 중 하나를 선택해 시작 조건별 평균 중심 오차(cm), 축과 진행 방향 오차(도), 150°를 넘는 방향 오류 건수 확인. **Effort on scored pairs**는 채점 가능한 쌍의 수정 횟수와 시간만 집계.
3. **Inspect scored vehicles**에서 공식 박스(주황)와 검수 박스(초록)를 점군에 겹쳐 확인. **Original start / Proposed start**로 시작 조건 변경, **Before review**로 검수 전후 전환. 선택한 조건에서 진행 방향 오차가 150°를 넘는 다른 차량이 있으면 **Next reversed heading**으로 이동.

검수 종료 후 원본 스캔 해시와 보정값을 재확인하고, 최초 검출 박스와 같은 클래스의 공식 박스가 수평 2 m 내 하나뿐인 경우만 매칭. 다른 트랙과 중복되거나 기준 프레임과 다른 차량에 연결되면 제외. 한쪽만 건너뛴 쌍과 대응을 확인할 수 없는 쌍은 구분해 표시. 결과는 `studies/vN/quality/<실행 ID>/result/report.json`에 별도 저장.

[scene-0655 채점 검증](experiments/vehicle-study-quality-0655.json) · 3개 방법의 제안 416건에서 공식 대응 385건 확인. 원본과 보정안 각각의 수정 전후 박스 1,540개를 원시 주석·차량 위치·센서 외부 파라미터에서 독립적으로 계산한 값과 대조. 각 방법에 동일한 관측이 포함될 수 있음. 수정 없이 저장한 자동 테스트로, 사람의 작업 시간이나 보정 효과를 측정한 실험은 별도 진행 필요.

### 원저자 Mapping 연구

준비한 주행의 [재방문 후보 찾기](#재방문-후보-찾기)는 InLiER를 사용한다. Linux x86-64와 Python 3.12에서는 지원하는 녹화에 따라 KISS-Matcher와 MapClosures도 선택할 수 있다. 두 도구는 설치 시 공식 휠의 SHA-256을 확인한다.

- **KISS-Matcher**는 ICRA 2025 원저자의 v1.0.2 배포본을 쓰고 두 스캔을 0.3 m 기본 설정으로 정합한다. 뷰어는 원본 알고리즘의 유효 여부와 inlier 수, 데이터셋 기준 자세 오차를 각각 표시한다. [공식 배포본](https://pypi.org/project/kiss-matcher/1.0.2/) · [고정 소스](https://github.com/MIT-SPARK/KISS-Matcher/tree/e3440b63340af7414ebd0fdde04e40f02ff4e7d2)
- **MapClosures**는 IJRR 2026 원저자의 v2.2.0, 내부 KISS-ICP와 기본 재방문 설정을 사용한다. `kitti-odometry` 기록에는 원본 KITTI 스캔 전처리를 적용한다. KITTI 07 전체를 실행해 6개 지역 지도와 1건의 재방문 후보를 얻었다. 공식 기록 자세는 재방문 추정 뒤 오차를 계산하는 데 쓴다. [논문](https://www.ipb.uni-bonn.de/pdfs/gupta2026ijrr.pdf) · [공식 릴리스](https://github.com/PRBonn/MapClosures/releases/tag/v2.2.0)

```bash
python tools/lidar_research_workflow.py prepare --method kiss-matcher --cache ./research-models
python tools/lidar_research_workflow.py run --method kiss-matcher --cache ./research-models \
  --recording /path/to/prepared/frames.jsonl --scene SCENE \
  --anchor-frame ANCHOR_TOKEN --query-frame QUERY_TOKEN --output alignment
./build/perception_studio lidar --loop-review alignment/report.json
```

검수 전 Mini 기준선에서 scene-0103의 이동 박스 점 제거율은 26.52%, 정지 박스 점 보존율은 100.00%, 참조 박스 적용 비율은 5.64%였다. scene-0916은 각각 47.81%, 99.75%, 7.92%였다. 이 비율의 범위는 공식 박스와 움직임 속성이 적용된 점이다. 박스 밖 제거점 133,564개와 139,895개는 정확도를 판단할 참조가 없어 보고서에 별도 개수로 남긴다.

같은 트랙에서 이동 기준을 0.65 m/s로 바꾸면 scene-0103의 이동 박스 점 제거율은 31.60%, 객체별 평균은 20.89%로 올랐다. scene-0916은 기존과 동일했다. 박스 여유를 0.10 m로 바꾼 경우 추가 제거점 중 공식 박스 밖의 비율은 두 씬에서 각각 97.24%와 92.15%였다.


각 실측 반사점을 박스 중심과 회전으로 객체 좌표계에 옮긴다. 예측·보간 구간과 반려한 박스는 이력으로 남기고 점군에는 추가하지 않는다. **Approved detections only**를 켜면 승인한 실측 박스만 사용한다. 같은 스캔의 두 대상 박스에 걸친 점은 양쪽 객체에서 제외한다. Box inset은 박스 경계의 혼입을 줄이는 기하학적 여유다. 박스 안에 들어온 지면·다른 물체까지 의미적으로 구분하는 필터는 별도로 평가해야 한다.

nuScenes에서 자동 검출된 미검수 `car`, `bus`, `truck` 박스가 스캔 시각의 자차 원점을 수평면에서 포함하면 객체 누적에서 제외한다. `ego_vehicle` 상태와 제외 건수를 결과에 남기며, 수동 승인 및 공식 주석은 기존대로 처리한다. 같은 시각의 차량 자세가 있는 프레임에서만 이 판정을 적용한다.

**Static map and objects → Build object clouds and review gaps → Map and filter settings → Remove road points from object crops**를 켜면 LiDAR Studio의 LineFit으로 지면을 추정한다. 미검수 차량 박스의 바닥에서 15cm 이내인 지면 판정점만 객체 누적에서 뺀다. 마스크와 원본 스캔의 점 순서를 맞추고, 판정이 불명확한 점과 해당 관측을 비워 버릴 제거는 보류한다. 관측별 제외 건수와 사용한 마스크의 해시를 `objects/index.json`에 기록한다. CLI에서는 아래 객체 누적 명령에 `--object-ground-runner "$app"`을 추가한다. [LineFit 원본 구현](https://github.com/lorenwel/linefit_ground_segmentation)

결과의 objects/index.json에는 씬·트랙·원본 ID, 정수 나노초·클럭, 관측/예측/보간·검수 상태, 실제 사용한 박스·pose, 스캔 SHA-256과 원본 점 인덱스, 복셀·inset 설정이 남는다. objects/tracks.json과 objects/source-frames.jsonl은 실행에 사용한 입력 사본이다. 모델 실행 요약이 원본 tracklets 옆에서 확인되면 함께 저장한다. 단일 관측과 누적 PCD는 동일한 객체 좌표계의 XYZI 점군이다.

~~~sh
"$python" tools/static_scene.py "$prepared" tracks.json --scene scene-0103 \
  --profile studio --object-voxel 0.03 --object-inset 0.05 --output ./object-result
"$app" lidar --compare-static-maps ./object-result --voxel 0.4
"$app" vision --object-clouds ./object-result
~~~

사람의 검수가 없는 기준선은 관측 상태를 `unreviewed`로 저장한다. nuScenes Mini 객체 점군은 공식 Panoptic 주석과 대조해 복셀화 전 원본 점의 클래스 일치율을 계산할 수 있다. 예를 들어 차량 트랙에서는 `car`로 분류된 점이 일치로 집계된다. 주석이 비어 있거나 범위를 벗어난 점은 분모에서 제외하며, 센서를 탑재한 차량의 점(`vehicle.ego`)은 기본 분모에 포함하고 별도로 집계한다. 이 지표는 클래스 일치율이다. [nuScenes Panoptic 주석 형식](https://www.nuscenes.org/tutorials/nuscenes_lidarseg_panoptic_tutorial.html)

~~~sh
curl -fLO https://www.nuscenes.org/data/nuScenes-panoptic-v1.0-mini.tar.gz
"$python" tools/object_cloud_purity.py ./object-result \
  --panoptic-archive ./nuScenes-panoptic-v1.0-mini.tar.gz \
  --output ./object-result/objects/point-purity.json
"$app" vision --object-clouds ./object-result
~~~

도구는 공식 압축 파일과 기록에 사용한 스캔의 SHA-256을 확인한다. 별도로 저장한 `point-purity.json`에는 씬·클래스·트랙별 통계가 들어간다. Vision의 **Open → Import → Enter path**에 저장한 결과 폴더, `summary.json`, 또는 `objects/index.json` 경로를 넣으면 결과가 열린다. **Object clouds**의 **Object** 목록에서 트랙 ID나 객체 클래스로 찾고, **Track scan**에서 관측을 고른다. 순도에 마우스를 올리면 가장 많이 섞인 공식 클래스와 해당 점 수를 볼 수 있다.

## LiDAR 오도메트리 정량 평가

기준 자세가 있는 녹화를 열고 **Map → Odometry & reports → Evaluate trajectories → Run odometry** 선택. ICP·GICP·NDT·KISS-ICP 중 비교할 방식과 RPE 거리를 고른 뒤 **Run comparison**. 같은 스캔에서 계산한 APE·RPE, 방식별 지도, 오차가 큰 프레임의 LiDAR·카메라 확인. 저장해 둔 CSV는 **Saved trajectories**에서 추가. 첫 사용 시 필요하면 앱이 evo 평가기를 설치. [Argoverse 2 주행 실측](experiments/argoverse2-sensor-replay.json)

**Datasets → Sources → ParkOcc garage odometry**에서 실내 주차장 LiDAR 스캔 128개를 내려받고 ICP·GICP·NDT를 비교. 원본 데이터의 864–991번 스캔을 약 19.16초 구간 그대로 사용하며 공개 자세는 평가에만 사용. 표에서 같은 스캔의 위치 APE, 같은 5m 구간의 이동·회전 RPE, 지도 생성·내보내기 시간을 확인. **Open LiDAR scans…**에서 원본을 열고 **Inspect largest position errors**에서 방식별 최대 오차 스캔으로 이동. [실측 결과](experiments/parkocc-surround-alignment.json)

**Open loop review…**에서 후보의 두 스캔을 겹쳐 보고 **Approve** 또는 **Reject**를 선택한다. **Export revision**은 원본 후보와 판정, 승인한 제약을 버전별로 저장한다. 같은 메뉴에서 저장한 `loops.json`을 열어 이어서 검토할 수 있다.

**Pose graph → Add trajectory…**에서 각 매핑 구간의 `trajectory.csv`를 고르고 **Optimize poses**를 실행한다. 정확한 스캔 타임스탬프로 입력을 연결하고, 구간 내부 오도메트리와 승인한 루프 제약을 사용한다. 초기 배치와 최적화 궤적을 각각 `initial.csv`와 `optimized.csv`로 내보낸다. 독립 기준 자세가 있으면 화면과 `summary.json`에 두 결과의 위치 APE를 함께 표시한다. [SciPy sparse least squares](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)

기존 그래프를 이어서 볼 때는 같은 승인본 `loops.json`을 연 뒤 **Open graph result…**에서 `summary.json`을 고른다. 저장한 궤적으로 지도 재구성, 제약별 영향 확인, 상대 오차 평가를 다시 실행할 수 있다.

**Constraint impact**에서 승인한 후보를 하나씩 제외하고 재최적화한다. 제외한 제약의 이동·회전 잔차, 전체 궤적의 최대 위치 변화, 독립 기준이 있을 때 APE RMSE 변화량을 `impact.json`에 저장한다. 후보 번호를 누르면 두 스캔의 겹침으로 돌아가 판정을 다시 확인할 수 있다. 후보를 빼면 주행 구간이 분리되는 경우 표에 따로 표시한다. 재현 명령은 `python tools/pose_graph_impact.py GRAPH --output DIR`이며, `--candidate N`으로 원본 검수의 후보 번호를 지정할 수 있다.

**Relative trajectory error → Evaluate 5 m RPE**에서 각 주행의 이동·회전 RMSE를 비교한다. 두 궤적은 독립 기준 주행에서 고른 같은 스캔 쌍을 사용한다. 기준 pose 누락과 오도메트리 구간 경계에서 쌍을 나눈다. Studio의 Python 환경에 `evo==1.38.3`을 설치하면 앱에서 실행할 수 있다. `python tools/pose_graph_rpe.py GRAPH --output DIR`도 같은 `relative-errors.json`과 evo 원본 결과를 저장한다. [evo 평가 지표](https://github.com/MichaelGrupp/evo/wiki/Metrics)

**GNSS position fusion**에서 시각·좌표계·안테나 오프셋·축별 불확실성이 있는 위치 관측을 연결한다. GNSS 시각의 자세를 같은 오도메트리 구간에서 보간하며, 안테나 오프셋을 적용한 위치로 제약을 계산한다. **Outage (s)**는 각 주행 중앙에서 GNSS 관측을 가리는 길이다. 배치 최적화에는 단절 앞뒤의 관측이 들어간다. 결과는 공통 좌표에서 전체 RMSE, 단절 구간 RMSE, 시작에서 끝까지의 상대 위치 오차를 저장한다.

**Update 3D maps**에서 같은 원본 스캔과 복셀 크기로 초기 배치 지도와 최적화 지도를 얻는다. **Update 3D maps after optimization**을 선택하면 새 최적화가 성공한 뒤 지도를 자동으로 갱신한다. 처리 큐는 동일한 입력의 완성본을 재사용하고, 바뀐 입력에는 두 PCD와 당시 그래프를 담은 `comparison.json`을 새 버전으로 저장한다. 비교 창에서 같은 카메라 각도와 확대 배율로 전환한다. 작업공간 메뉴의 **Map → Odometry & reports → Open saved loop maps**에서 각 버전의 `comparison.json`을 열면 원본 스캔 없이 지도와 저장된 궤적을 다시 볼 수 있다. 명령행으로는 `python tools/loop_map_queue.py --graph GRAPH --queue QUEUE --runner EXECUTABLE --voxel 0.4`를 사용한다.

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

준비된 세션에서 **Map → Odometry & reports → Evaluate trajectories**를 열고 Mapping에서 내보낸 `trajectory.csv`를 하나 이상 추가한다. **Evaluate**를 누르면 같은 스캔의 APE, 이동 RPE, 회전 RPE와 성공 프레임 수가 한 표에 표시된다. 지정한 거리에 해당하는 스캔 쌍이 없어도 APE는 확인할 수 있다. **Largest position errors**에서 해당 LiDAR 스캔이나 연결된 카메라 영상으로 이동한다. **Open report…**는 저장한 `summary.json`을 열고, 각 방식의 `*-frames.csv`에는 프레임별 정합 상태, 점군 중첩률, inlier RMSE, 처리 시간, 위치 오차가 남는다.

## 재방문 후보 찾기

**Datasets → Sources → Driving examples → KITTI Odometry…**에서 [공식 KITTI Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) 00–10 중 한 구간을 골라 **Download → Open recording**. Velodyne 스캔과 기준 자세를 함께 설치. 카메라 기준 궤적은 보정행렬로 LiDAR 좌표계에 변환. **Resume download**는 중단 지점에서 재개하고 **Verify files**는 손상되거나 누락된 스캔만 다시 받는다. 연속 재방문 예제는 06번, 1,101스캔, 114초, 약 2.15 GB.

1. 시각이 기록된 KITTI Odometry, KITTI Raw, nuScenes 또는 Boreas Objects 주행을 열고 **Map → Odometry & reports → Align scans and find revisits**를 고른다. **Align scans or find revisits…**가 보이면 **Find revisits → Method → InLiER**를 선택한다.
2. 처음에는 **Install InLiER**로 [원본 v1.2.1](https://github.com/LTU-RAI/InLiER/tree/v1.2.1)을 전용 환경에 설치한다. Git, C++ 빌드 도구와 초기화된 `modules/inlier`가 필요하다. **Search recording**은 현재 씬의 GICP 궤적을 계산하고 원본 스캔에서 재방문 후보를 찾는다. 기록된 기준 자세는 검색 후 검증에만 사용한다.
3. **Best per scan**은 같은 시점의 후보 중 점수가 가장 높은 한 쌍을 보여 준다. **Aligned**를 끄면 정합 전 두 스캔을 센서 원점에서 비교할 수 있다. **Next mismatch**로 기준 자세와 다른 쌍을 확인하고 **Approve** 또는 **Reject**로 판정한다.
4. **Export revision**으로 저장한다. 같은 녹화에서 **Resume review**로 이어서 검토하거나 **Open last search**로 최근 검색을 연다. 등록 스캔 간격이 중앙값의 5배를 넘는 곳은 경고하고 궤적을 **Pose graph**에 자동 입력하지 않는다.

**Scan input → Compare 1 and 3 scans** 또는 **Compare 1 and 5 scans**를 선택하면 같은 GICP 궤적에서 단일 스캔과 누적 스캔을 비교한다. 원본 InLiER의 `build_submap`이 현재 스캔 좌표계로 직전 스캔을 정합한다. 미래 스캔은 사용하지 않는다. 기록 공백에서 누적을 다시 시작하며, 제외 시간보다 오래된 스캔도 누적하지 않는다. 결과 창의 판정 대상은 누적 검색 후보이고 화면에는 후보의 기준 시점과 재방문 시점 두 스캔이 표시된다.

[실측 비교](experiments/inlier-causal-submaps.json)에서 KITTI 주거지 346스캔의 재방문 86시점 중 단일 스캔 4개, 최대 3장 누적 11개, 최대 5장 누적 9개가 일치했다. 검색 시간은 각각 11.0초, 28.1초, 44.6초였다. 고속도로 540스캔 중 비교할 수 있는 249시점에서 단일·3장 누적 모두 후보가 없었다. 두 구간에 한정한 결과다.

**Search details → Missed revisits**에서 누락된 재방문을 확인한다. 각 시점에 실제 재방문에 해당하는 과거 스캔 중 가장 멀리 통과한 단계만 센다. 주거지 3장 누적의 누락 75개 중 50개는 검증 대상에 들지 못했고 14개는 기하 검증에 실패했다. 나머지 11개는 최소 점수 미달이었다.

**Inspect revisits**에서 시야 중첩률, 방향 차이, GICP 상대 자세 오차를 함께 검수. 기준 자세로 겹친 두 원본 스캔에서 0.5 m 복셀과 0.75 m 이웃 반경으로 양방향 대응 비율 계산. 기록 공백을 건너는 쌍은 GICP 오차를 표시하지 않는다. **Similar views**는 중첩률 80% 이상, 방향 차이 15° 이내인 누락만 표시. 필터는 서로 겹칠 수 있다.

**Search settings → Matching**에서 기본 설정, **Sparse heights**(공동 높이 행 최소 3 → 1), **Sparse + nearby bins**(추가로 검증 시 인접 한 칸 허용) 선택. 원본 InLiER 설정만 변경. [같은 GICP 궤적과 3장 누적 비교](experiments/inlier-overlap.json)에서 기본값과 마지막 설정은 각각 주거지 발췌 구간 11 → 30/86시점, 별도 연속 주행 06번 215 → 271/275시점. 06번에서 재방문이 아닌 537시점의 후보는 두 설정 모두 0건. 단일 스캔에서는 두 설정 모두 1건.

**Search details**의 재방문은 30초보다 오래된 위치에서 12m 이내로 돌아오고 중간에 현재 위치에서 24m 넘게 벗어난 경우다. 짧은 녹화에서는 제외 시간을 녹화 길이의 60%로 줄인다. 정합 오차 2m·5° 이내의 후보가 하나라도 있는 시점을 한 번만 센다.

[실제 녹화 3개 검증 결과](experiments/inlier-revisit-search.json)에서 KITTI 주거지 발췌 구간은 재방문 86시점 중 4시점만 일치했다. 두 공백 중 긴 쪽은 39.6초였다. 최소 점수를 0.35에서 0.15로 낮추면 불일치 두 쌍만 늘었다. KITTI 고속도로의 비교 가능한 249시점은 후보가 없었다. Boreas의 근접 후보 1,543쌍은 중간 이탈을 확인하지 못해 재방문으로 세지 않았다.

### 기존 궤적으로 직접 실행

```sh
git submodule update --init modules/inlier
python3 -m venv .venv-inlier
.venv-inlier/bin/python -m pip install cmake==3.29.6 scikit-build-core pybind11
PATH="$PWD/.venv-inlier/bin:$PATH" .venv-inlier/bin/python -m pip install \
  --no-build-isolation --config-settings cmake.define.CMAKE_DISABLE_FIND_PACKAGE_nanoflann=TRUE \
  ./modules/inlier tqdm matplotlib scipy

"$python" tools/loop_closures.py "$prepared" \
  --trajectory /tmp/odometry-maps/Mapping-GICP-1/trajectory.csv \
  --inlier .venv-inlier/bin/inlier --threshold .35 --output /tmp/loop-closures
```

한 녹화에서 최근 구간을 제외할 때는 `--exclusion-seconds`를 사용한다. 별도 녹화를 기준으로 검색하려면 `--prior-recording`과 `--prior-trajectory`를 함께 지정한다. PCD 입력에는 InLiER 환경의 Open3D가 필요하다. `closures.jsonl`은 후보 검토와 정합에 사용할 수 있다.

스캔 시각의 기준 pose가 있는 녹화에서는 `"$python" tools/loop_validation.py /tmp/loop-closures/closures.jsonl --output loop-review.json`으로 후보를 점검한다. 두 위치의 기준 거리와 6DoF 변환의 이동·회전 오차를 저장한다. 서로 다른 녹화에 같은 `reference_world_frame`이 지정되어 있으면 세션 사이의 루프도 검증하고, 전체 궤적을 한 번에 정렬한 **Combined reference APE**를 함께 계산한다.

**Map → Odometry & reports → Loop review**로 `loop-review.json`을 열면 기준 스캔과 변환된 재방문 스캔을 한 화면에 겹쳐 볼 수 있다. 색상별 스캔을 켜고 끄면서 주변 구조를 비교한다.

### Boreas 재방문 구간

2020-11-26과 2021-07-27에 수집한 220m 중첩 구간을 공통 ENU 기준으로 준비한다. 원본 6채널 스캔은 캐시에 보관하며, 앱의 준비된 세션과 InLiER에는 변환한 XYZI를 사용한다. [공식 Boreas 데이터 형식](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md)

```sh
"$python" tools/boreas_multisession.py --cache ./boreas-raw --output ./boreas-revisit
"$app" lidar --session ./boreas-revisit/reference --session-scene
"$app" lidar --session ./boreas-revisit/revisit --session-scene
```

**Datasets → Sources → Driving examples → Install Boreas revisit · LiDAR + IMU**에서 두 주행을 받을 수 있다. 설치 후 같은 메뉴에서 주행을 골라 **Open LiDAR scene → Mapping**으로 열면 GICP와 RKO-LIO를 비교할 수 있다. RKO-LIO는 원본 IMU와 점별 촬영 시각, 센서 보정을 사용한다. ROS 없이 재생하며, 스캔 끝에서 추정한 자세는 Boreas 기준 시각인 스캔 중앙으로 보간한다. [Boreas 센서 데이터](https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md) · [RKO-LIO](https://prbonn.github.io/rko_lio/)

```sh
"$python" tools/boreas_imu.py ./boreas-revisit --cache ./boreas-raw --install
"$app" lidar --map-session ./boreas-revisit/reference --output ./boreas-odometry \
  --method GICP --method RKO-LIO
```

두 주행에서 RKO-LIO는 525스캔 중 523개 자세를 산출했다. 첫 스캔에는 중앙 자세를 보간할 앞선 추정이 없다. 두 방법이 공통으로 추정한 스캔에서 공개 POSPac 궤적과 강체 정렬 후 위치 RMSE는 11월 1.44m → 9.2cm, 7월 1.44m → 8.8cm였다. 같은 5m 구간의 이동 RMSE는 13.3 → 11.2cm와 12.7 → 9.8cm, 회전 RMSE는 0.072 → 0.108°와 0.085 → 0.101°였다. 공개 기준 궤적에는 동일 계열 Applanix IMU 정보가 포함된다.

RKO-LIO 궤적 두 개에 승인한 루프 14개를 연결하면 공통 정렬 기준 위치 RMSE가 37.5cm → 11.4cm로 줄었다. 같은 궤적에 GNSS 위치를 추가한 8초 단절 시험에서는 단절 시작–끝 이동 오차가 13.4 → 28.5cm, 14.9 → 39.2cm로 늘었다.

Boreas 원시 POS LV 로그의 Trimble GSOF 수신기 위치로 두 주행의 GNSS를 연결할 수 있다. 원시와 공개 휠 펄스를 일치시켜 녹화별 시각을 맞추고, 설치 설정의 안테나 오프셋을 LiDAR 좌표로 변환한다. 평가는 공개 POSPac 후처리 궤적과 비교한다. 후처리에는 같은 GNSS 센서의 정보가 포함된다. [POS LV 로그 형식](https://www.cds.caltech.edu/~murray/dgc05/upload/2/21/Applanix_Docs_PortInterface.pdf) · [Trimble GSOF 형식](https://receiverhelp.trimble.com/oem-gnss/gsof-messages-overview.html)

```sh
"$python" -m pip install pymap3d==3.2.0
"$python" tools/boreas_gnss.py ./boreas-revisit --cache ./boreas-raw --output ./gnss-receiver.json
"$python" tools/pose_graph_gnss.py GRAPH --positions ./gnss-receiver.json --outage-seconds 8 --output FUSED_GRAPH
```

MIT 라이선스. 원본 [Vision Studio](https://github.com/YooJuno/vision_studio)와 [LiDAR Studio](https://github.com/YooJuno/lidar_studio)는 커밋을 고정한 서브모듈로 가져온다. 모델과 데이터는 각 제공자의 조건을 따른다.

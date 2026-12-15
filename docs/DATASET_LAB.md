# 데이터셋 기반 3D 기술 실험

실행 위치는 Vision의 **3D Machine Vision → Dataset lab**이다. 저장된 공개 데이터셋의 RGB-D·카메라 보정·객체 주석을 사용한다. 실제 센서나 로봇에 연결하지 않는다.

**Local examples → Fixed poses · XYZ-IBD**에서 시작한다. 장면·기준 센서·촬영을 고르고, 부품 하나 또는 전체 장면을 선택한 뒤 **Run study**를 누른다. 같은 장면의 내려받은 촬영과 센서를 함께 읽는다. 데이터셋의 world-to-camera 외부 보정이 필요하며, 없는 데이터는 사유를 표시한다. 기본 최대 6개 시점을 사용하고 설정에서 변경한다.

## 원저자 모델 재현

- **Fast-FoundationStereo**는 Dataset lab에서 모델을 설치한 뒤 NVIDIA의 **Run author demo** 또는 Vision Studio의 보정된 `stereo.json`을 선택해 실행한다. CVPR 2026 코드와 연구 체크포인트 `23-36-37`을 사용한다. 원본 `pytorch1` 경로에서 반복 8회, 최대 시차 192 px를 사용하며 CPU 추론은 FP32다. 좌우 영상과 시차, 왼쪽 카메라 기준 미터 깊이와 색상 점군을 저장한다. 저자 예제와 KITTI Raw 0005 촬영으로 확인했다. [논문과 예제](https://nvlabs.github.io/Fast-FoundationStereo/) · [고정 소스](https://github.com/NVlabs/Fast-FoundationStereo/tree/476f4249561f7c79ca707326954f9255643412a6)
- **ETH3D 평가**는 위 모델과 동일 설정을 쓴다. **Download ETH3D sample → Evaluate ETH3D sample**에서 공식 훈련 쌍 `delivery_area_1l`을 열어 원본 시차 격자와 비가림 마스크에 점수를 낸다. 전체 유효 픽셀과 비가림 픽셀의 오차를 각각 표시한다. 훈련 자료 두 아카이브 29 MB와 libarchive의 7-Zip 읽기 지원이 필요하다. Linux에서 확인했다. [공식 훈련 자료와 라이선스](https://www.eth3d.net/datasets) · [시차 평가 기준](https://www.eth3d.net/low_res_two_view?metric=bad-1-0)
- **MapAnything**은 3DV 2026 원저자의 v1.1.3, Apache 가중치와 `MapAnything.infer`를 사용한다. 2–8개 영상과 보정 카메라를 입력한다. 센서로 측정한 깊이는 같은 시점의 예측 깊이 채점에 쓰며, 시점별 깊이·신뢰도·점군을 저장한다. XYZ-IBD의 RealSense 4시점에서 실행했다. [원저자 저장소](https://github.com/facebookresearch/map-anything/tree/v1.1.3) · [고정 가중치](https://huggingface.co/facebook/map-anything-apache/tree/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a)

## 데이터셋 실험

| 작업 | 계산과 결과 |
| --- | --- |
| Robust multi-view registration | 여러 시점을 함께 푸는 강건 point-to-plane ICP와 점 거리 정규화. 첫 카메라 고정, Huber loss, 반복 대응점 갱신. 초기 대응점을 고정한 전후 잔차와 카메라 변화를 따로 기록한다. 기본 20 mm·5°를 넘기는 카메라 보정 제안은 채택하지 않는다. |
| Multi-view bundle adjustment | SIFT/ORB 상호 매칭 또는 SuperPoint·LightGlue, epipolar·시차·깊이 검사와 삼각측량으로 트랙을 만든다. 카메라 자세와 3D 랜드마크를 함께 최적화하며 첫 카메라와 측정 깊이가 좌표계·미터 스케일을 고정한다. 매 다섯 번째 트랙은 추정에서 제외해 재투영 오차를 검사한다. |
| TSDF surface reconstruction | 정합된 깊이와 카메라 궤적으로 projective TSDF를 적분한다. 관측된 이웃 voxel 사이의 zero crossing만 추출하고 미관측 공간은 채우지 않는다. `surface.ply`는 표면 점군, `tsdf.npz`는 거리장·관측 횟수·원점·voxel 크기다. 8개 꼭짓점이 전부 관측된 셀에서 marching tetrahedra로 `surface-mesh.ply`를 만들며, 면 방향은 양의 TSDF 방향으로 정렬한다. 미관측 경계를 벽으로 막지 않고, 40만 면 한도에 걸리면 미완성 메쉬 대신 사유를 남긴다. |
| TSDF held-out depth | 피팅 촬영으로만 TSDF 메쉬를 복원한다. 평가 카메라에서 가장 가까운 삼각형의 깊이를 구해 기준 깊이와 비교한다. 유효 깊이 비율과 5 mm 이내 비율은 평가 마스크의 전체 유효 기준 픽셀을 분모로 사용한다. RMSE는 예측이 있는 픽셀에서 계산한다. |
| RGB-D sensor calibration | SIFT/ORB 또는 SuperPoint·LightGlue 매칭과 측정 깊이로 PnP·RGB-D 보정을 계산한다. 여러 공통 촬영을 매칭 전에 나누고 누락된 평가 촬영도 기록한다. 공통 촬영이 하나일 때는 대응점을 분리한다. |
| NeRF / Gaussian Splatting export | Nerfstudio `transforms.json`과 COLMAP/3DGS 입력을 만든다. RGB·깊이·마스크·카메라·좌표 단위와 파일 해시를 보존한다. 학습·평가 촬영 ID를 센서 전체에서 분리하고 학습용 초기 점군에도 평가 깊이를 넣지 않는다. |
| Evaluate rendered views | 내보낸 평가 촬영에 대한 RGB PSNR·SSIM, 선택적으로 깊이 MAE·RMSE를 계산한다. 누락·실패도 전체 집계에 포함하고 입력 해시가 바뀌면 해당 촬영을 채점하지 않는다. RGB와 선택적 깊이 상태를 분리해 깊이 오류가 정상 RGB 채점까지 지우지 않게 한다. |
| Render depth baseline | 학습 촬영의 측정 깊이·색상 점군만으로 CPU point splatting과 z-buffer 가림 처리를 수행한다. 평가 촬영에서 RGB·미터 깊이를 생성하고 같은 렌더 평가기로 채점한다. NeRF·3DGS 학습 결과가 아닌 기하 기준선이다. |
| NeRF CPU training | 공개 NeRF-pytorch 구현의 MLP·positional encoding·view direction·volume renderer를 사용해 작은 네트워크를 실제 학습한다. RGB 또는 RGB+학습 깊이 모드를 선택하고, 학습에서 제외한 촬영을 렌더해 채점한다. 가중치·설정·코드 버전과 원래 미터 좌표로 돌아가는 변환을 저장한다. |
| Gaussian Splatting CPU | 학습 촬영의 측정 깊이점으로 작은 모델을 초기화한다. RGB 손실로 Gaussian의 중심 위치·축별 크기·불투명도·색을 피팅한다. 평가 촬영의 RGB·깊이·불투명도와 미터 좌표 가중치를 저장한다. |
| Compare saved renders | 같은 평가 촬영과 픽셀 좌표계를 사용한 두 결과를 비교한다. 학습 센서나 초기점이 달라도 기준 영상·깊이·마스크·카메라가 모두 같으면 비교한다. 깊이 RMSE는 공통 유효 픽셀에서 계산하고 유효 비율은 각 결과에 표시한다. |
| NeRF density surface | 저장한 모델의 위치별 밀도를 조회해 선택한 등밀도 표면을 미터 좌표의 PLY로 추출한다. 모델이 채운 미관측 공간도 포함할 수 있으며 측정 TSDF·SDF와 구분한다. |

센서 보정과 bundle adjustment의 **Image features**에서 SIFT·ORB·SuperPoint + LightGlue를 고른다. 학습 기반 매칭은 **Downloads → SuperPoint + LightGlue CPU**에서 원본 코드·가중치와 격리된 PyTorch 환경을 준비한다. [원본 LightGlue](https://github.com/cvg/LightGlue)의 revision `5a650c444718caffc2669dc0094cde908f42dd73`과 세 파일의 SHA256을 고정한다. 추론 중에는 네트워크 다운로드 없이 검증한 로컬 가중치만 읽는다. 특징점은 원래 영상의 pixel grid로 되돌리고 마스크를 적용한다. 보고서는 모델 revision·가중치 해시·CPU 실행 시간도 보존한다. CLI 옵션은 `feature_method: "sift" | "orb" | "lightglue"`이며 필요하면 `matcher_directory`로 설치 경로를 지정한다.

보정·bundle adjustment 보고서의 **Match pair**에서 대응점 영상을 고른다. 추정용은 녹색, held-out은 주황색, 재투영 한도 밖은 빨간색이다. 보정의 **Depth (mm)**는 평가용 대응점의 3D 거리 중앙값이다. 기본 영상 재투영 5 px 이내인 점이 절반 이상이어야 하며, 목표 깊이가 있는 평가점이 4개 이상이면 3D 중앙값도 20 mm 이하여야 한다. 기준 자세의 위치·각도 오차는 이 검사와 별도로 보인다. 깊이 표본이 부족하면 미터 검사 완료로 표시하지 않는다. `calibration_depth_sigma_m`, `calibration_depth_limit_m`, `metric_refinement`으로 깊이 가중치·검사 기준·추가 최적화를 설정한다. 평가용 깊이는 추정에 쓰지 않는다.

**Capture checks**에서 촬영별 추정·평가 대응점 수를 확인한다. 지정한 평가 촬영마다 유효 대응점이 4개 이상이어야 한다. 부족하면 추정 결과를 진단용으로 저장해도 보정 검사를 통과하지 않는다. CLI에서 촬영을 지정할 때는 `calibration_fit_capture_ids`와 `calibration_holdout_capture_ids`에 서로 겹치지 않는 ID 목록을 함께 넣는다. 추정에는 피팅 촬영의 데이터만 전달한다. 전체 장면에서는 데이터셋 외부 보정이 결과 채점과 미리보기에 쓰이며, 부품을 선택한 경우에는 동일 부품의 주석 마스크를 찾는 데에도 쓰인다.

NeRF는 입력 내보내기 후 **NeRF CPU training → Train NeRF on CPU**에서 소형 모델을 학습할 수 있다. **Downloads → NeRF and Gaussian CPU runtime**이 고정된 NeRF-pytorch 소스와 격리된 PyTorch CPU 환경을 준비한다. 이 공개 PyTorch 구현으로 기본 4층·폭 64, 위치 주파수 6개·방향 주파수 4개, 광선당 32개 표본, 배치 256개 광선의 소형 네트워크를 Adam으로 500단계 학습한다. [NeRF-pytorch 소스](https://github.com/yenchenlin/nerf-pytorch/tree/63a5a630c9abd62b0f21c08703d0ac2ea7d4b9dd)

**Gaussian Splatting → Train small Gaussian model**은 같은 PyTorch 환경에서 Studio의 소형 CPU 모델을 학습한다. 기본 Gaussian 192개와 200단계이며, 초기 중심은 학습용 깊이 점군에서 표본을 뽑는다. 학습 신호는 RGB다. 미터 좌표의 축별 크기를 영상에 투영하고, 카메라 깊이 순서대로 색·불투명도를 합성한다. 중심 이동과 크기 변화에는 한도를 두며 학습 중 개수는 고정한다. 원본 3DGS의 CUDA 학습은 별도 환경에서 실행한다.

학습 결과의 **Gaussian centers**는 초기 중심과 피팅한 중심을 표시한다. `gaussian-weights.npz`에 중심·크기·불투명도·RGB를 저장한다. 평가 깊이는 누적 불투명도 0.5 이상인 픽셀의 가중 평균 camera-z다. 렌더 영역은 평가 마스크를 둘러싼 직사각형이며, 그 안에서 예측의 모양을 마스크로 자르지 않는다. **Saved model… → Re-render saved Gaussian model**은 가중치와 학습·평가 촬영을 확인하고 optimizer 업데이트 0회로 렌더한다. 입력 폴더를 옮겼다면 같은 `neural-manifest.json`을 선택한다. **Compare with saved render…**에서 같은 내보내기의 NeRF와 비교할 수 있다.

NeRF의 학습 범위와 중심·스케일은 학습 촬영의 측정 깊이 점군에서만 구한다. **Training signal → RGB only**는 주석으로 지정한 부품과 검은 배경의 RGB 손실을 사용한다. 이 모드에는 깊이 손실이 없어 렌더 깊이의 정확도가 보장되지는 않는다. **RGB + training depth**는 학습 깊이의 camera-z Huber loss(기본 가중치 0.1·스케일 10 mm)와 opacity 손실(0.05)을 더한다. 밀도는 softplus를 사용하고, 배경 광선은 앞쪽 관측 깊이보다 3 mm 가까운 위치까지만 빈 공간으로 학습해 가려진 부품을 지우지 않는다. 학습 박스보다 앞에서 가려지는 배경 광선과 깊이 없는 배경의 손실은 제외한다. RGB-D 모드는 밀도 활성화·opacity·가림 처리도 함께 달라지므로 결과 차이를 깊이 손실 하나의 효과로 해석하지 않는다. 두 모드 모두 평가 RGB·깊이는 추정 손실에 포함하지 않는다.

평가 마스크의 외곽과 여백으로 직사각형 광선 영역을 정하고, 마스크의 구멍이나 외곽 모양으로 예측을 잘라내지 않는다. 현재 CPU 예제는 최대 16개 시점, 평가 시점당 30만 광선이며 부품을 선택하는 사용을 대상으로 한다. 유한한 학습 영역 밖은 빈 공간이므로 마지막 표본의 밀도를 0으로 두고 원본 적분기의 무한 마지막 구간이 박스 끝을 불투명 표면으로 만들지 않게 한다. 균일 밀도에서 opacity가 `1-exp(-밀도×구간길이)`와 같은지 별도로 검사한다.

`nerf-checkpoint.pt`·`nerf-model.json`과 렌더를 결과 폴더에 저장한다. **Saved model… → Re-render saved NeRF**는 가중치를 다시 불러와 optimizer를 갱신하지 않고 같은 평가 촬영을 그린다. 가중치 SHA256, 카메라 파일, 학습 입력, 좌표 범위와 설정을 확인한다. 모델 깊이는 opacity 0.5 이상에서의 조건부 camera-z이며 원래 미터 단위로 복원한다. 보고서에는 고정된 학습용 광선의 전후 MSE와 독립된 촬영의 PSNR·SSIM·깊이 오차를 따로 기록한다. `*-opacity.png`와 직사각형 안의 opacity/가시 주석 IoU도 저장한다. 이 IoU는 다른 물체의 가림을 모델링하지 않는 영역 진단값이다. 카메라 파일 해시가 없는 이전 내보내기는 새로 준비한다.

**Saved model… → Extract density surface**는 카메라 렌더 대신 저장 네트워크의 위치별 밀도를 조회한다. 기본 **Density 100/m**는 10 mm 구간의 optical thickness 1에 해당하는 등밀도 임계값이며, 형상에 맞는 정답 임계값이라는 뜻은 아니다. **Grid resolution**은 가장 긴 축의 표본 수로 기본 64·최대 96이다. 축별 격자 간격을 보존하고 학습 당시 정규화 길이의 밀도를 `1/m`로 변환한다. 광선의 마지막 표본을 비우는 처리는 격자 조회에는 적용하지 않는다. `density-grid.npz`에 밀도·원점·축별 미터 간격, `nerf-isosurface.ply`에 삼각형을 저장한다. 화면에서는 표면 꼭짓점을 표시한다. 상자 경계는 닫지 않고 접한 꼭짓점 수를 표시하며, 임계값을 통과하는 셀이 없으면 빈 결과라고 알린다. 추출 결과에는 가중치도 포함하므로 내보낸 폴더만으로 임계값을 바꿔 재추출할 수 있다. 원본 데이터셋이나 평가값은 추출에 필요하지 않다. 같은 격자 해상도에서 임계값만 바꾸면 저장 밀도의 SHA256을 확인하고 모델 환경 없이 격자를 재사용한다. 해상도를 바꾸면 모델 환경에서 다시 조회한다. 결과를 열 때 임계값·해상도 입력도 해당 결과에 맞춰진다. 네트워크 밀도는 거리장이 아니며 미관측 형상을 만들어낼 수 있다.

렌더 보고서의 **Display → Depth**는 기준·예측 깊이를 같은 미터 색상 범위로 보여주고 오차를 0–50 mm로 표시한다. 기준 깊이가 있지만 예측이 없는 픽셀은 자홍색이다. **Compare with saved render…**는 최근 결과를 **Same export**와 **Other fitting exports**로 보여주며 동일 출력은 묶는다. 목록의 다른 내보내기 후보를 선택하거나 **Browse saved reports…**로 보고서를 열면 양쪽 내보내기 해시와 평가 촬영 ID, 카메라, RGB·깊이·마스크를 검사한다. 각 결과의 파일 번호는 해당 내보내기에 맞춰 읽는다.

비교 화면은 현재 결과를 A, 선택한 결과를 B로 표시한다. 깊이 RMSE는 기준과 두 예측이 모두 유효한 픽셀에서 계산한다. RGB와 깊이의 채점 수는 별도다. 유효 예측이 없으면 깊이 비율은 0, 기준 깊이가 없으면 비율과 오차는 미계산으로 표시한다. 해시가 없는 이전 깊이 결과는 비교에 사용한 파일의 해시를 새로 기록한다.

추가 예제는 **Downloads → XYZ-IBD · four calibrated captures**다. 같은 정적 장면의 0·12·25·37번 촬영과 세 센서를 준비한다. 전체를 쓰려면 내보내기 **Maximum views**를 12로 설정한다. **Selected sensor only**를 켜면 선택한 센서의 여러 촬영만 사용해 센서별 RGB 외관 차이를 분리해서 살필 수 있다. 보정 작업은 두 센서 이상이 필요하므로 이 필터를 사용하지 않는다.

신경 렌더 입력을 만들 때 **Study settings → Evaluation sensor**에서 별도 센서를 선택할 수 있다. 해당 센서는 평가 촬영에만 들어가며, 학습 영상·COLMAP 카메라·초기 깊이 점군은 피팅 센서와 피팅 촬영에서 만들어진다. **Fit selected sensor only**를 켜면 현재 **View** 센서로만 학습한다. 부품 주석을 쓴 경우 선택한 피팅 촬영에서 동일 부품 대응을 시작한다. CLI의 `neural_evaluation_sensor`가 평가 센서이고 `neural_fit_sensors`는 선택적 피팅 센서 목록이다.

외부 모델의 평가 영상 폴더는 **Evaluate rendered views…**로 연다. RGB는 내보낸 파일명과 같은 `000000.png` 형식으로, 깊이는 `000000-depth.npy`의 H×W 실수 배열과 미터 단위를 사용한다. 정확히 같은 RGB의 PSNR은 JSON 무한대 대신 `exact_rgb_match: true`, `psnr_db: null`로 저장한다.

Nerfstudio 카메라는 OpenGL 축으로 변환하고 pixel-centre ray를 위해 내부 보정의 cx/cy에 0.5를 더한다. 원본 3DGS가 사용하는 중심 주점 가정에 맞춰 COLMAP용 `gs_images`는 영상을 보정하고 주점을 영상 중심으로 옮긴다. 원래 OpenCV world-to-camera는 유지하며 변환 homography와 변경한 내부 보정을 기록한다. 새 내보내기의 워프는 원본 3DGS 래스터처럼 첫 픽셀 중심을 0으로 두고 주점을 ((W−1)/2, (H−1)/2)에 맞춘다. COLMAP 카메라 텍스트는 첫 픽셀 중심이 0.5인 규약에 따라 (W/2, H/2)를 기록한다. 이전 내보내기의 채점에는 당시 기록된 homography를 사용한다. `sparse/0`은 학습 촬영만 포함하고 `heldout-images.txt`·`heldout-cameras.txt`는 별도로 저장한다. 초기 점군은 학습 촬영에서 관측한 깊이다. **Render grid**에서 Dataset/Nerfstudio 또는 Centered COLMAP/3DGS를 골라 해당 좌표계의 기준 영상과 비교한다. 보정된 영상도 해시를 검사한다. 참고: [Nerfstudio 좌표 규약](https://docs.nerf.studio/quickstart/data_conventions.html), [원본 3DGS 데이터 로더](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/scene/dataset_readers.py).

`training-commands.json`은 별도 모델 환경에서 쓸 명령 인자를 기록한다. Nerfstudio는 기본 설정에서 카메라를 정렬·이동·스케일링할 수 있으므로 제공된 metric dataparser 설정을 사용하거나, 렌더 결과를 데이터셋 좌표와 미터 단위로 되돌린 뒤 평가한다. 내보내기는 이 명령을 실행하지 않는다. 원본 3DGS의 카메라 text 로더와 `fetchPly`로 실제 내보낸 학습 카메라 3개·초기점 4,001개를 읽는 검사를 수행했다.

새 입력의 **Gaussian Splatting → Prepare original held-out cameras**는 평가 카메라만 담은 `heldout-scene/`과 대응 파일 `3dgs-render-plan.json`을 준비한다. 원본 3DGS가 카메라 이미지의 크기를 읽을 수 있도록 같은 해상도의 빈 이미지를 넣는다. 점군 초기값은 학습용 깊이에서 생성한 파일을 복사한다. 채점할 RGB·깊이·마스크는 기준 입력 폴더에 둔다. 평가 카메라 정렬과 순번 규칙은 원본 `54c035f7834b564019656c3e3fcc3646292f727d`에 맞췄다. [원본 카메라 로더](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/scene/dataset_readers.py) · [원본 렌더 CLI](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/render.py)

원본 CUDA 환경에서 자신이 학습한 모델과 계획의 카메라 폴더를 사용한다. 기본 COLMAP 학습 설정을 사용하고 `--eval`·`--train_test_exp` 없이 학습한다. `--resolution 1`로 원본 영상 크기를 유지한다. 예시는 학습 결과가 30,000단계에 저장된 경우다.

```sh
python train.py -s "$studio_export" -i gs_images -m "$trained_model" --resolution 1
python render.py -s "$studio_plan/heldout-scene" -i images -m "$trained_model" \
  --iteration 30000 --resolution 1 --skip_test
```

추론 후 앱의 **Import numbered renders…**에서 `$trained_model/train/ours_30000/renders` 폴더를 연다. 원본 도구의 `train`은 이 렌더 단계에서 평가 카메라를 읽는 출력 이름이다. 앱은 계획에 따라 `00000.png` 같은 파일을 대응 촬영 이름으로 변환하고 RGB의 PSNR·SSIM을 계산한다. 파일이 빠져도 순번을 당기지 않는다. CLI 작업 `prepare_3dgs_holdout`에는 `export_manifest`, `evaluate_3dgs_holdout`에는 `render_plan`·`render_directory`를 전달한다. 옮긴 입력을 지정하려면 `export_manifest`를 함께 전달한다. 이 컴퓨터에서 검증한 범위는 입력 생성과 번호순 RGB의 가져오기까지다. 원본 GPU 학습·렌더는 별도 CUDA 환경을 필요로 한다.

작업은 고정된 하단 영역에 진행 상태와 취소 버튼을 제공한다. 진행 문구 길이가 바뀌어도 진행률·취소 버튼의 위치는 유지하며 긴 문구는 hover로 확인한다. 취소는 오류와 구분해 상태로 표시한다. 재렌더·비교·내보내기도 하단에 있어 긴 보고서를 스크롤해도 접근할 수 있다. 실행이 끝나면 **Study inputs**를 접어 결과를 먼저 보여주며, 새 데이터셋을 열면 이전 결과를 화면에서 비운다. 입력용 깊이 점군은 **Training depth prior**에서 선택적으로 확인한다. 원본 데이터는 수정하지 않으며 결과와 실행 코드 해시는 `datasets/industrial/studies/run-N` 아래에 저장한다. **Open…**에서 `report.json`을 다시 열 수 있다. **Recent results → Latest study per tool**은 작업별 최신 결과를 중복 없이 보여준다. `PERCEPTION_STUDY_CACHE`로 작업 결과 위치를 바꿀 수 있다.

**Export results…**에서 폴더를 고르면 보고서·관심 영역 영상·점군·메쉬·거리장·신경 렌더링 입력을 새 결과 폴더에 함께 저장한다. 벤치마크 분석은 재열기에 필요한 개별 자세 보고서도 포함한다. 외부 폴더의 렌더 평가도 채점한 RGB·깊이와 사용 가능한 opacity 영상을 `rendered-views/`로 복사한다. 기록된 해시와 다른 파일은 내보내기를 거부하고, 이미 사라진 원본 렌더는 누락 목록을 남긴다. 기준 RGB-D 입력과 모델 환경은 원래 위치에서 사용한다. 기존 내보내기는 덮어쓰지 않고 새 번호를 사용하며, `bundle-index.json`에 파일별 SHA256을 기록한다. 진행 중 취소하면 임시 결과를 지운다. 폴더를 이동한 뒤에도 앱에서 그 안의 `report.json`을 열면 로컬 영상과 사례 경로를 다시 연결한다. 원본 데이터셋과 모델 실행 환경은 복사하지 않으므로 새 추정·학습에는 해당 입력이 필요하다. 단일 JSON 저장과 결과 파일 복사를 따로 수행하던 동작을 이 버튼으로 통합했다.

**Open… → Perception benchmark summary…**는 자세 비교 벤치마크의 `summary.json`을 연다. 마스크 후보/추론 누락, 낮은 마스크 IoU, 자세 오차를 분류하며 원인 판정의 증거가 아닌 진단 힌트로 표시한다. 행을 선택하면 해당 사례의 저장된 자세나 실패 상태가 열린다. **Compare with benchmark…**로 정답 마스크 기준선 등을 선택하면 RGB·깊이·CAD 해시, 내부 보정, 스케일, 영상 크기가 같은 사례에서만 오차 차이를 계산한다. 최근 작업은 **Local examples**에서 다시 연다.

**Model surface errors**는 저장된 FoundationPose·PCL 자세에 대해 CAD 꼭짓점 전체의 ADD·ADI, 대칭을 고려한 최대 표면 거리 MSSD와 최대 영상 투영 거리 MSPD를 표시한다. 원본 모델과 `models_info.json`의 SHA256, 모델 직경, 꼭짓점 수, 대칭 개수를 저장한다. 연속 대칭은 [BOP Toolkit의 규약](https://github.com/thodan/bop_toolkit/blob/de5451f78c675ac0aaaf4e9e3852e479aa0963fc/bop_toolkit_lib/misc.py)에 따라 직경 비율 0.01로 이산화하고 offset·이산 대칭의 결합 순서도 보존한다. MSSD와 MSPD는 각각 최소 오차 대칭을 선택한다. 모델 파일이 추론 당시 해시와 다르거나 사례 ID가 맞지 않으면 계산/재열기를 거부하고 사유를 표시한다. 카메라 뒤로 넘어가는 꼭짓점이 있으면 영상 거리 대신 미계산 상태를 기록한다. VSD와 전체 BOP target 평가·공식 aggregate 점수는 포함하지 않는다.

CLI도 같은 작업 JSON을 받는다.

```json
{
  "schema_version": 1,
  "units": "meters",
  "dataset_study": {
    "operation": "tsdf",
    "root": "/path/to/xyzibd",
    "scene": "val/000030",
    "sensor": "photoneo",
    "image": 12,
    "instance": 2,
    "max_frames": 6,
    "voxel_m": 0.002
  }
}
```

```sh
./build/perception_studio --industrial-job study.json --output study-report.json
./build/perception_studio vision --industrial-open study-report.json
./build/perception_studio --industrial-export study-report.json --output /existing/export/folder
```

`operation`은 `registration`, `bundle_adjustment`, `tsdf`, `tsdf_holdout`, `calibration`, `export_neural`, `render_baseline`, `train_nerf`, `render_nerf`, `nerf_surface`, `nerf_surface_holdout`, `evaluate_render`, `compare_renders`, `compare_surface_depth`, `analyze_perception`이다. 렌더 기준선과 NeRF 학습은 `export_manifest`, 렌더 평가는 `export_manifest`·`render_directory`, 두 결과 비교는 `baseline_report`·`candidate_report`, 벤치마크 분석은 `benchmark_summary`·선택적 `reference_summary`를 입력받는다. NeRF 학습 단계는 `training_steps`로 정한다. `depth_loss_weight: 0.1`·`opacity_loss_weight: 0.05`로 RGB-D 모드를 선택한다. `render_nerf`는 기존 학습 설정과 `render_checkpoint`·`checkpoint_sha256`도 받는다. `nerf_surface`는 `source_report`와 선택적 `density_threshold_m_inv`·`surface_resolution`을 받는다. `instance`를 생략하면 전체 장면을 사용한다. 부품 선택 시 제공된 주석으로 동일 객체를 대응시키므로 이를 비지도 객체 인식 성능으로 해석하지 않는다. RGB-D는 같은 pixel grid에 정합되어야 한다. 초기 카메라 보정이 제공됐다는 가정과 정합 후 카메라 이동을 함께 기록하므로, 기하 잔차 감소를 기준 자세 정확도 향상으로 해석하지 않는다.

**NeRF / Gaussian Splatting export**로 입력을 준비한 뒤 **TSDF held-out depth → Fuse and evaluate**를 실행한다. CLI에서는 `tsdf_holdout` 작업에 `export_manifest`, 선택적 `voxel_m`과 `depth_tolerance_m`을 입력한다. `surface-depth/`에는 평가 카메라별 미터 깊이 배열을 저장한다. 기준·예측·오차 미리보기에서 자홍색은 기준 깊이가 있지만 표면 예측이 없는 픽셀이다.

Gaussian CPU 학습의 CLI 작업은 `train_gaussian_cpu`이며 `export_manifest`와 선택적 `training_steps`·`gaussians`를 받는다. 저장 모델 재렌더는 `render_gaussian_cpu`의 `source_report`에 학습이나 재렌더 결과를 지정한다. 옮긴 입력을 사용하려면 `export_manifest`에 같은 내용의 내보내기 파일을 전달한다.

NeRF 등밀도 메쉬 보고서의 **Evaluate held-out depth**는 저장된 메쉬를 같은 투영 방식으로 채점한다. 가중치·메쉬·카메라·입력 내보내기의 해시와 학습 촬영 목록을 확인한다. 이전 보고서에 입력 정보가 없으면 저장 모델에서 표면을 다시 추출한다. 입력 폴더를 옮겼다면 **Locate evaluation inputs…**에서 동일한 `neural-manifest.json`을 지정한다. **Compare surface depth…**는 같은 내보내기와 다른 피팅 내보내기의 최근 후보를 보여준다. 비교할 두 결과의 기준 깊이·마스크·카메라가 일치하면 공통 유효 픽셀 RMSE와 각 메쉬의 유효 비율을 표시한다. CLI의 `nerf_surface_holdout`에는 `source_report`, `compare_surface_depth`에는 `baseline_report`와 `candidate_report`를 전달한다. 두 작업의 선택 옵션 `export_manifest`로 옮긴 기준 입력을 지정할 수 있다.


## 가상 TCP 평가

**Multi-view fusion → Score virtual TCP…**는 같은 BOP 장면과 촬영에 속한 세 센서 이상의 저장 FoundationPose 자세를 사용한다. 각 보고서에 같은 `T_object_tcp`를 적용해 저장한 뒤 BOP 데이터셋 루트를 선택한다. 평가기는 RGB·깊이·CAD의 해시, 관측 마스크, 내부 보정과 깊이 단위를 확인한다. 자세는 데이터셋 카메라 보정으로 공통 좌표계로 옮긴다.

설정한 위치·각도 범위 안에서 서로 일치하는 자세의 위치와 회전을 평균한다. 한 센서를 빼고 구한 자세와 세 센서를 모두 써서 구한 자세를 각각 계산한다. BOP 객체 주석은 합의 자세를 계산한 뒤 읽는다. 주석 자세와 예측 자세에 같은 CAD 좌표 오프셋을 적용한 두 TCP의 위치·회전 차이를 기록한다. CAD 대칭으로 형상이 같아도 오프셋 목표는 달라질 수 있으므로 고정 CAD 축으로 평가한다. 센서 제외 결과는 한 촬영에서의 센서 비교다.

CLI 작업은 `evaluate_guidance`다. BOP `root`, 루트 기준 `scene`, `image`, `instance`, 미터 좌표 4×4 `T_object_tcp`와 `views` 항목의 `sensor`·`report`를 전달한다. 센서마다 주석의 인스턴스 순서가 다르면 `views` 항목에 `instance`를 따로 적는다.

XYZ-IBD scene 30의 0·12·25·37번 촬영에서 BOP 주석 마스크와 CPU FoundationPose 자세로 CAD X축 30 mm의 가상 TCP를 평가했다. 센서·촬영 12건의 평균 위치 오차는 단일 센서 4.06 mm, 센서 제외 합의 2.91 mm, 전체 센서 합의 2.50 mm였다. 센서 제외 합의에서 위치는 6/12, 각도는 4/12 개선됐다. 전체 센서 합의의 평가는 추정에 사용한 센서도 포함한다.

## 데이터셋 실행 기록

XYZ-IBD scene 30의 12·37번 촬영에서 TSDF 표면 점군 6,615점, 깊이-표면 잔차 RMSE 3.26 mm를 얻었다. 전체 장면 세 센서의 정합 잔차는 4.31→4.20 mm였다. 부품만 사용한 정합은 과도한 카메라 이동으로 제안이 반려됐다. SIFT 기반 센서 보정 역시 대응점 부족이나 RANSAC 실패를 보고했으며 허용 범위를 낮춰 성공으로 바꾸지 않았다. 통제한 합성 대응점에서는 held-out 분리와 기준 변환의 추정 유입 방지를 별도로 검사한다.

같은 TSDF 거리장에서는 꼭짓점 21,223개·삼각형 37,522개의 메쉬를 저장했다. 합성 구면에서 모든 모서리에 두 면이 붙는 닫힌 구조와 바깥 방향을 확인했고, 일부만 관측한 평면에서는 미관측 영역에 면을 만들지 않는 것을 검사했다. 결과 내보내기는 원본 임시 결과를 제거하고 내보낸 폴더를 이동한 뒤에도 native CLI에서 영상·개별 사례 경로가 연결되는지 확인한다.

Photoneo 12·37번 촬영만 2 mm 복셀로 합치고 0·25번 촬영에서 평가했다. 메쉬는 삼각형 10,034개였다. 두 평가 촬영에서 유효 깊이 비율은 73.90%·80.62%, 오차 RMSE는 4.59 mm·1.96 mm였다. 기준 깊이 84,282픽셀 중 64,934픽셀에서 메쉬가 깊이를 예측했다. 평가 깊이만 바꾼 회귀 검사에서 TSDF 볼륨·메쉬·예측 카메라 깊이가 모두 동일했다.

SAM 2.1 기존 후보를 BOP 투영 박스 중심으로 선택한 14개 사례에서는 마스크 후보 13개를 선택했고 IoU 중앙값은 53.33%였다. FoundationPose 13개 추론 중 9개가 20 mm·15°를 통과했다(전체 14개 기준 9/14). PCL은 8개에서 자세를 구했고 1개가 통과했다. 정답 마스크 기준선 13/14와 같은 입력 해시를 가진 13개 사례를 앱에서 비교했다. 이 결과는 정답 객체/선택 지점이 주어진 연구 비교이며 완전 자동 객체 탐지 점수가 아니다.

같은 XYZ-IBD 촬영에서 bundle adjustment는 카메라 2개, fitting 트랙 28개와 held-out 트랙 8개로 실행했다. held-out 재투영 RMSE는 2.88→1.99 px였으며 150회 평가 한도에서 멈춰 `iteration_limit`과 미수렴 사유를 저장했다. 잔차 감소를 solver 수렴 완료로 표시하지 않는다.

SuperPoint·LightGlue에서는 같은 촬영의 세 카메라를 연결했고 fitting 96·held-out 25 트랙으로 RMSE 3.36→2.98 px였다. 이 실행도 150회 평가 한도로 멈췄다. 사용한 트랙·카메라 집합이 다르므로 SIFT 수치와 직접적인 정확도 우열을 주장하지 않는다. 센서 보정은 photoneo→realsense/xyz에서 각각 192/234개 깊이 대응점을 얻었다. RGB-D 보정 후 held-out 중앙 재투영 오차는 4.37/3.84 px, 3D 중앙값은 20.81/6.22 mm였다. 첫 쌍은 깊이 한도를 넘겨 반려됐다. 기준 자세와는 35.75/7.64 mm, 2.23/0.38° 차이가 남는다. 12번 촬영으로 추정하고 37번 촬영 전체로 평가한 경우에는 7.71/5.13 px로 두 쌍 모두 영상 기준을 통과하지 못했다. `accepted`는 설정한 관측 검사 통과이며 기준 자세와의 일치를 뜻하지 않는다.

네 촬영의 전체 장면에서는 12·37번으로 Photoneo 기준 센서 보정을 추정하고 0·25번으로 평가했다. RealSense의 중앙 재투영 오차는 6.11 px로 검사를 통과하지 못했다. XYZ는 4.83 px와 깊이 중앙값 6.80 mm로 관측 검사를 통과했고, 제공된 카메라 자세와는 8.12 mm·0.45° 차이가 남았다. 25번 평가 입력을 존재하지 않는 촬영 ID로 바꾼 재실행에서도 두 추정 행렬이 동일했다. 누락으로 표시된 평가 촬영은 두 카메라 쌍 모두에서 0개 대응점을 기록했고 검사를 통과한 쌍은 없었다.

BOP 박스 중심을 단일 점 프롬프트로 사용한 동일한 14개 사례에서는 Meta 원본 SAM 2.1 Tiny와 ONNX 버전 모두 마스크 14개·FoundationPose 기준 통과 13/14를 얻었다. 마스크 IoU 중앙값은 각각 72.20%/72.16%였다. 후보 생성 방식이 다른 앞선 9/14와 분리해서 기록한다. CPU 깊이 렌더 기준선의 세 평가 시점 PSNR은 8.28/8.59/9.21 dB였고 깊이 coverage는 76.0/99.7/90.1%였다. 희소 관측·시점별 색상 차이의 한계를 남기며, 기준/렌더/오차 영상을 관심 영역으로 확대해 함께 표시한다.

Meta 점 프롬프트 실행의 고정 14개에서 FoundationPose MSSD 중앙값은 4.54 mm, MSPD는 7.84 px였다. PCL은 추정에 성공한 13개에서 각각 88.28 mm·170.06 px였다. 원본 [BOP 거리 구현](https://github.com/thodan/bop_toolkit/blob/de5451f78c675ac0aaaf4e9e3852e479aa0963fc/bop_toolkit_lib/pose_error.py)과 모델 9개·자세 27개를 대조했고, 꼭짓점 배열은 전부 같았다. 거리 최대 차이는 9.8×10⁻¹⁷ m 이하, 투영 거리는 2.6×10⁻¹³ px 이하였다. 이 수치는 선택 객체·마스크 프롬프트가 주어진 14개 사례의 결과다.

유한한 영역의 NeRF CPU 모델은 XYZ-IBD Photoneo의 12·37번 촬영으로 500단계를 학습했다. 같은 학습용 128개 광선의 MSE는 0.1864→0.0371이었다. 학습에서 제외한 0·25번 촬영의 PSNR은 7.79/13.85 dB, 깊이 RMSE는 83.83/69.42 mm였다. opacity/가시 주석 IoU도 17.35/12.64%로 낮았다. 작은 RGB 모델의 기하 복원이 부족하다는 결과를 그대로 남기며, RGB가 좋아졌다고 3D 복원 정확도가 좋아졌다고 표시하지 않는다. 초기 실험에서도 학습 단계를 늘릴수록 평가 RGB 점수가 좋아지지는 않았다. 평가 RGB·깊이만 바꾼 두 실행에서 파라미터와 예측이 같은지, 저장 가중치를 재로딩해 같은 영상을 얻는지도 검사했다.

같은 코드·입력·500단계의 RGB-D 모드는 PSNR 9.68/13.90 dB, SSIM 0.325/0.478, 깊이 coverage 100.00/99.76%였다. 각 모드에서 유효한 전체 깊이의 RMSE는 RGB 83.83/69.42 mm(coverage 19.64/14.87%), RGB-D 11.74/9.72 mm로 평가 픽셀 수가 다르다. 두 결과가 공통으로 예측한 8,812/5,862개 픽셀에서는 RGB 83.83/69.42 mm, RGB-D 3.13/2.08 mm였다. 서로 다른 분모의 오차를 같은 표본의 개선으로 표시하지 않는다. RGB-D도 구멍과 모서리가 매끄럽게 채워지는 한계가 남아 CAD급 표면 복원을 주장하지 않는다. 두 모드 모두 평가값 변경에 대한 학습 가중치·RGB·깊이·opacity 불변성과 체크포인트 재실행을 검사했다.

같은 RGB-D 저장 모델의 밀도 격자는 30×28×64개 표본에서 0–119.15/m 범위였다. 기본 임계값 100/m에서는 꼭짓점 501개·삼각형 988개의 분리된 작은 표면이 나왔다. 50/m에서는 7,410개·14,440개로 늘고 경계 꼭짓점 218개가 남았다. 폴더 이동 후 같은 모델을 다시 조회한 격자·메쉬도 원본과 동일했다. 임계값별 등밀도 형상이며 CAD나 TSDF 정확도와 동등하다고 해석하지 않는다. 균일 밀도 네트워크에서는 모든 격자 값이 기대한 `log(2)/0.1`과 같고, 비등방 격자의 좌표·표면 법선·열린 경계와 이동한 결과의 가중치 무결성도 검사했다.

같은 Photoneo 0·25번 촬영에서 50/m NeRF 등밀도 메쉬는 유효 깊이 비율이 79.45%와 77.94%, 각 유효 픽셀의 RMSE가 17.47 mm와 18.29 mm였다. TSDF와 NeRF 메쉬가 모두 깊이를 낸 공통 픽셀은 각각 27,868개와 26,310개였다. 이 픽셀의 RMSE는 TSDF 4.63 mm·1.95 mm, NeRF 메쉬 13.38 mm·12.29 mm였다. 등밀도 메쉬의 최근접 표면 깊이와 NeRF 볼륨 렌더러의 조건부 기대 깊이는 별도 결과로 저장한다.

Photoneo 12·37번 촬영으로 Gaussian 192개를 200단계 학습했다. 고정한 학습 광선의 MSE는 0.1229에서 0.0328로 감소했다. 평가 촬영 0·25번의 PSNR은 8.70·15.92 dB, 깊이 유효 비율은 83.72%·93.63%였다. 같은 입력의 NeRF RGB-D와 공통 깊이 37,559·36,859픽셀을 비교했다. 해당 픽셀의 RMSE는 Gaussian 14.20·21.81 mm, NeRF RGB-D 9.44·7.54 mm였다. 평가 RGB·깊이만 바꾼 테스트에서 학습 가중치와 예측 파일의 해시가 동일했다. 입력과 모델 묶음을 각각 옮긴 뒤 재렌더한 RGB·깊이·불투명도도 원본과 같았다.

RealSense 12·37번만 피팅한 별도 내보내기의 초기점은 1,035개였다. Photoneo 0·25번의 기준 영상·깊이·마스크와 카메라는 앞선 비교와 동일했다. RealSense 입력의 Gaussian은 7.87·9.47 dB, NeRF RGB-D는 6.54·8.37 dB를 얻었다. 각 모델의 Photoneo 피팅과 RealSense 피팅을 공통 유효 깊이 픽셀에서 비교하면 Gaussian RMSE는 14.22→18.77 mm와 20.91→16.05 mm, NeRF RGB-D는 11.74→18.04 mm와 9.72→16.51 mm였다. 피팅 센서를 바꾸면서 시점·영상 외관·입력 깊이가 함께 바뀐 실험이다.

같은 두 내보내기에서 2 mm TSDF를 복원했다. Photoneo 피팅과 RealSense 피팅의 공통 유효 픽셀은 31,887개와 30,585개였다. 이 픽셀의 RMSE는 0번 촬영에서 4.21 mm와 13.80 mm, 25번에서 1.98 mm와 14.15 mm였다. 전체 기준 깊이 대비 유효 비율은 각각 73.90%와 92.79%, 80.62%와 92.16%였다.

## 파지 후보의 센서별 검증

**Vision → 3D Machine Vision → Grasp review**에서 XYZ-IBD를 선택한다. 자료가 없으면 **Download XYZ-IBD**로 내려받는다. 부품 하나 또는 **All 21 parts**를 고르고 **Find grasps**를 누른다. **Inspect candidates**에서 원본 후보를 확인하고 **Compare selection methods**를 펼쳐 센서 조합별 성적을 비교한다. 이전 결과는 **Change data… → Open saved report…**에서 전체 실험 또는 개별 부품의 `report.json`을 연다.

### 실험 조건

XYZ-IBD 장면 30의 부품 21개는 모두 같은 CAD 모델 5에 해당한다. 촬영 0·12·25·37에서 Photoneo·RealSense·XYZ 카메라의 역할을 바꾼 6가지 순서에 두 모델을 적용했다. 21 × 4 × 6 × 2 = 1,008개 비교 조건이다. 같은 부품과 촬영을 여러 번 사용하므로 관측 간 독립성을 가정할 수 없다.

- **Source** — 공개 정답 마스크 안에서 GG-CNN 또는 GG-CNN2가 제안한 후보 중 실제 깊이가 있는 점을 사용한다. 후보당 그리퍼 삽입 깊이 10·20·30·40mm를 검사한다. 폭 조정 시 원래 개구 폭에 10mm 또는 20mm를 더한 경우까지 비교한다. 최대 개구 폭은 100mm다.
- **Support** — 두 센서를 쓰는 방식에서만 후보 선정에 참여한다. 두 시점의 GraspNet 충돌·빈 파지 검사를 모두 통과한 후보 중 모델 점수가 높은 것을 우선한다. 같은 후보에서는 작은 폭 증가량, 낮은 최대 점유율, 기준 깊이 30mm와의 작은 차이 순으로 선택한다.
- **Held out** — 선택에 쓰지 않은 세 번째 센서. 선택한 월드 좌표계 그리퍼를 이 카메라로 변환하고 충돌과 빈 파지를 검사한다. 손가락 사이에 목표 부품 마스크의 유효 깊이가 5mm 복셀 기준 3개 미만이면 관측 부족으로 분류한다. 한 센서만 쓰는 방식에서는 두 번째 영상은 비교용으로만 표시한다.

### 결과

| 후보 선정 | 통과 | 충돌 | 빈 파지 | 관측 부족 | 후보 없음 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 센서 1대 · 깊이 | 204 | 288 | 95 | 9 | 412 |
| 센서 1대 · 깊이와 폭 | 291 | 409 | 83 | 17 | 208 |
| 센서 2대 · 깊이 | 181 | 156 | 4 | 8 | 659 |
| 센서 2대 · 깊이와 폭 | 315 | 228 | 7 | 20 | 438 |

센서 2대에서 깊이만 고르면 후보 없음이 659건으로 늘었다. 폭도 조절하면 이 수가 438건으로 줄었다. 센서 1대·깊이 기준선과 비교해 154건이 새로 통과했고, 기존 통과 사례 중 43건은 탈락하거나 후보가 사라졌다. 패턴은 [모델별 집계](experiments/xyzibd-grasp-sensor-holdout.json)에서 확인할 수 있다. 목표 마스크는 정답 주석이다. 분할 오류, 마찰, 파지력, 로봇 관절 한계와 실제 이송 성공 여부는 평가 범위 밖이다.

### 재현

`cache`는 앱의 `grasp-review` 폴더, `dataset`은 `datasets/industrial/xyzibd-multiview/xyzibd` 폴더다. 업스트림 코드와 가중치는 고정 리비전과 해시를 검사해 별도 환경에서 로드한다. 출력에는 새 폴더를 지정한다.

```sh
.venv/bin/python tools/grasp_review.py "$cache" --dataset "$dataset" --all-instances --output ./grasp-study
runner=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["python"])' "$cache/runtime.json")
"$cache/$runner" tools/grasp_study_audit.py "$cache" "$dataset" ./grasp-study --output ./grasp-audit.json
build/perception_grasp_validation_test ./grasp-study/report.json
```

평가 속도를 위해 촬영별 깊이 점군을 재사용하고 후보 주변의 점만 충돌 계산에 넣는다. 별도 검사에서는 저장한 월드 자세를 각 센서로 다시 변환해 원본 GraspNet 검사를 전체 장면의 복셀 점군으로 실행했다. 선택된 2,315건 × 센서 3대에서 충돌·빈 파지와 부위별 점유율이 일치했다.

### 가상 로봇의 접근 검사

1. 센서 영상에서 파지 후보를 고르고 **Check arm reach**를 누른다. 첫 실행 때 별도 Python 환경에 [UR Analytic IK](https://github.com/Victorlouisdg/ur-analytic-ik)와 MuJoCo를 설치한다. 운영체제에 맞는 휠이 없으면 C++ 빌드 도구가 필요하다.
2. 측면과 위쪽에서 같은 관절 자세를 확인한다. 주황색 원은 그리퍼 끝의 목표다. 슬라이더로 마지막 50mm의 접근을 10mm 간격으로 확인한다. **Sensor clear, arm blocked**로 센서 검사만 통과한 조건을 찾는다.
3. **Arm setup…**에서 XYZ-IBD 월드 원점의 로봇 기준 위치, yaw, 플랜지에서 손끝까지 거리를 바꾸고 **Recheck reach**를 누른다. **Back to sensor views**는 현재 후보의 원래 영상으로 돌아간다. 원본 보고서와 SHA-256이 일치할 때만 연결한다.

[MuJoCo Menagerie UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/universal_robots_ur5e)의 관절 한계와 충돌 형상을 쓴다. 월드의 Y·Z축을 뒤집고 베이스 Z축 주위로 회전한다. GraspNet 접근축을 플랜지 Z축에 맞추고 파지 깊이만큼 손끝을 전진시킨다. 기본 방향에 해가 없으면 평행 그리퍼를 180도 돌려 재검사한다. 해석적 역기구학 결과를 모델의 자코비안으로 보정한 뒤 관절별 변화가 구간당 12도 이내인지, 팔 자체 접촉이나 베이스 평면 침범이 있는지 본다.

| 월드 원점 X | 센서 통과 | 끝점 도달 | 접근 6개 표본 통과 |
| --- | ---: | ---: | ---: |
| 0.50m | 315 | 315 | 315 |
| 0.72m | 315 | 272 | 258 |

두 센서로 깊이와 폭을 선택한 조건이다. Y=0m, Z=1m, yaw=0도, 공구 길이 160mm로 고정했다. 두 설정에서 네 가지 방법의 [저장 관절각 26,197건](experiments/xyzibd-ur5e-reach.json)을 다시 순기구학으로 계산했다. 원래 카메라에서 계산한 목표와 모델 손끝 사이 최대 잔차는 0.037mm다. 이 수치는 계산 일관성을 보여준다. 실물 로봇 정밀도, 팔과 주변 장비의 간섭, 표본 사이의 연속 충돌, 물체를 들어 올릴 때의 안정성은 평가하지 않았다.

```sh
for x in 0.50 0.72; do
  .venv/bin/python tools/grasp_reachability.py "$cache" --input grasp-study/report.json \
    --fixture "$x" 0 1 0 0.16 --output "./arm-$x"
done
"$cache/ur5e-ik-v1/bin/python" tools/grasp_arm_audit.py "$cache" grasp-study/report.json \
  arm-0.50/report.json arm-0.72/report.json
```

### 접근이 막힌 경우의 대체 파지

**3D Machine Vision → Grasp review → XYZ-IBD**에서 새로 계산한 결과에 적용된다. **Check arm reach → Arm setup…**에서 월드 원점 X를 0.72m로 바꾸고 **Recheck reach**로 재검사한다. 기존 보고서는 저장된 첫 후보만 재현하므로 대체 후보를 확인하려면 센서 검사를 다시 실행한다.

- **Review alternatives**로 도달 가능한 다른 자세를 연다. **Show original**과 **Show alternative**로 같은 부품과 촬영의 팔 자세를 전환한다.
- **Back to sensor views**에서 선택한 자세의 손가락 위치를 세 카메라에 겹쳐 확인한다. **Alternatives passing both**는 팔과 평가용 센서 검사를 모두 통과한 대체 후보만 보여준다.
- **Two sensors + opening**에서만 대체 자세를 찾는다. 첫 후보의 접근이 막히면 같은 모델·촬영·입력 센서 쌍에서 정한 순서대로 검사하고 도달 가능한 첫 자세에서 멈춘다. 손가락 간격만 다른 동일 자세는 한 번만 검사한다. 세 번째 센서의 결과로 후보를 다시 고르지 않는다.

[XYZ-IBD 장면 30 재검증](experiments/xyzibd-arm-alternatives.json)에서 1,008개 조건 중 두 입력 센서로 후보를 고른 경우는 570건이었다. X=0.72m에서 첫 후보에 접근할 수 없던 87건 중 61건에 다른 자세가 있었다. 8건은 팔이 도달했고, 이 중 5건은 평가용 센서에서 충돌로 판정됐다. 두 검사를 모두 통과한 경우는 258건에서 261건으로 늘었다. X=0.50m에서는 첫 후보 570건에 모두 접근할 수 있어 대체 자세를 적용하지 않았다.

원본 GraspNet으로 전체 점군에서 10,278건을 다시 검사했다. 두 설치 조건에서 대체 후보까지 포함해 관절 표본 26,245개를 MuJoCo로 재생했다. 같은 물체 형상을 여러 조건으로 검사한 결과이며 실제 파지 성공률을 측정한 실험은 아니다.

### 수직 후퇴 검사

**Check arm reach**에서 목표에 닿은 뒤의 경로도 계산한다. **Target**과 **Retreat**로 목표와 마지막 도달 위치를 전환한다. 슬라이더로 10mm씩 움직여 보면 측면도에 도달한 구간이 하늘색으로, 첫 실패 표본이 빨간 점으로 표시된다. 이전 보고서는 **Recheck reach**로 다시 계산한다.

- **Retreat blocked**에서 평가용 센서와 접근 검사는 통과했지만 끝까지 올라가지 못한 사례를 확인한다.
- **All three passed**에서 센서·접근·후퇴를 모두 통과한 사례를 확인한다. 두 필터에는 접근 실패 시 선택한 대체 자세도 포함된다.
- **Compare methods and view setup**의 표 아래에서 선택한 방법의 후퇴 결과를 볼 수 있다. 표 본문은 기존 첫 후보 기준을 유지한다.

목표에서 선택한 관절각을 시작점으로 손목 방향을 고정하고 베이스 +Z축으로 100mm 이동한다. 관절 해가 바뀌어 첫 후퇴 표본에서 12도를 초과하는 경우도 실패로 기록한다. 후퇴 결과로 후보를 다시 고르지 않는다.

| 월드 원점 X | 센서·접근 통과 | 후퇴 중단 | 100mm 도달 |
| --- | ---: | ---: | ---: |
| 0.50m | 315 | 2 | 313 |
| 0.72m | 261 | 57 | 204 |

[두 센서로 폭과 깊이를 선택한 실험](experiments/xyzibd-arm-alternatives.json)에서 위 결과를 얻었다. 네 가지 방법의 접근과 후퇴를 합쳐 관절 표본 68,312개를 순기구학으로 재검사했다. 최대 손끝 잔차는 0.046mm다. 이 실험은 특정 관절 자세로부터의 표본 검사다. 다른 역기구학 해의 가능성, 표본 사이의 충돌, 주변 설비와의 간섭, 물체의 무게와 미끄러짐은 평가하지 않았다.

### 가상 설비와의 접촉 검사

**Grasp review → Check arm reach → Arm setup… → Add equipment box**에서 기둥·선반 등 고정 설비를 최대 4개까지 추가한다. 로봇 베이스 기준 중심과 전체 크기를 XYZ 순서로 입력한다. 단위는 m, 위쪽은 +Z다. **Recheck reach**로 접근과 후퇴를 다시 푼다. 설비가 없으면 기존 검사와 같다.

- **Equipment contact**에서 첫 후보의 접근 또는 후퇴가 막힌 사례 중 설비 접촉이 기록된 경우를 확인한다. 빨간 선은 거부된 관절 자세 한 가지, 원은 MuJoCo 접촉점이다. 다른 관절 해는 별도 이유로 실패했을 수 있다.
- **Show passed samples**로 통과한 동작이 있는 경우에만 해당 구간과 비교한다. **Show alternative**는 같은 촬영 조건에서 다음 순위로 접근 가능한 후보를 연다.
- 원본 UR5e 모델은 유지한다. 메모리에서 고정 박스와 공구 외곽을 추가한다. 공구는 플랜지 좌표에서 80 × 120 mm 단면과 지정한 공구 길이를 사용한다. 손가락 사이 빈 공간을 포함하며, 센서 점군에 대한 GraspNet 검사는 기존처럼 후보별 폭을 쓴다.

XYZ-IBD 장면 30의 21개 부품·4개 촬영에서 두 센서로 폭과 깊이를 선택한 1,008개 조건을 비교했다. X=0.50 m의 가상 설치 조건에 앱에서 기본 박스 두 개를 추가했다. 기둥과 선반은 실험용으로 가정한 형상이다. 각 열은 앞 단계까지 모두 통과한 조건 수다.

| 가상 설비와 선택 방식 | 평가 센서 | 접근 | 100 mm 후퇴 |
| --- | ---: | ---: | ---: |
| 설비 없음, 첫 후보 | 315 | 315 | 313 |
| 기둥·선반, 첫 후보 | 315 | 259 | 255 |
| 기둥·선반, 접근 실패 시 대체 후보 | 310 | 268 | 264 |

대체 후보 선정에는 평가 센서를 쓰지 않는다. 대체 후 평가 센서 통과 수가 달라지는 이유다. 네 가지 선택 방법 전체에서 설비를 포함한 관절 표본 30,790개를 재검사하고, 저장한 거부 자세에서 접근 접촉 239건과 후퇴 접촉 2건을 재현했다. [검증 수치와 설비 좌표](experiments/xyzibd-virtual-equipment.json)

이 표는 10 mm 간격의 자세만 검사한 기존 실험이다. 아래의 구간 검사에서도 기둥·선반 조건의 통과 수는 같았다.

```sh
.venv/bin/python tools/grasp_reachability.py "$cache" --input grasp-study/report.json \
  --fixture .5 0 1 0 .16 --equipment .48 .16 .28 .12 .08 .56 \
  --equipment .5 0 .82 .5 .30 .05 --output arm-cell
"$cache/ur5e-ik-v1/bin/python" tools/grasp_arm_audit.py "$cache" grasp-study/report.json \
  arm-0.50/report.json arm-cell/report.json
```

### 관절 자세 사이의 설비 접촉

새 보고서에서 가상 설비를 사용하면 10 mm 간격의 목표 자세 사이도 검사한다. 기존 보고서는 **Recheck reach**로 갱신한다.

1. **XYZ-IBD → All 21 parts → Check arm reach**에서 기본 위치(X=0.50 m, Y=0, Z=1 m, yaw=0°, 공구 길이 160 mm)를 사용한다.
2. **Arm setup…**에서 기존 박스를 모두 제거하고 **10 mm test box → Recheck reach**를 누른다.
3. **Two sensors + opening → Between poses**에서 부품 15, 촬영 37, GG-CNN2의 첫 후보를 연다. 외곽선은 접촉한 손목의 충돌 형상, 흰 원은 접촉점이다. **Show passed samples**로 직전 자세와 비교한다.

이 가상 박스는 실제 XYZ-IBD 후보에서 추출한 경로의 검출 누락을 재현하도록 배치했다. 기존 접근 6개와 후퇴 10개 자세는 모두 통과했다. 후퇴 목표 90 mm와 100 mm 사이의 관절 변위 50% 지점에서 두 번째 손목 링크가 박스에 닿았다. 표시한 비율은 접촉을 확인한 보간 위치다. 최초 접촉 시각이나 손끝 이동률을 의미하지 않는다.

각 관절각을 선형 보간한다. 구간 중간 자세에서 팔·공구의 충돌 형상과 고정 박스의 투영 간격을 계산한다. 관절별 회전 반경 상한과 각변위의 곱을 더해 계산한 이동 한계보다 간격이 크면 그 구간을 통과시킨다. 나머지는 구간을 이등분해 다시 확인한다. 최대 깊이 12 또는 구간당 1,023회 계산 후에도 간격이 불확실하면 해당 관절 해를 제외하고 **Clearance uncertain**으로 구분한다.

[두 실험의 재검사 결과](experiments/xyzibd-equipment-sweep.json)에서 중복 경로를 제외한 통과 구간 18,553개를 별도의 균등 분할 방식으로 다시 확인했다. 각 구간의 양 끝을 제외한 7개 위치, 총 129,871개 중간 자세에서 추가 접촉은 없었다. 이 구간 검사는 가상 팔·공구와 지정한 고정 박스 사이에만 적용한다. 팔 자체 접촉과 베이스 평면은 기존 표본 검사만 사용한다. 운반물, 실제 제어기의 보간 방식, 실물 장비의 보정 오차는 평가하지 않았다.

```sh
.venv/bin/python tools/grasp_reachability.py "$cache" --input grasp-study/report.json \
  --fixture .5 0 1 0 .16 --equipment .757123 -.134826 .582028 .01 .01 .01 --output arm-thin
"$cache/ur5e-ik-v1/bin/python" tools/grasp_arm_audit.py "$cache" grasp-study/report.json \
  arm-cell/report.json arm-thin/report.json
```

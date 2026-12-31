cmake_minimum_required(VERSION 3.20)
project(perception_studio VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(PERCEPTION_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(PERCEPTION_LIDAR_UI_INCLUDE "${CMAKE_CURRENT_BINARY_DIR}/generated/lidar-ui")

include(CTest)
find_package(Eigen3 CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgcodecs imgproc OPTIONAL_COMPONENTS calib3d calib geometry objdetect)
if(NOT (TARGET opencv_calib3d OR (TARGET opencv_calib AND TARGET opencv_geometry AND TARGET opencv_objdetect)))
  message(FATAL_ERROR "OpenCV camera calibration components are required for Industrial 3D")
endif()
find_package(PCL REQUIRED COMPONENTS common filters features registration)
find_package(assimp CONFIG REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(LIDAR_VIEWER_USER_SETTINGS ON CACHE BOOL "Use the user settings directory for LiDAR")
set(LIDAR_VIEWER_ENABLE_CUDA OFF CACHE BOOL "Enable CUDA LiDAR algorithms")
set(LIDAR_STUDIO_ENABLE_LIO ON CACHE BOOL "Build the LiDAR-IMU replay helpers")

foreach(workspace IN ITEMS lidar vision)
  if(NOT EXISTS "${PERCEPTION_ROOT}/modules/${workspace}/CMakeLists.txt")
    message(FATAL_ERROR "Run git submodule update --init --recursive before configuring")
  endif()
endforeach()
set(CMAKE_PROJECT_lidar_studio_INCLUDE "${PERCEPTION_ROOT}/cmake/WorkspaceTargets.cmake")
set(CMAKE_PROJECT_vision_studio_INCLUDE "${PERCEPTION_ROOT}/cmake/WorkspaceTargets.cmake")
add_subdirectory(modules/lidar EXCLUDE_FROM_ALL)
add_subdirectory(modules/vision EXCLUDE_FROM_ALL)

add_library(perception_review_core STATIC src/session.cpp src/session_labels.cpp src/session_review_bundle.cpp
  src/track_review.cpp src/track_world_path.cpp src/ego_path.cpp src/alpamayo_plan.cpp src/driving_ground.cpp src/fusion_results.cpp src/failure_review.cpp
  src/road_label_results.cpp src/object_gaps.cpp src/vehicle_returns.cpp)
target_include_directories(perception_review_core PUBLIC include PRIVATE modules/lidar/include)
target_link_libraries(perception_review_core PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json
  PRIVATE ${OpenCV_LIBS} OpenSSL::Crypto)

add_executable(perception_studio MACOSX_BUNDLE
  src/main.cpp src/boreas_examples_ui.cpp src/kitti_odometry_ui.cpp src/industrial.cpp src/industrial_bop_results.cpp src/industrial_calibration.cpp src/industrial_cli.cpp
  src/industrial_consistency.cpp src/industrial_consistency_ui.cpp src/industrial_fusion.cpp src/industrial_dataset.cpp
  src/industrial_foundationpose.cpp src/industrial_cuda_setup_ui.cpp src/industrial_mask_model.cpp
  src/industrial_study.cpp src/industrial_study_ui.cpp src/drivema_review_ui.cpp src/grasp_review_ui.cpp
  src/grasp_validation.cpp src/grasp_validation_ui.cpp src/grasp_reach_ui.cpp
  src/industrial_mask_preview.cpp src/industrial_pose.cpp src/industrial_segmentation.cpp src/industrial_ui.cpp
  src/loop_review.cpp src/loop_review_ui.cpp src/revisit_diagnostics_ui.cpp src/loop_optimizer_ui.cpp src/loop_graph_worker.cpp src/lidar_research_ui.cpp
  src/loop_gnss_ui.cpp src/loop_maps.cpp src/loop_maps_ui.cpp src/loop_rpe_ui.cpp
  src/map_pair.cpp src/mapping_review.cpp src/mapping_review_ui.cpp src/parkocc_odometry_ui.cpp src/session_mapping.cpp src/session_motion.cpp
  src/static_map.cpp src/static_map_ui.cpp src/gap_review_ui.cpp src/gap_reconstruction.cpp src/object_gap_preview.cpp src/object_alignment.cpp src/object_alignment_ui.cpp
  src/stationary_alignment.cpp src/vehicle_revision.cpp src/vehicle_study.cpp src/vehicle_review_ui.cpp src/vehicle_quality_ui.cpp
  src/vehicle_camera_ui.cpp src/dynamic_map_review_ui.cpp src/background_review.cpp
  src/session_labels_ui.cpp src/camera_lidar_preview.cpp src/camera_frame_loader.cpp src/camera_box_support.cpp
  src/driving_data_catalog.cpp src/driving_perception_results.cpp src/driving_road_review.cpp src/driving_dashcam.cpp
  src/driving_sensor_view.cpp src/driving_camera_tools.cpp src/driving_cloud_view.cpp src/driving_cloud_analysis.cpp src/driving_cloud_roi.cpp
  src/driving_lidar_imu.cpp src/driving_lidar_library.cpp src/driving_dataset_preview.cpp src/driving_scene_view.cpp src/driving_scene_labels.cpp src/driving_studio_ui.cpp
  src/driving_calibration.cpp src/driving_calibration_ui.cpp src/driving_alignment_landmarks.cpp
  src/failure_review_ui.cpp src/sensor_fault_ab_ui.cpp
  src/lidar_camera_rgb.cpp src/lidar_camera_rgb_ui.cpp
  src/camera_point_projection.cpp src/camera_image_labels.cpp src/camera_coco_export.cpp
  src/fusion_report_job.cpp src/session_review_bundle_ui.cpp
  src/track_review_ui.cpp src/track_world_path_ui.cpp src/tracking_evaluation.cpp src/tracking_evaluation_ui.cpp
  src/session_quality.cpp src/session_quality_ui.cpp
  src/surround_tracking_ui.cpp src/surround_review.cpp src/surround_scores.cpp src/surround_near_field_ui.cpp src/surround_profile_ui.cpp
  src/surround_axes_ui.cpp src/surround_overlap_ui.cpp src/parking_sequence_ui.cpp src/parking_gaps_ui.cpp
  src/parking_avm_ui.cpp src/parking_avm_measurements.cpp src/parking_avm_timeline_ui.cpp
  src/parking_avm_grid.cpp src/parking_avm_grid_ui.cpp src/parking_registered_map_ui.cpp src/parkocc_occupancy_ui.cpp
  src/parkocc_camera_projection_ui.cpp src/parkocc_label_export_ui.cpp src/parkocc_label_preview_ui.cpp
  src/reverse_tracking_ui.cpp src/reverse_maneuver_ui.cpp
  src/navsim_review_ui.cpp src/feedback_review.cpp src/navsim_training_ui.cpp
  src/waymax_review_ui.cpp src/stride_review_ui.cpp src/occupancy_review_ui.cpp src/occupancy_run_ui.cpp src/occupancy_forecast_ui.cpp
  src/occtrack360_ui.cpp src/occtrack360_sensor_ui.cpp src/occtrack360_static_map.cpp src/occtrack360_ground_map_ui.cpp
  src/occtrack360_point_export_ui.cpp src/occtrack360_image_export_ui.cpp src/occtrack360_ego_path_view.cpp
  src/occtrack360_odometry_ui.cpp src/occtrack360_odometry_map_ui.cpp
  src/vector_map_review_ui.cpp src/nuscenes_import_ui.cpp src/av2_import_ui.cpp src/av2_detection_ui.cpp src/nuscenes_track_review_ui.cpp src/session_detection_ui.cpp src/session_ui.cpp src/workspace.cpp
  src/runtime_paths.cpp)
set_property(SOURCE src/driving_studio_ui.cpp APPEND PROPERTY INCLUDE_DIRECTORIES "${PERCEPTION_LIDAR_UI_INCLUDE}")
target_include_directories(perception_studio PRIVATE include
  "${PERCEPTION_ROOT}/modules/vision/src" "${PERCEPTION_ROOT}/modules/vision/include"
  "${PERCEPTION_ROOT}/modules/lidar/src/viewer/panels")
file(TO_CMAKE_PATH "${Python3_EXECUTABLE}" PERCEPTION_PYTHON_PATH)
target_compile_definitions(perception_studio PRIVATE PERCEPTION_VERSION="${PROJECT_VERSION}"
  PERCEPTION_BUILD_PYTHON="${PERCEPTION_PYTHON_PATH}"
  PERCEPTION_SOURCE_TOOLS="${PERCEPTION_ROOT}/tools")
target_link_libraries(perception_studio PRIVATE perception_review_core perception_lidar perception_vision lidar_viewer_imgui
  lidar_viewer_file_dialog lidar_viewer_mapping Eigen3::Eigen glfw nlohmann_json::nlohmann_json
  lidar_viewer_export pcl_features pcl_registration pcl_filters ${OpenCV_LIBS} assimp::assimp OpenSSL::Crypto)
set_target_properties(perception_studio PROPERTIES
  MACOSX_BUNDLE_BUNDLE_NAME "Möbius"
  MACOSX_BUNDLE_GUI_IDENTIFIER "com.yoojuno.perception-studio"
  MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
  MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}")
if(APPLE)
  set_target_properties(perception_studio PROPERTIES OUTPUT_NAME "Perception Studio")
  target_link_options(perception_studio PRIVATE "LINKER:-headerpad_max_install_names")
elseif(WIN32)
  target_link_libraries(perception_studio PRIVATE shell32)
endif()

# Both workspaces discover their native runtime libraries beside the executable.
set(support_commands)
set(support_targets vision_kernels lidar_viewer_native)
foreach(helper IN ITEMS lidar_studio_lio lidar_studio_rko_lio)
  if(TARGET "${helper}")
    list(APPEND support_targets "${helper}")
  endif()
endforeach()
foreach(target IN LISTS support_targets)
  list(APPEND support_commands
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "$<TARGET_FILE:${target}>" "$<TARGET_FILE_DIR:perception_studio>")
endforeach()
if(TARGET lidar_studio_lio)
  list(APPEND support_commands
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
      "$<TARGET_FILE_DIR:lidar_studio_lio>/lio-config" "$<TARGET_FILE_DIR:perception_studio>/lio-config")
endif()
add_custom_target(perception_runtime
  COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:perception_studio>"
  ${support_commands} DEPENDS ${support_targets} VERBATIM)
add_dependencies(perception_studio perception_runtime)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  include(cmake/LinuxPackaging.cmake)
endif()

if(BUILD_TESTING)
  add_test(NAME perception_version COMMAND perception_studio --version)
  add_test(NAME vision_runtime COMMAND perception_studio vision --runtime-check)
  add_test(NAME lidar_runtime COMMAND perception_studio lidar --version)
  add_test(NAME perception_session COMMAND "${Python3_EXECUTABLE}" "${PERCEPTION_ROOT}/tests/check_prepared_session.py"
    "$<TARGET_FILE:perception_studio>")
  add_test(NAME perception_review_bundle COMMAND "${Python3_EXECUTABLE}" "${PERCEPTION_ROOT}/tests/check_review_bundle.py"
    "$<TARGET_FILE:perception_studio>")
  add_executable(perception_track_review_test tests/check_track_review.cpp)
  target_include_directories(perception_track_review_test PRIVATE src)
  target_link_libraries(perception_track_review_test PRIVATE perception_review_core)
  add_test(NAME perception_track_review COMMAND perception_track_review_test)
  add_executable(perception_scene_controls_test tests/check_scene_controls.cpp)
  target_include_directories(perception_scene_controls_test PRIVATE src)
  target_link_libraries(perception_scene_controls_test PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME perception_scene_controls COMMAND perception_scene_controls_test)
  add_executable(perception_dataset_downloads_test tests/check_dataset_downloads.cpp)
  target_include_directories(perception_dataset_downloads_test PRIVATE src include modules/lidar/include)
  target_link_libraries(perception_dataset_downloads_test PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME perception_dataset_downloads COMMAND perception_dataset_downloads_test)
  add_executable(perception_ego_history_test tests/check_ego_history.cpp)
  target_link_libraries(perception_ego_history_test PRIVATE perception_review_core)
  add_test(NAME perception_ego_history COMMAND perception_ego_history_test)
  add_executable(perception_driving_geometry_test tests/check_driving_geometry.cpp)
  target_include_directories(perception_driving_geometry_test PRIVATE modules/lidar/include)
  target_link_libraries(perception_driving_geometry_test PRIVATE perception_review_core)
  add_test(NAME perception_driving_geometry COMMAND perception_driving_geometry_test)
  add_executable(perception_camera_rgb_test tests/check_camera_rgb.cpp src/lidar_camera_rgb.cpp
    src/camera_point_projection.cpp src/driving_alignment_landmarks.cpp)
  target_include_directories(perception_camera_rgb_test PRIVATE src)
  target_link_libraries(perception_camera_rgb_test PRIVATE perception_review_core lidar_viewer_roi ${OpenCV_LIBS})
  add_test(NAME perception_camera_rgb COMMAND perception_camera_rgb_test)

  add_executable(perception_fusion_issues_test tests/check_fusion_issues.cpp)
  target_include_directories(perception_fusion_issues_test PRIVATE src)
  target_link_libraries(perception_fusion_issues_test PRIVATE perception_review_core)
  add_test(NAME perception_fusion_issues COMMAND perception_fusion_issues_test)
  add_executable(perception_failure_review_test tests/check_failure_review.cpp)
  target_include_directories(perception_failure_review_test PRIVATE src)
  target_link_libraries(perception_failure_review_test PRIVATE perception_review_core)
  add_test(NAME perception_failure_review COMMAND perception_failure_review_test)
  add_executable(perception_grasp_validation_test tests/check_grasp_validation.cpp src/grasp_validation.cpp)
  target_include_directories(perception_grasp_validation_test PRIVATE src)
  target_link_libraries(perception_grasp_validation_test PRIVATE nlohmann_json::nlohmann_json OpenSSL::Crypto)
  add_test(NAME perception_grasp_validation COMMAND perception_grasp_validation_test)
  add_executable(perception_feedback_test tests/check_feedback.cpp)
  target_include_directories(perception_feedback_test PRIVATE src)
  target_link_libraries(perception_feedback_test PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME perception_feedback COMMAND perception_feedback_test)
  add_executable(perception_vmax_replay_test tests/check_vmax_replay.cpp)
  target_include_directories(perception_vmax_replay_test PRIVATE src)
  target_link_libraries(perception_vmax_replay_test PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME perception_vmax_replay COMMAND perception_vmax_replay_test)
  add_executable(perception_object_gaps_test tests/check_object_gaps.cpp)
  target_include_directories(perception_object_gaps_test PRIVATE src)
  target_link_libraries(perception_object_gaps_test PRIVATE perception_review_core ${OpenCV_LIBS})
  add_test(NAME perception_object_gaps COMMAND perception_object_gaps_test)
  add_test(NAME perception_industrial COMMAND "${Python3_EXECUTABLE}" "${PERCEPTION_ROOT}/tests/check_industrial.py"
    "$<TARGET_FILE:perception_studio>")
  add_executable(perception_vehicle_study_test tests/check_vehicle_study.cpp src/vehicle_study.cpp)
  target_include_directories(perception_vehicle_study_test PRIVATE src)
  target_link_libraries(perception_vehicle_study_test PRIVATE perception_review_core OpenSSL::Crypto)
  add_test(NAME perception_vehicle_study COMMAND perception_vehicle_study_test)
  add_test(NAME perception_vehicle_alignment COMMAND "${Python3_EXECUTABLE}" "${PERCEPTION_ROOT}/tests/check_vehicle_alignment.py"
    "$<TARGET_FILE:perception_studio>")
  add_executable(perception_parking_measurements_test tests/check_parking_avm_measurements.cpp src/parking_avm_measurements.cpp)
  target_include_directories(perception_parking_measurements_test PRIVATE src "${PERCEPTION_ROOT}/modules/lidar/include")
  target_link_libraries(perception_parking_measurements_test PRIVATE nlohmann_json::nlohmann_json OpenSSL::Crypto)
  add_test(NAME perception_parking_measurements COMMAND perception_parking_measurements_test)
  add_executable(perception_parking_grid_test tests/check_parking_avm_grid.cpp src/parking_avm_grid.cpp)
  target_include_directories(perception_parking_grid_test PRIVATE src "${PERCEPTION_ROOT}/modules/lidar/include")
  target_link_libraries(perception_parking_grid_test PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME perception_parking_grid COMMAND perception_parking_grid_test)
  add_test(NAME perception_data COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s tests -v)
  set_tests_properties(perception_data PROPERTIES WORKING_DIRECTORY "${PERCEPTION_ROOT}")
endif()

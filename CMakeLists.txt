cmake_minimum_required(VERSION 3.20)
project(perception_studio VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(PERCEPTION_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

include(CTest)
find_package(Eigen3 CONFIG REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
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

add_executable(perception_studio MACOSX_BUNDLE
  src/main.cpp src/loop_review.cpp src/loop_review_ui.cpp src/mapping_review.cpp src/session.cpp
  src/session_mapping.cpp src/session_ui.cpp src/workspace.cpp)
target_include_directories(perception_studio PRIVATE include)
target_compile_definitions(perception_studio PRIVATE PERCEPTION_VERSION="${PROJECT_VERSION}")
target_link_libraries(perception_studio PRIVATE perception_lidar perception_vision lidar_viewer_imgui
  lidar_viewer_file_dialog lidar_viewer_mapping Eigen3::Eigen glfw nlohmann_json::nlohmann_json)
set_target_properties(perception_studio PROPERTIES
  MACOSX_BUNDLE_BUNDLE_NAME "Perception Studio"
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

if(BUILD_TESTING)
  add_test(NAME perception_version COMMAND perception_studio --version)
  add_test(NAME vision_runtime COMMAND perception_studio vision --runtime-check)
  add_test(NAME lidar_runtime COMMAND perception_studio lidar --version)
  add_test(NAME perception_session COMMAND "${Python3_EXECUTABLE}" "${PERCEPTION_ROOT}/tests/check_prepared_session.py"
    "$<TARGET_FILE:perception_studio>")
  add_test(NAME perception_data COMMAND "${Python3_EXECUTABLE}" -m unittest discover -s tests -v)
  set_tests_properties(perception_data PROPERTIES WORKING_DIRECTORY "${PERCEPTION_ROOT}")
endif()

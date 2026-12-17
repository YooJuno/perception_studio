# Keep the application and its resources together. Vision detects an installed
# runtime through release.json, and LiDAR uses the adjacent config directory.
set(package_root "lib/perception_studio")
set(package_notices "share/doc/perception-studio")
set(lidar_source "${PERCEPTION_ROOT}/modules/lidar")
set(vision_source "${PERCEPTION_ROOT}/modules/vision")

install(TARGETS perception_studio RUNTIME DESTINATION "${package_root}")
install(TARGETS vision_kernels LIBRARY DESTINATION "${package_root}/native")
install(TARGETS lidar_viewer_native LIBRARY DESTINATION "${package_root}")
foreach(helper IN ITEMS lidar_studio_lio lidar_studio_rko_lio)
  if(TARGET "${helper}")
    install(TARGETS "${helper}" RUNTIME DESTINATION "${package_root}")
  endif()
endforeach()
if(TARGET lidar_studio_lio)
  install(DIRECTORY "$<TARGET_FILE_DIR:lidar_studio_lio>/lio-config" DESTINATION "${package_root}")
endif()

install(DIRECTORY "${PERCEPTION_ROOT}/tools" "${PERCEPTION_ROOT}/config"
  DESTINATION "${package_root}" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY "${vision_source}/python" "${lidar_source}/python"
  DESTINATION "${package_root}"
  FILES_MATCHING PATTERN "*.py" PATTERN "*.json" PATTERN "__pycache__" EXCLUDE)
install(DIRECTORY "${vision_source}/config" "${lidar_source}/config"
  DESTINATION "${package_root}"
  FILES_MATCHING PATTERN "*.cfg" PATTERN "*.yaml" PATTERN "*.json")
install(FILES "${lidar_source}/lidar_viewer_settings.cfg" DESTINATION "${package_root}")
install(FILES "${vision_source}/requirements-models.txt" "${vision_source}/requirements-media.txt"
  DESTINATION "${package_root}")
install(FILES
  "${lidar_source}/tools/setup_detector.py"
  "${lidar_source}/tools/setup_terraseg.py"
  "${lidar_source}/tools/setup_centerpoint_training.py"
  "${lidar_source}/tools/benchmark_detector.py"
  "${lidar_source}/tools/benchmark_perception.py"
  "${lidar_source}/tools/compare_perception_reports.py"
  "${lidar_source}/tools/nuscenes_benchmark_data.py"
  "${lidar_source}/tools/nuscenes_benchmark_metrics.py"
  DESTINATION "${package_root}/tools")

file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/perception-release.json"
  CONTENT "{\"name\": \"Perception Studio\", \"version\": \"${PROJECT_VERSION}\"}\n")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/perception-release.json"
  DESTINATION "${package_root}" RENAME release.json)
install(FILES "${PERCEPTION_ROOT}/cmake/linux/perception-studio.desktop" DESTINATION share/applications)

# Preserve the module-relative imports used by the existing Python tools.
install(CODE [[
  set(prefix "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}")
  set(root "${prefix}/lib/perception_studio")
  file(MAKE_DIRECTORY "${prefix}/bin" "${root}/runtime/bin" "${root}/modules/lidar" "${root}/modules/vision")
  file(CREATE_LINK "../lib/perception_studio/perception_studio" "${prefix}/bin/perception_studio" SYMBOLIC)
  file(CREATE_LINK "/usr/bin/python3" "${root}/runtime/bin/python3" SYMBOLIC)
  file(CREATE_LINK "../../python" "${root}/modules/vision/python" SYMBOLIC)
  file(CREATE_LINK "../../tools" "${root}/modules/lidar/tools" SYMBOLIC)
  file(CREATE_LINK "../../share/doc/perception-studio/lidar/LICENSE" "${root}/LICENSE" SYMBOLIC)
  file(CREATE_LINK "../../share/doc/perception-studio/lidar/THIRD_PARTY_NOTICES.md" "${root}/THIRD_PARTY_NOTICES.md" SYMBOLIC)
  file(CREATE_LINK "../../share/doc/perception-studio/lidar/licenses" "${root}/third-party-licenses" SYMBOLIC)
]])

install(FILES "${PERCEPTION_ROOT}/LICENSE" DESTINATION "${package_notices}" RENAME copyright)
install(FILES "${lidar_source}/LICENSE" "${lidar_source}/THIRD_PARTY_NOTICES.md"
  DESTINATION "${package_notices}/lidar")
install(FILES "${vision_source}/LICENSE" "${vision_source}/THIRD_PARTY_NOTICES.md"
  DESTINATION "${package_notices}/vision")
install(DIRECTORY "${lidar_source}/third_party/licenses/" DESTINATION "${package_notices}/lidar/licenses")
install(DIRECTORY "${vision_source}/third_party/notices/" DESTINATION "${package_notices}/vision/notices")
install(FILES "${lidar_source}/third_party/fugseg/LICENSE"
  DESTINATION "${package_notices}/lidar/licenses" RENAME FugSeg-MIT.txt)
install(FILES "${lidar_source}/third_party/ground_segmentation/LICENSE.txt"
  DESTINATION "${package_notices}/lidar/licenses" RENAME GSeg3D-BSD-3-Clause.txt)
install(FILES "${lidar_source}/third_party/linefit_ground_segmentation/LICENSE"
  DESTINATION "${package_notices}/lidar/licenses" RENAME LineFit-BSD-3-Clause.txt)
install(FILES "${lidar_source}/third_party/patchwork_plusplus/LICENSE"
  DESTINATION "${package_notices}/lidar/licenses" RENAME PatchworkPlusPlus-BSD-2-Clause.txt)
install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules/lidar/licenses/"
  DESTINATION "${package_notices}/lidar/licenses" OPTIONAL)
if(TARGET lidar_studio_rko_lio)
  install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/modules/lidar/tools/rko_lio/licenses/"
    DESTINATION "${package_notices}/lidar/licenses")
endif()

set(CPACK_GENERATOR DEB)
set(CPACK_PACKAGE_NAME "perception-studio")
set(CPACK_PACKAGE_CONTACT "YooJuno")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Camera, LiDAR and industrial 3D dataset workbench")
set(CPACK_PACKAGE_DIRECTORY "${CMAKE_BINARY_DIR}/packages")
set(CPACK_DEBIAN_FILE_NAME DEB-DEFAULT)
set(CPACK_DEBIAN_PACKAGE_SECTION science)
set(CPACK_DEBIAN_PACKAGE_SHLIBDEPS ON)
set(CPACK_DEBIAN_PACKAGE_DEPENDS
  "ca-certificates, zenity, python3, python3-venv, python3-numpy, python3-opencv, python3-yaml, python3-certifi, python3-requests, python3-scipy, python3-pil, python3-ijson, python3-shapely, python3-matplotlib")
include(CPack)

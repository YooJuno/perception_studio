# Extend the pinned LiDAR Studio adapters only in the combined application.
# The RKO-LIO estimator and both upstream source trees remain intact.
function(perception_emit_lidar_source target source contents)
  get_target_property(directory ${target} SOURCE_DIR)
  get_target_property(sources ${target} SOURCES)
  list(FIND sources "${source}" source_index)
  if(source_index EQUAL -1)
    message(FATAL_ERROR "Cannot find ${source} on ${target}")
  endif()
  list(REMOVE_AT sources ${source_index})
  get_filename_component(filename "${source}" NAME)
  get_filename_component(include_root "${directory}/${source}" DIRECTORY)
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/${target}/${filename}")
  file(CONFIGURE OUTPUT "${generated}" CONTENT "${contents}" @ONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${directory}/${source}")
  list(APPEND sources "${generated}")
  set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
  target_include_directories(${target} PRIVATE "${include_root}" "${PERCEPTION_ROOT}/include")
endfunction()

function(perception_prepared_lio)
  set(source "src/io/pointcloud/data_io.cpp")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${source}" contents)
  perception_change(contents
    "    auto frame = lidar_viewer::LoadDatasetFrame(handle, intensity == FrameIntensity::DisplayNormalized);"
    [=[    auto frame = lidar_viewer::LoadDatasetFrame(handle, intensity == FrameIntensity::DisplayNormalized);
    if (handle.scan_timestamp_ns && handle.imu_timeline) {
      frame.timestamp_ns=handle.scan_timestamp_ns;
      frame.acquisition_timestamp_ns=handle.scan_timestamp_ns;
      frame.frame_id=handle.imu_timeline->recording_lidar_frame;
      frame.imu=lidar_viewer::MatchFrameImu(*handle.imu_timeline,*handle.scan_timestamp_ns,frame.frame_id);
    }]=])
  perception_emit_lidar_source(lidar_viewer_export "${source}" "${contents}")

  set(source "src/algorithms/lio_mapping.cpp")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${source}" contents)
  string(PREPEND contents "#include \"perception/prepared_scan_time.hpp\"\n")
  perception_change(contents
    "  request<<kProtocol<<'\\n'<<std::quoted((origin/kMid360ImuFile).u8string())<<'\\n';"
    [=[  const auto imu_file=rko && perception::HasPreparedTiming(frames.front().path) ?
    perception::kPreparedImuFile : kMid360ImuFile;
  request<<kProtocol<<'\n'<<std::quoted((origin/imu_file).u8string())<<'\n';]=])
  perception_change(contents
    "  if (frame.motion_profile==MotionProfile::None || !frame.imu_timeline) return false;"
    [=[  if (frame.motion_profile==MotionProfile::None || !frame.imu_timeline) return false;
  if (perception::HasPreparedTiming(frame.path)) return true;]=])
  perception_emit_lidar_source(lidar_viewer_mapping "${source}" "${contents}")

  set(source "src/algorithms/odometry/scan_metadata.cpp")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${source}" contents)
  string(PREPEND contents "#include \"perception/prepared_scan_time.hpp\"\n")
  perception_change(contents "  } else if (frame.motion_profile!=MotionProfile::None) {"
    [=[  } else if (perception::HasPreparedTiming(frame.path)) {
    const auto timing=perception::ReadPreparedScanTime(frame.path,scan.points.size());
    times.reserve(timing.offsets_ns.size());
    for (auto offset:timing.offsets_ns) times.push_back(offset*1e-9);
  } else if (frame.motion_profile!=MotionProfile::None) {]=])
  perception_emit_lidar_source(lidar_viewer_mapping "${source}" "${contents}")

  if(NOT TARGET lidar_studio_rko_lio)
    return()
  endif()
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/tools/rko_lio/main.cpp" contents)
  perception_change(contents "#include \"../common/livox_replay_scan.hpp\""
    "#include \"../common/livox_replay_scan.hpp\"\n#include \"prepared_rko_replay.hpp\"")
  perception_change(contents "  const auto imu=ReadImu(fs::path(std::u8string(imu_file.begin(),imu_file.end())));"
    [=[  const auto imu_path=fs::path(std::u8string(imu_file.begin(),imu_file.end()));
  const bool prepared=imu_path.filename()==perception::kPreparedImuFile;
  const auto imu=ReadImu(imu_path);]=])
  perception_change(contents
    "  const Sophus::SE3s imu_from_lidar(Eigen::Matrix3s::Identity(),Eigen::Vector3s(-.011,-.02329,.04412));"
    [=[  const Sophus::SE3s imu_from_lidar=prepared ? perception::PreparedRkoMount(imu_path) :
    Sophus::SE3s(Eigen::Matrix3s::Identity(),Eigen::Vector3s(-.011,-.02329,.04412));]=])
  perception_change(contents [=[    raw_scan.Read(fs::path(std::u8string(path.begin(),path.end())));
    auto scan=DecodeScan(raw_scan);]=]
    [=[    const auto scan_path=fs::path(std::u8string(path.begin(),path.end()));
    Scan scan;
    rko::Nsec center{};
    if (prepared) {
      center=rko::Nsec(perception::DecodePreparedRkoScan(scan_path,scan));
    } else {
      raw_scan.Read(scan_path);
      scan=DecodeScan(raw_scan);
    }]=])
  perception_change(contents "    const Sophus::SE3s pose=odometry.poses_with_timestamps.back().second*imu_from_lidar;"
    [=[    auto reported_time=scan.times.max;
    auto base_pose=odometry.poses_with_timestamps.back().second;
    if (prepared) {
      const auto& poses=odometry.poses_with_timestamps;
      if (poses.size()<2) continue;
      const auto& previous=poses[poses.size()-2];
      const auto duration=scan.times.max-previous.first;
      if (previous.first>center || duration<=rko::Nsec(0) || duration>std::chrono::milliseconds(250)) continue;
      const auto fraction=rko::Scalar((center-previous.first).count())/rko::Scalar(duration.count());
      base_pose=previous.second*Sophus::SE3s::exp(fraction*(previous.second.inverse()*base_pose).log());
      reported_time=center;
    }
    const Sophus::SE3s pose=base_pose*imu_from_lidar;]=])
  perception_change(contents "std::chrono::duration<double>(scan.times.max-last_pose_time)"
    "std::chrono::duration<double>(reported_time-last_pose_time)")
  perception_change(contents "    last_pose_time=scan.times.max;" "    last_pose_time=reported_time;")
  perception_emit_lidar_source(lidar_studio_rko_lio "main.cpp" "${contents}")
  target_include_directories(lidar_studio_rko_lio PRIVATE "${PERCEPTION_ROOT}/src")
  target_link_libraries(lidar_studio_rko_lio PRIVATE lidar_viewer_export)
endfunction()

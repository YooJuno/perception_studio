# This file is included in the upstream project directory. Its imported library
# targets and directory properties stay in scope when we create the runtime.
function(perception_change source_var original replacement)
  string(FIND "${${source_var}}" "${original}" offset)
  if(offset EQUAL -1)
    message(FATAL_ERROR "${PROJECT_NAME} integration changed upstream: ${original}")
  endif()
  string(REPLACE "${original}" "${replacement}" updated "${${source_var}}")
  set("${source_var}" "${updated}" PARENT_SCOPE)
endfunction()

function(perception_workspace_target)
  if(PROJECT_NAME STREQUAL "vision_studio")
    set(module vision)
  else()
    set(module lidar)
    include("${PERCEPTION_ROOT}/cmake/PreparedLioIntegration.cmake")
    perception_prepared_lio()
  endif()
  set(runtime "perception_${module}")
  get_target_property(sources "${PROJECT_NAME}" SOURCES)
  set(runtime_sources)
  foreach(source IN LISTS sources)
    if(source MATCHES "\\.(cmake|rc|icns|manifest)$")
      continue()
    endif()
    get_filename_component(original "${source}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    if(source STREQUAL "src/main.cpp" OR source STREQUAL "src/viewer/viewer_app.cpp")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
      file(READ "${original}" contents)
      if(module STREQUAL "vision")
        set(worker_header "${CMAKE_CURRENT_SOURCE_DIR}/src/backend.hpp")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${worker_header}")
        file(READ "${worker_header}" backend)
        perception_change(backend [=[    process_.Open(python_, {"-B", root_/"python"/"studio_worker.py"}, state_/".cache"/"worker.log");]=]
          [=[    process_.Open(python_, {"-B", std::filesystem::u8path(PERCEPTION_VISION_INPUT_WORKER), root_/"python"},
                  state_/".cache"/"worker.log");]=])
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/perception/backend.hpp" CONTENT "@backend@" @ONLY)
        include("${PERCEPTION_ROOT}/cmake/VisionDatasetGuideIntegration.cmake")
        perception_vision_dataset_guide(contents)
        include("${PERCEPTION_ROOT}/cmake/StartExamplesIntegration.cmake")
        perception_vision_start_examples(contents)
        include("${PERCEPTION_ROOT}/cmake/VisionMappingControls.cmake")
        perception_vision_mapping_controls(contents)
        perception_change(contents "int main(int argc,char**argv)" "int RunVisionWorkspace(int argc,char**argv)")
        perception_change(contents "Text(\"VISION STUDIO\");"
          "perception::DrawWorkspaceSwitch(perception::Workspace::Vision, s.busy);")
        perception_change(contents "s.Colors[ImGuiCol_TextDisabled]={.56f,.64f,.73f,1};"
          "s.Colors[ImGuiCol_TextDisabled]={.56f,.64f,.73f,1};\n  perception::ApplyWorkspaceControlStyle(s, perception::Workspace::Vision);")
        perception_change(contents "  ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});\n  const bool clicked=ImGui::Button(label,size);\n  ImGui::PopStyleColor();\n  return clicked;"
          "  return perception::PrimaryAction(label,size.x,size.y);")
        perception_change(contents "glfwCreateWindow(1540,920,\"Vision Studio\",nullptr,nullptr)"
          "perception::CreateWindow(1540,920)")
        perception_change(contents "glfwDestroyWindow(window);" "perception::ReleaseWorkspaceImages(); glfwDestroyWindow(window);")
        perception_change(contents "glfwTerminate();" "perception::ReleaseGraphics();")
      elseif(source STREQUAL "src/main.cpp")
        perception_change(contents "int main(int argc, char ** argv)" "int RunLidarWorkspace(int argc, char ** argv)")
        # The outer main has already normalized the command line to UTF-8.
        string(FIND "${contents}" "#ifdef _WIN32\n    int argc_wide = 0;" benchmark_start)
        string(FIND "${contents}" "    return lidar_viewer::RunPerceptionBenchmark(std::vector<std::string>(argv + 2, argv + argc));" benchmark_call)
        if(benchmark_start EQUAL -1 OR benchmark_call LESS benchmark_start)
          message(FATAL_ERROR "LiDAR benchmark command line changed upstream")
        endif()
        string(SUBSTRING "${contents}" 0 "${benchmark_start}" benchmark_head)
        string(SUBSTRING "${contents}" "${benchmark_call}" -1 benchmark_tail)
        string(REPLACE "\n#endif\n  }" "\n  }" benchmark_tail "${benchmark_tail}")
        set(contents "${benchmark_head}${benchmark_tail}")
      else()
        string(PREPEND contents "#include \"perception/lidar_session.hpp\"\n")
        include("${PERCEPTION_ROOT}/cmake/LidarTransportIntegration.cmake")
        perception_lidar_transport(contents)
        include("${PERCEPTION_ROOT}/cmake/StartExamplesIntegration.cmake")
        perception_lidar_start_examples(contents)
        perception_change(contents "ImGui::TextUnformatted(\"LiDAR Studio\");" [=[
  if (studio.current_index < studio.frames.size())
    perception::SyncPreparedLidarFrame(studio.frames[studio.current_index], studio.current_index);
  perception::DrawWorkspaceSwitch(perception::Workspace::Lidar,
    studio.live_stats.record_busy || studio.live_stats.recording || studio.export_future.valid() ||
    studio.detector_setup_progress.Active() || (studio.training_workspace && studio.training_workspace->Running()));
  if (!studio.live_mode && perception::WorkspaceSwitchPending(perception::Workspace::Vision))
    perception::RememberNativeLidarView(studio.frames, studio.current_index, studio.loaded_source_path,
      studio.dataset_profile);
]=])
        perception_change(contents "  TraceUi(\"example_close\");\n  ImGui::EndDisabled();" [=[
  TraceUi("example_close");
  ImGui::EndDisabled();
  if (perception::DrawPreparedSessionOpenButton(input_busy || example_busy)) state.open_data_panel = false;
]=])
        perception_change(contents "    state.dataset_profile = point_review ? \"dataset\" : !state.frames.empty() && state.frames.front().dataset_sample ? \"dataset\" :\n      load_initial_input ? DetectDatasetProfile(input_path) : \"rosbag\";" [=[
    auto native_view = point_review || load_initial_input ? std::nullopt : perception::TakeNativeLidarView();
    if (native_view) {
      std::error_code source_status;
      if (!fs::exists(native_view->frames.at(native_view->selected).path, source_status)) {
        native_view.reset();
        state.ui_error = "The previous LiDAR input is no longer available. Use Open to select a recording.";
      }
    }
    const auto prepared_profile = point_review ? std::nullopt : perception::PreparedLidarProfile();
    state.dataset_profile = native_view ? native_view->profile : prepared_profile ? *prepared_profile :
      point_review ? "dataset" : !state.frames.empty() && state.frames.front().dataset_sample ? "dataset" :
      load_initial_input ? DetectDatasetProfile(input_path) : "rosbag";
]=])
        perception_change(contents "    const bool async_initial_bag=indexed_capture && !point_review && !inspect;" [=[
    auto prepared_scene = point_review ? std::nullopt : perception::PreparedLidarScene();
    auto prepared_frame = point_review ? std::nullopt : perception::PreparedLidarFrame();
    const bool async_initial_bag=!prepared_scene && !prepared_frame && !native_view && indexed_capture && !point_review && !inspect;
]=])
        perception_change(contents "    if (inspect && !input_selected && !state.bag_sources.empty()) {" [=[
    if (native_view) {
      input_path = native_view->frames.at(native_view->selected).path;
      state.frames = std::move(native_view->frames);
      state.dataset_tab_requested = state.frames.front().dataset_sample != nullptr;
      state.loaded_source_path = native_view->source;
      if (!state.loaded_source_path.empty()) {
        const auto source = MakeBagSource(state.loaded_source_path);
        state.bag_sources = MergeBagSources(std::move(state.bag_sources), FilterBagSources({source}, state.hidden_sources));
      }
      RestoreSelectedSourceIndex(state);
    } else if (prepared_scene) {
      state.frames = std::move(prepared_scene->frames);
    } else if (prepared_frame) {
      state.frames.push_back(std::move(*prepared_frame));
    } else if (inspect && !input_selected && !state.bag_sources.empty()) {
]=])
        perception_change(contents "    state.input_fps_estimate = EstimateInputFps(state);\n    SyncPlaybackFpsToInput(state);\n    BuildFileGroups(state);\n    if (!state.frames.empty()) {" [=[
    state.input_fps_estimate = prepared_scene ? std::optional<double>{prepared_scene->frames_per_second} : EstimateInputFps(state);
    SyncPlaybackFpsToInput(state);
    if (prepared_scene) {
      ++state.input_revision;
      state.file_groups.push_back({prepared_scene->manifest, prepared_scene->name, 0, state.frames.size() - 1});
    } else {
      BuildFileGroups(state);
    }
    if (!state.frames.empty()) {
]=])
        perception_change(contents "      LoadFrameByIndex(state, 0, !inspect);"
          "      LoadFrameByIndex(state, native_view ? native_view->selected : prepared_scene ? prepared_scene->selected : 0, !inspect);")
        perception_change(contents "      ui::ApplyThemeColors(ImGui::GetStyle());"
          "      ui::ApplyThemeColors(ImGui::GetStyle());\n      perception::ApplyWorkspaceControlStyle(ImGui::GetStyle(), perception::Workspace::Lidar);")
        perception_change(contents "<< \" frames | first frame \" << state.base_frame.points.size()"
          "<< (prepared_scene || native_view ? \" frames | selected frame \" : \" frames | first frame \") << state.base_frame.points.size()")
        perception_change(contents "      if (state.input_fps_estimate) {"
          [=[      if (prepared_scene && state.base_frame.imu && state.frames.front().imu_timeline) {
        const auto& imu = *state.base_frame.imu;
        std::cout << " | " << imu.topic << " (" << state.frames.front().imu_timeline->received_timestamps.size()
          << " samples, " << imu.skew_ms << " ms skew)";
      }
      if (state.input_fps_estimate) {]=])
        perception_change(contents "glfwCreateWindow(kWindowWidth, kWindowHeight, \"LiDAR Studio\", nullptr, nullptr)"
          "perception::CreateWindow(kWindowWidth, kWindowHeight)")
        perception_change(contents "glfwDestroyWindow(window);" "perception::ReleaseWorkspaceImages(); glfwDestroyWindow(window);")
        perception_change(contents "glfwTerminate();" "perception::ReleaseGraphics();")
      endif()
      get_filename_component(filename "${source}" NAME)
      set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/${filename}")
      file(CONFIGURE OUTPUT "${generated}" CONTENT "#include \"perception/workspace.hpp\"\n@contents@" @ONLY)
      list(APPEND runtime_sources "${generated}")
    else()
      list(APPEND runtime_sources "${original}")
    endif()
  endforeach()
  add_library("${runtime}" STATIC ${runtime_sources})
  if(module STREQUAL "vision")
    target_compile_definitions("${runtime}" PRIVATE "PERCEPTION_VISION_INPUT_WORKER=\"${PERCEPTION_ROOT}/tools/vision_input_worker.py\"")
  endif()
  target_include_directories("${runtime}" PRIVATE "${PERCEPTION_ROOT}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/viewer")
  foreach(property IN ITEMS COMPILE_DEFINITIONS COMPILE_OPTIONS INCLUDE_DIRECTORIES LINK_OPTIONS LINK_LIBRARIES)
    get_target_property(value "${PROJECT_NAME}" "${property}")
    if(value)
      if(property STREQUAL "LINK_LIBRARIES")
        if(module STREQUAL "vision")
          list(REMOVE_ITEM value studio_imgui)
          list(APPEND value lidar_viewer_imgui)
        endif()
        target_link_libraries("${runtime}" PRIVATE ${value})
      else()
        set_property(TARGET "${runtime}" APPEND PROPERTY "${property}" "${value}")
      endif()
    endif()
  endforeach()
  if(module STREQUAL "vision" AND APPLE)
    set_target_properties("${runtime}" PROPERTIES OBJCXX_STANDARD 17 OBJCXX_STANDARD_REQUIRED ON)
  endif()
endfunction()

cmake_language(DEFER CALL perception_workspace_target)

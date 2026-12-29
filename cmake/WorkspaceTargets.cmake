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
  include("${PERCEPTION_ROOT}/cmake/WorkspacePageIntegration.cmake")
  include("${PERCEPTION_ROOT}/cmake/StudioWindowIntegration.cmake")
  include("${PERCEPTION_ROOT}/cmake/LidarMappingIntegration.cmake")
  if(PROJECT_NAME STREQUAL "vision_studio")
    set(module vision)
  else()
    set(module lidar)
    include("${PERCEPTION_ROOT}/cmake/PreparedLioIntegration.cmake")
    perception_prepared_lio()
    include("${PERCEPTION_ROOT}/cmake/LidarCameraRgb.cmake")
    perception_camera_color_shader()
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
          [=[    process_.Open(python_, {"-B", perception::ToolsDirectory() / "vision_input_worker.py", root_/"python"},
                  state_/".cache"/"worker.log");]=])
        perception_change(backend [=[  bool busy{};
};
class Backend {]=] [=[  bool busy{};
  bool mapping_resuming{};
  std::optional<std::uint64_t> paused_mapping_generation;
  std::uint64_t prepared_frame_pending{}, prepared_frame_finished{}, prepared_frame_applied{};
};
class Backend {]=])
        perception_change(backend [=[#include <mutex>]=] [=[#include <mutex>
#include <optional>]=])
        perception_change(backend [=[  void Open(const std::string&path,const std::string&scenario="drive") {
    Cancel();]=] [=[  void Open(const std::string&path,const std::string&scenario="drive") {
    if(Get()->prepared_frame_pending)return;
    Cancel();]=])
        perception_change(backend [=[          s.error=error;s.status="Reopen camera data after worker reset";s.source_generation=next_generation;++s.scene_revision;});]=]
          [=[          s.error=error;s.status="Reopen camera data after worker reset";s.source_generation=next_generation;++s.scene_revision;
          if(s.workspace->contains("recording_input")) {
            s.workspace=std::make_shared<Json>(Json::object());s.workspace_pixels.reset();
            s.workspace_width=0;s.workspace_height=0;++s.workspace_revision;
          }
          if(s.prepared_frame_pending)s.prepared_frame_finished=std::exchange(s.prepared_frame_pending,0);});]=])
        perception_change(backend [=[        s.runs=std::make_shared<std::vector<RunView>>();s.source_generation=generation;++s.scene_revision;
      });]=] [=[        s.runs=std::make_shared<std::vector<RunView>>();s.source_generation=generation;++s.scene_revision;
        if(r.meta.contains("workspace"))ApplyWorkspace(s,r);
      });]=])
        perception_change(backend [=[    if(reply.pixels||kind_changed) {]=]
          [=[    if(reply.pixels||kind_changed||(workspace.contains("preview_kind")&&workspace.at("preview_kind")=="live_mapping")) {]=])
        perception_change(backend [=[        ApplyWorkspace(s,reply);
        s.busy=false;s.operation.clear();s.status=action=="mapping_export"?"Map saved":"Workbench result ready";]=]
          [=[        ApplyWorkspace(s,reply);
        if(action=="mapping_open"||action=="mapping_run")s.paused_mapping_generation.reset();
        s.busy=false;s.operation.clear();s.status=action=="mapping_export"?"Map saved":"Workbench result ready";]=])
        perception_change(backend [=[  void RunMapping(const std::string& path,int first_frame,int count) {
    const auto generation=Get()->source_generation;
    if(generation!=generation_)return;
    cancel_=false;
    Enqueue([=] {
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){
        s.busy=true;s.operation="mapping";s.error.clear();s.status="Building 3D map...";
        s.completed=0;s.total=count;
      });
      const auto opened=Rpc({{"op","workbench"},{"action","mapping_open"},{"path",path},
                             {"first_frame",first_frame},{"max_frames",count}});
      if(generation!=generation_)return;
      Publish([&](Snapshot&s){ApplyWorkspace(s,opened);});]=] [=[  static bool CanResumeMapping(const Snapshot& s,const std::string& path,int first_frame,int count) {
    if(s.busy||!s.error.empty()||s.paused_mapping_generation!=s.source_generation||
       s.workspace->value("kind","")!="rgbd_mapping")return false;
    const auto& report=s.workspace->at("report");
    const int processed=report.value("processed_frames",0);
    const auto next=report.find("next_frame");
    return processed>0&&processed<count&&report.value("source_path","")==path&&
      report.value("first_frame",-1)==first_frame&&report.value("last_frame",-1)==first_frame+count-1&&
      next!=report.end()&&next->is_number_integer()&&next->get<int>()==first_frame+processed;
  }
  void RunMapping(const std::string& path,int first_frame,int count,bool resume=false) {
    const auto snapshot=Get();
    const auto generation=snapshot->source_generation;
    const auto workspace_revision=snapshot->workspace_revision;
    if(generation!=generation_||(resume&&!CanResumeMapping(*snapshot,path,first_frame,count)))return;
    cancel_=false;
    Enqueue([=] {
      if(generation!=generation_)return;
      int starting_progress=0;
      if(resume) {
        const auto paused=Get();
        if(paused->workspace_revision!=workspace_revision||!CanResumeMapping(*paused,path,first_frame,count))return;
        starting_progress=paused->workspace->at("report").at("processed_frames").get<int>();
      }
      Publish([&](Snapshot&s){
        s.busy=true;s.operation="mapping";s.error.clear();
        s.status=resume?"Continuing 3D map...":"Building 3D map...";
        s.completed=starting_progress;s.total=count;
        s.mapping_resuming=resume;s.paused_mapping_generation.reset();
      });
      if(!resume) {
        const auto opened=Rpc({{"op","workbench"},{"action","mapping_open"},{"path",path},
                               {"first_frame",first_frame},{"max_frames",count}});
        if(generation!=generation_)return;
        Publish([&](Snapshot&s){ApplyWorkspace(s,opened);});
      }]=])
        perception_change(backend [=[      int processed=0;
      std::string mapping_error;
      try {
        while(processed<count&&!cancel_&&generation==generation_) {
          const auto batch=Rpc({{"op","workbench"},{"action","mapping_advance"},
                                {"frames",std::min(4,count-processed)}});
          const int next=batch.meta.at("processed_frames").get<int>();
          if(next<=processed||next>count)throw std::runtime_error("Mapping progress disagrees with the selected range");
          processed=next;
          Publish([&](Snapshot&s){s.completed=processed;});]=] [=[      int processed=starting_progress;
      auto last_preview=std::chrono::steady_clock::time_point{};
      std::string mapping_error;
      try {
        while(processed<count&&!cancel_&&generation==generation_) {
          const auto time=std::chrono::steady_clock::now();
          const bool preview=processed==0||time-last_preview>=std::chrono::milliseconds(250);
          const int batch_size=processed==0?1:std::min(4,count-processed);
          const auto batch=Rpc({{"op","workbench"},{"action","mapping_advance"},
                                {"frames",batch_size},{"preview",preview},{"input_preview",preview}});
          if(generation!=generation_)return;
          const int next=batch.meta.at("processed_frames").get<int>();
          if(next<=processed||next>count)throw std::runtime_error("Mapping progress disagrees with the selected range");
          processed=next;
          Publish([&](Snapshot&s){
            if(batch.meta.contains("workspace"))ApplyWorkspace(s,batch);
            s.completed=processed;
          });
          if(preview)last_preview=std::chrono::steady_clock::now();]=])
        perception_change(backend [=[        else if(cancel_&&s.completed<s.total)
          s.status=s.completed?"Mapping stopped. Partial map ready.":"Mapping stopped before the first frame";]=]
          [=[        else if(cancel_&&s.completed<s.total) {
          if(s.completed>0)s.paused_mapping_generation=generation;
          s.status=s.completed?"Mapping stopped. Partial map ready.":"Mapping stopped before the first frame";
        }]=])
        perception_change(backend [=[        s.busy=false;s.operation.clear();s.error=mapping_error;]=]
          [=[        s.busy=false;s.mapping_resuming=false;s.operation.clear();s.error=mapping_error;]=])
        perception_change(backend [=[  void Calibration(const std::string&path) {]=] [=[  // Camera pixels and the scene are committed in one snapshot.
  void OpenPreparedFrame(perception::PreparedVisionFrameRequest request) {
    const auto generation=++generation_;
    Publish([&](Snapshot& s) {
      s.prepared_frame_pending=request.id;s.busy=true;s.operation="prepared_frame";
      s.error.clear();s.status="Opening recording frame...";
    });
    Enqueue([this,request=std::move(request),generation] {
      try {
        if(generation!=generation_)throw TransportFailure("Camera source changed during the recording frame request");
        Publish([](Snapshot& s){s.busy=true;s.operation="prepared_frame";s.status="Opening recording frame...";});
        Json command={{"op","prepared_frame"},{"path",request.image.u8string()}};
        if(!request.scene.empty()) {
          const auto& identity=request.label_identity.value();
          command["scene"]=request.scene.u8string();
          command["scene_identity"]={{"scene_id",identity.token},{"timestamp_ns",identity.timestamp_ns},
            {"timestamp_domain",identity.timestamp_domain},{"frame_id",identity.coordinates},{"units","meters"}};
        }
        const auto reply=Rpc(command);
        const auto object=[&](const char* key) {
          const auto found=reply.meta.find(key);
          return found!=reply.meta.end()&&found->is_object();
        };
        if(!reply.pixels||!object("source")||!object("frame")||!object("workspace"))
          throw TransportFailure("Invalid prepared frame from camera worker");
        if(generation!=generation_)throw TransportFailure("Camera source changed during the recording frame request");
        Publish([&](Snapshot& s) {
          s.source=reply.meta.at("source");s.frame=reply.meta.at("frame");s.pixels=reply.pixels;
          s.workspace=std::make_shared<Json>(reply.meta.at("workspace"));s.workspace_pixels.reset();
          s.workspace_width=0;s.workspace_height=0;++s.workspace_revision;
          s.runs=std::make_shared<std::vector<RunView>>();s.event_log=Json::array();s.alignment=Json::object();
          s.completed=0;s.total=0;s.index=s.frame.value("index",0);s.frame_ticket=0;
          s.source_generation=generation;++s.image_revision;++s.scene_revision;
          s.prepared_frame_pending=0;s.prepared_frame_finished=request.id;s.prepared_frame_applied=request.id;
          s.busy=false;s.operation.clear();s.error.clear();s.status="Ready";
        });
      } catch(const TransportFailure&) {
        throw;
      } catch(const std::exception& error) {
        auto rejected=generation;
        generation_.compare_exchange_strong(rejected,generation-1);
        Publish([&](Snapshot& s) {
          s.prepared_frame_pending=0;s.prepared_frame_finished=request.id;
          s.busy=false;s.operation.clear();s.error=error.what();s.status="Could not open recording frame";
        });
      }
    });
  }
  void Calibration(const std::string&path) {]=])
        file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/perception/backend.hpp"
          CONTENT "#include \"perception/runtime_paths.hpp\"\n@backend@" @ONLY)
        include("${PERCEPTION_ROOT}/cmake/VisionDatasetGuideIntegration.cmake")
        perception_vision_dataset_guide(contents)
        include("${PERCEPTION_ROOT}/cmake/StartExamplesIntegration.cmake")
        perception_vision_start_examples(contents)
        include("${PERCEPTION_ROOT}/cmake/VisionMappingControls.cmake")
        perception_vision_mapping_controls(contents)
        perception_change(contents [=[  if(path.empty())return;
  u.playing=false;
  u.route_dataset=true;]=] [=[  if(path.empty()||s.prepared_frame_pending||perception::PreparedVisionFrameRequestPending())return;
  try {
    if(perception::TryOpenStaticResult(std::filesystem::u8path(path))) {
      u.playing=false;
      u.open_data_panel=false;
      u.settings_error.clear();
      return;
    }
  } catch(const std::exception& problem) {
    u.settings_error=problem.what();
    return;
  }
  u.playing=false;
  u.route_dataset=true;]=])
        perception_change(contents [=[      glfwPollEvents();auto state=backend.Get();const auto&s=*state;const auto download=downloader.Get();]=]
          [=[      glfwPollEvents();auto state=backend.Get();const auto&s=*state;const auto download=downloader.Get();
      if(perception::CompletePreparedVisionFrameRequest(s.prepared_frame_finished,
          s.prepared_frame_finished==s.prepared_frame_applied)) {
        perception::ReturnToNativeWorkspace();
        ShowInputIn(u,7,0);
        u.work_show_input=false;u.work_show_preview=false;u.open_data_panel=false;u.route_dataset=false;
        u.playing=false;u.needs_frame=false;
      }
      if(!s.busy) {
        if(auto requested=perception::TakePreparedVisionFrameRequest()) {
          backend.OpenPreparedFrame(std::move(*requested));
          continue;
        }
      }]=])
        perception_change(contents "int main(int argc,char**argv)" "int RunVisionWorkspace(int argc,char**argv)")
        perception_change(contents [=[          } else backend.Workbench(scene_input.empty()?Json{{"action","scene_demo"}}:Json{{"action","scene_open"},{"path",scene_input}});]=]
          [=[          } else if(scene_input.empty())backend.Workbench({{"action","scene_demo"}});
          else backend.Workbench({{"action","scene_open"},{"path",scene_input},
            {"recording_scene",perception::IsPreparedVisionSceneInput(std::filesystem::u8path(input),std::filesystem::u8path(scene_input))}});]=])
        perception_change(contents "Text(\"VISION STUDIO\");"
          "perception::DrawWorkspaceSwitch(perception::Workspace::Vision, s.busy || s.prepared_frame_pending);")
        perception_vision_workspace_pages(contents)
        perception_change(contents "s.Colors[ImGuiCol_TextDisabled]={.56f,.64f,.73f,1};"
          "s.Colors[ImGuiCol_TextDisabled]={.56f,.64f,.73f,1};\n  perception::ApplyWorkspaceControlStyle(s, perception::Workspace::Vision);")
        perception_change(contents "  ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});\n  const bool clicked=ImGui::Button(label,size);\n  ImGui::PopStyleColor();\n  return clicked;"
          "  return perception::PrimaryAction(label,size.x,size.y);")
        perception_change(contents "glfwCreateWindow(1540,920,\"Vision Studio\",nullptr,nullptr)"
          "perception::CreateWindow(1540,920)")
        perception_change(contents "glfwDestroyWindow(window);" "perception::ReleaseWorkspaceImages(); glfwDestroyWindow(window);")
        perception_change(contents "glfwTerminate();" "perception::ReleaseGraphics();")
        perception_vision_studio_window(contents)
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
        perception_lidar_workspace_pages(contents)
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
        perception_lidar_studio_window(contents)
        perception_camera_color_viewer(contents)
      endif()
      get_filename_component(filename "${source}" NAME)
      set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/${filename}")
      file(CONFIGURE OUTPUT "${generated}" CONTENT "#include \"perception/workspace.hpp\"\n@contents@" @ONLY)
      if(module STREQUAL "lidar" AND source STREQUAL "src/viewer/viewer_app.cpp")
        set_property(SOURCE "${generated}" APPEND PROPERTY INCLUDE_DIRECTORIES "${PERCEPTION_LIDAR_UI_INCLUDE}")
      endif()
      list(APPEND runtime_sources "${generated}")
    elseif(module STREQUAL "lidar" AND source STREQUAL "src/viewer/panels/mapping_ui.cpp")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
      file(READ "${original}" contents)
      perception_lidar_mapping_entry_points(contents)
      set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/mapping_ui.cpp")
      file(CONFIGURE OUTPUT "${generated}" CONTENT "#include \"perception/lidar_session.hpp\"\n@contents@" @ONLY)
      set_property(SOURCE "${generated}" APPEND PROPERTY INCLUDE_DIRECTORIES "${PERCEPTION_LIDAR_UI_INCLUDE}")
      list(APPEND runtime_sources "${generated}")
    elseif(module STREQUAL "lidar" AND source STREQUAL "src/viewer/panels/benchmark_ui.cpp")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
      file(READ "${original}" contents)
      perception_lidar_benchmark_page(contents)
      set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/benchmark_ui.cpp")
      file(CONFIGURE OUTPUT "${generated}" CONTENT "#include \"perception/workspace.hpp\"\n#include <utility>\n@contents@" @ONLY)
      set_property(SOURCE "${generated}" APPEND PROPERTY INCLUDE_DIRECTORIES "${PERCEPTION_LIDAR_UI_INCLUDE}")
      list(APPEND runtime_sources "${generated}")
    elseif(module STREQUAL "lidar" AND source STREQUAL "src/viewer/panels/training_ui.cpp")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
      file(READ "${original}" contents)
      perception_lidar_training_inline(contents)
      set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/training_ui.cpp")
      file(CONFIGURE OUTPUT "${generated}" CONTENT "@contents@" @ONLY)
      set_property(SOURCE "${generated}" APPEND PROPERTY INCLUDE_DIRECTORIES "${PERCEPTION_LIDAR_UI_INCLUDE}")
      list(APPEND runtime_sources "${generated}")
    else()
      list(APPEND runtime_sources "${original}")
    endif()
  endforeach()
  add_library("${runtime}" STATIC ${runtime_sources})
  if(module STREQUAL "lidar")
    perception_lidar_mapping_header("${CMAKE_CURRENT_SOURCE_DIR}/include/lidar_viewer/mapping_ui.hpp"
      "${PERCEPTION_LIDAR_UI_INCLUDE}/lidar_viewer/mapping_ui.hpp")
    perception_lidar_detail_headers("${CMAKE_CURRENT_SOURCE_DIR}/include/lidar_viewer"
      "${PERCEPTION_LIDAR_UI_INCLUDE}/lidar_viewer")
  endif()
  target_include_directories("${runtime}" PRIVATE "${PERCEPTION_ROOT}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/viewer"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/viewer/panels")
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

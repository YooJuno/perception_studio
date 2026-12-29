function(perception_vision_studio_window source)
  string(PREPEND ${source} "#include \"perception/hangul_font.hpp\"\n")
  perception_change(${source} [=[#ifdef _WIN32
    const auto korean_font=EnvironmentPath("WINDIR")/"Fonts"/"malgun.ttf";
    if(std::filesystem::is_regular_file(korean_font)) {
      ImFontConfig fallback;
      fallback.MergeMode=true;
      if(io.Fonts->Fonts.empty())io.Fonts->AddFontDefault();
      io.Fonts->AddFontFromFileTTF(korean_font.u8string().c_str(),16.f,&fallback,io.Fonts->GetGlyphRangesKorean());
    }
#endif]=] [=[    perception::MergeHangulFont(16.f);]=])
  string(FIND "${${source}}" "  const float examples_x=" start)
  string(FIND "${${source}}" "  if(perception::WorkspacePageActive()) return;" finish)
  if(start LESS 0 OR finish LESS_EQUAL start)
    message(FATAL_ERROR "Camera navigation changed upstream")
  endif()
  string(SUBSTRING "${${source}}" 0 ${start} before)
  string(SUBSTRING "${${source}}" ${finish} -1 after)
  set(${source} "${before}  using perception::StudioView;\n  perception::DrawStudioNavigation(examples ? StudioView::Examples : mapping ? StudioView::CameraMapping :\n    research ? StudioView::Models : StudioView::Camera);\n  ImGui::Separator();\n${after}")
  perception_change(${source} "glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,2);" "glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);")
  perception_change(${source} [=[    if(!window){perception::ReleaseGraphics();throw std::runtime_error("Cannot create OpenGL 3.2 window");}]=]
    [=[    if(!window){glfwTerminate();throw std::runtime_error("Cannot create OpenGL 3.3 window");}]=])
  perception_change(${source} [=[    IMGUI_CHECKVERSION();ImGui::CreateContext();auto&io=ImGui::GetIO();io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;]=]
    [=[    const bool first_interface=!ImGui::GetCurrentContext();
    if(first_interface) {
    IMGUI_CHECKVERSION();ImGui::CreateContext();auto&io=ImGui::GetIO();io.ConfigFlags|=ImGuiConfigFlags_NavEnableKeyboard;]=])
  perception_change(${source} [=[    Theme();ImGui_ImplGlfw_InitForOpenGL(window,true);ImGui_ImplOpenGL3_Init("#version 150");]=]
    [=[    if(!ImGui_ImplGlfw_InitForOpenGL(window,false)||!ImGui_ImplOpenGL3_Init("#version 150"))
      throw std::runtime_error("Failed to initialize the camera interface");
    }
    ImGui::GetStyle()=ImGuiStyle{};
    Theme();
    const auto camera_style=ImGui::GetStyle();
    auto&io=ImGui::GetIO();]=])
  perception_change(${source} [=[    const auto imgui_settings = (paths.state / ".cache" / "imgui.ini").u8string();
    if (paths.packaged) io.IniFilename = imgui_settings.c_str();]=]
    [=[    static const auto imgui_settings = (paths.state / ".cache" / "imgui.ini").u8string();
    if (first_interface && paths.packaged) io.IniFilename = imgui_settings.c_str();]=])
  perception_change(${source} [=[    glfwSetWindowUserPointer(window,&drop);
    glfwSetDropCallback(window,[](GLFWwindow*w,int count,const char**paths) {]=]
    [=[    const auto bind_input=[&] {
    glfwSetWindowUserPointer(window,&drop);
    glfwSetDropCallback(window,[](GLFWwindow*w,int count,const char**paths) {]=])
  perception_change(${source} [=[      OpenDataset(context.ui,context.backend,*context.backend.Get(),paths[0],-1,{},feature);
    });
    u.avm_calibration]=] [=[      OpenDataset(context.ui,context.backend,*context.backend.Get(),paths[0],-1,{},feature);
    });
    };
    u.avm_calibration]=])
  perception_change(${source} [=[    while(!glfwWindowShouldClose(window)) {
      glfwPollEvents();auto state=backend.Get();const auto&s=*state;const auto download=downloader.Get();]=]
    [=[    perception::RunWorkspaceFrames(perception::Workspace::Vision,bind_input,[&] {
      ImGui::GetStyle()=camera_style;
      io.FontGlobalScale=1.f;
      glfwPollEvents();
      using perception::StudioView;
      if(const auto view=perception::TakeStudioViewRequest(perception::Workspace::Vision)) {
        u.playing=false;
        if(*view==StudioView::Examples)u.page=kExamplesPage;
        else if(*view==StudioView::Models)u.page=5;
        else if(*view==StudioView::CameraMapping)u.page=7;
        else if(IsSurround(*backend.Get()))ShowInputIn(u,6,3);
        else u.page=0;
      }
      auto state=backend.Get();const auto&s=*state;const auto download=downloader.Get();
      if(!s.busy && perception::TakeStudioSessionRequest(perception::Workspace::Vision)) {
        try {
          const auto args=perception::WorkspaceSessionInput(perception::Workspace::Vision);
          if(args.size()>=2) {
            const bool has_scene=args.size()>=4&&args[2]=="--scene";
            OpenDataset(u,backend,s,args[1],has_scene?7:0);
            if(has_scene) backend.Workbench({{"action","scene_open"},{"path",args[3]},
              {"recording_scene",perception::IsPreparedVisionSceneInput(std::filesystem::u8path(args[1]),std::filesystem::u8path(args[3]))}});
            return;
          }
        } catch(const std::exception& problem) { u.settings_error=problem.what(); }
      }]=])
  perception_change(${source} "          backend.OpenPreparedFrame(std::move(*requested));\n          continue;"
    "          backend.OpenPreparedFrame(std::move(*requested));\n          return;")
  perception_change(${source} "        u.download_feature.reset();\n        continue;"
    "        u.download_feature.reset();\n        return;")
  perception_change(${source} [=[      glfwSwapBuffers(window);
    }
    renderer.reset();ImGui_ImplOpenGL3_Shutdown();ImGui_ImplGlfw_Shutdown();ImGui::DestroyContext();
    perception::ReleaseWorkspaceImages(); glfwDestroyWindow(window);perception::ReleaseGraphics();return 0;]=]
    [=[      glfwSwapBuffers(window);
    });
    return 0;]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_studio_window source)
  string(PREPEND ${source} "#include \"perception/hangul_font.hpp\"\n#include \"perception/lidar_input.hpp\"\n")
  string(APPEND ${source} [=[

std::vector<FrameHandle> perception::ResolveNativeLidarInput(const LidarInput& input)
{
  if (input.inspect_samples) return lidar_viewer::ResolveDatasetFrames(input.path,nullptr,true);
  const auto topic = input.points_topic.empty() ? "/b2/points" : input.points_topic;
  return ResolveViewerInput(input.path,topic,input.imu_topic);
}
]=])
  perception_change(${source} [=[  const char * cjk = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc";
  if (fs::exists(cjk)) {
    ImFontConfig merged;
    merged.MergeMode = true;
    io.Fonts->AddFontFromFileTTF(cjk, 17.f * state.font_raster_scale, &merged, io.Fonts->GetGlyphRangesKorean());
  }]=] [=[    perception::MergeHangulFont(17.f * state.font_raster_scale);]=])
  perception_change(${source} [=[  lidar_viewer::ExampleKind example_kind{lidar_viewer::ExampleKind::Velodyne30};]=]
    [=[  lidar_viewer::ExampleKind example_kind{lidar_viewer::ExampleKind::Velodyne30};
  bool mapping_example{};]=])
  perception_change(${source} [=[      if(perception::WorkspacePageActive("LiDAR recordings")) perception::ReturnToNativeWorkspace();]=]
    [=[      if(perception::WorkspacePageActive("LiDAR recordings"))
        perception::OpenStudioView(state.mapping_example ? perception::StudioView::Mapping : perception::StudioView::PointClouds);]=])
  perception_change(${source} [=[  if(ImGui::Button(failed ? "Retry" : saved ? "Open saved recording" : "Download and open",{200*scale,0})) StartDrivingExample(state);]=]
    [=[  const bool timed_input=state.mapping_example && current.HasLivoxMotion();
  const auto* open_label=failed ? "Retry" : saved ? timed_input && !info.point_timing_ready ? "Prepare LIO input" : "Open saved recording" :
    timed_input ? "Download LIO recording" : "Download and open";
  if(ImGui::Button(open_label,{200*scale,0})) StartDrivingExample(state,timed_input);]=])
  perception_change(${source} "  if(saved && current.HasLivoxMotion() && !info.point_timing_ready) {"
    "  if(saved && !timed_input && current.HasLivoxMotion() && !info.point_timing_ready) {")
  string(FIND "${${source}}" "    if (studio.current_index < studio.frames.size())" start)
  string(FIND "${${source}}" "  const float help_width" finish)
  if(start LESS 0 OR finish LESS_EQUAL start)
    message(FATAL_ERROR "Point cloud navigation changed upstream")
  endif()
  string(SUBSTRING "${${source}}" 0 ${start} before)
  string(SUBSTRING "${${source}}" ${finish} -1 after)
  set(${source} "${before}  if (studio.current_index < studio.frames.size() && !GeometryPending(studio))\n    perception::SyncPreparedLidarFrame(studio.frames[studio.current_index],studio.current_index);\n  using perception::StudioView;\n  perception::DrawStudioNavigation(studio.page==StudioPage::Mapping ? StudioView::Mapping :\n    studio.page==StudioPage::Training ? StudioView::Training :\n    studio.page==StudioPage::Samples ? StudioView::Samples : StudioView::PointClouds);\n${after}")
  perception_change(${source} [=[int RunViewer(int argc, char ** argv)]=] [=[void OpenPreparedViewerInput(ViewerState& studio)
{
  if (studio.live.Active() || DatasetInputBusy(studio))
    throw std::runtime_error("Disconnect live input or wait for the active recording operation.");
  auto scene=perception::PreparedLidarScene();
  auto frame=scene ? std::nullopt : perception::PreparedLidarFrame();
  if (!scene && !frame) {
    const auto args=perception::WorkspaceSessionInput(perception::Workspace::Lidar);
    if (!args.empty()) OpenInputPath(studio,fs::u8path(args.front()));
    return;
  }
  const std::size_t selected=scene ? scene->selected : 0;
  auto frames=scene ? std::move(scene->frames) : std::vector<FrameHandle>{std::move(*frame)};
  if (selected==studio.current_index && frames.size()==studio.frames.size() &&
      frames.at(selected).path==studio.frames.at(selected).path) return;
  auto first=LoadFrame(frames.at(selected));
  if (studio.frame_reader) studio.frame_reader->CancelPending();
  CancelGeometry(studio);
  studio.prefetch_future={};studio.prefetched_index.reset();
  studio.requested_frame.reset();studio.manual_frame_target.reset();
  studio.frame_cache.clear();studio.frame_cache_order.clear();
  studio.current_bag_source.reset();studio.loaded_source_path.clear();
  studio.frames=std::move(frames);
  const auto profile=perception::PreparedLidarProfile().value_or("rosbag");
  if (studio.dataset_profile!=profile) { studio.dataset_profile=profile;LoadSettings(studio); }
  ResetTracking(studio,/*new_sequence=*/true);
  studio.is_playing=false;studio.live_mode=false;studio.alignment_initialized=false;
  ++studio.input_revision;
  studio.file_groups.clear();
  if (scene)studio.file_groups.push_back({scene->manifest,scene->name,0,studio.frames.size()-1});
  else BuildFileGroups(studio);
  studio.input_fps_estimate=scene && scene->frames_per_second > 0 ? std::optional<double>{scene->frames_per_second} : EstimateInputFps(studio);
  SyncPlaybackFpsToInput(studio);
  StoreFrameInCache(studio,selected,std::move(first));
  LoadFrameByIndex(studio,selected);
  studio.fit_view_requested=true;
  studio.ui_error.clear();
}

int RunViewer(int argc, char ** argv)]=])
  perception_change(${source} [=[    if (!window) {
      perception::ReleaseGraphics();
      throw std::runtime_error("Failed to create GLFW window");
    }]=] [=[    if (!window) {
      glfwTerminate();
      throw std::runtime_error("Failed to create GLFW window");
    }]=])
  perception_change(${source} [=[    } else if (prepared_scene) {
      state.frames = std::move(prepared_scene->frames);
    } else if (prepared_frame) {
      state.frames.push_back(std::move(*prepared_frame));]=] [=[    } else if (prepared_scene) {
      input_path=prepared_scene->frames.at(prepared_scene->selected).path;
      state.frames = std::move(prepared_scene->frames);
    } else if (prepared_frame) {
      input_path=prepared_frame->path;
      state.frames.push_back(std::move(*prepared_frame));]=])
  perception_change(${source} [=[      perception::ReleaseWorkspaceImages(); glfwDestroyWindow(window);
      perception::ReleaseGraphics();
      throw std::runtime_error("Failed to initialize GLEW");]=] [=[      throw std::runtime_error("Failed to initialize GLEW");]=])
  perception_change(${source} [=[void ConfigureInterface(GLFWwindow * window, ViewerState & state)
{
  IMGUI_CHECKVERSION();]=] [=[void ConfigureInterface(GLFWwindow * window, ViewerState & state)
{
  if (ImGui::GetCurrentContext()) return;
  IMGUI_CHECKVERSION();]=])
  perception_change(${source} "ImGui_ImplGlfw_InitForOpenGL(window, true)" "ImGui_ImplGlfw_InitForOpenGL(window, false)")
  perception_change(${source} [=[    glfwSetWindowUserPointer(window, &state);
    glfwSetMouseButtonCallback(window, MouseButtonCallback);]=] [=[    const auto bind_input=[&] {
    glfwSetWindowUserPointer(window, &state);
    glfwSetMouseButtonCallback(window, MouseButtonCallback);]=])
  perception_change(${source} [=[    glfwSetDropCallback(window,DropCallback);
    ConfigureInterface(window, state);]=] [=[    glfwSetDropCallback(window,DropCallback);
    };
    ConfigureInterface(window, state);]=])
  perception_change(${source} [=[    if (perception::TakeLidarExamplesRequest()) {
      state.open_data_panel = true;
      state.open_data_examples = true;
    }
    glfwGetCursorPos]=] [=[    glfwGetCursorPos]=])
  perception_change(${source} [=[    auto & studio=state;
    while (!glfwWindowShouldClose(window)) {
      const bool dataset_page]=] [=[    auto & studio=state;
    perception::RunWorkspaceFrames(perception::Workspace::Lidar,bind_input,[&] {
      using perception::StudioView;
      if (perception::TakeLidarExamplesRequest()) {
        studio.open_data_panel=true;studio.open_data_examples=true;
        const bool lio=perception::TakeElevatorLioExamplesRequest();
        if (!studio.example_pending && !studio.example_removing) {
          studio.mapping_example=lio;
          if (lio && std::string_view(lidar_viewer::DrivingExample(studio.example_kind).dataset)!="Elevator-LIO") {
            studio.example_kind=lidar_viewer::ExampleKind::Mid360Office5;
            studio.example_dataset.reset();studio.example_cache_kind.reset();studio.example_cache_info={};
          }
        }
      }
      if (const auto view=perception::TakeStudioViewRequest(perception::Workspace::Lidar)) {
        const auto page=*view==StudioView::Mapping ? StudioPage::Mapping :
          *view==StudioView::Training ? StudioPage::Training :
          *view==StudioView::Samples ? StudioPage::Samples : StudioPage::Scans;
        SelectStudioPage(studio,page);
      }
      if (perception::TakeStudioSessionRequest(perception::Workspace::Lidar)) {
        try { OpenPreparedViewerInput(studio); }
        catch (const std::exception& problem) { studio.ui_error=problem.what(); }
      }
      const bool dataset_page]=])
  perception_change(${source} [=[        glfwWaitEventsTimeout(.05);
        continue;
      }]=] [=[        glfwWaitEventsTimeout(.05);
        return;
      }]=])
  perception_change(${source} [=[      BuildViewerInterface(state, window);
      const bool canvas_visible = studio.page == StudioPage::Scans || studio.page == StudioPage::Samples;]=]
    [=[      BuildViewerInterface(state, window);
      const bool canvas_visible = !perception::WorkspacePageActive() &&
        (studio.page == StudioPage::Scans || studio.page == StudioPage::Samples);]=])
  perception_change(${source} [=[      if (remaining>0) glfwWaitEventsTimeout(remaining);
    }

    if(studio.point_review)]=] [=[      if (remaining>0) glfwWaitEventsTimeout(remaining);
    });

    if(studio.point_review)]=])
  perception_change(${source} [=[    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    perception::ReleaseWorkspaceImages(); glfwDestroyWindow(window);
    perception::ReleaseGraphics();
    return 0;]=] [=[    return 0;]=])
  perception_change(${source} [=[      if(state->studio_parent) SelectStudioPage(*state,StudioPage::Scans);else glfwSetWindowShouldClose(window, GLFW_TRUE);break;]=]
    [=[      if(state->studio_parent) SelectStudioPage(*state,StudioPage::Scans);
      break;]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

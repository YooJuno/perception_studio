function(perception_vision_workspace_pages source)
  perception_change(${source} [=[void ShowDatasetPicker(Ui& u,DatasetPurpose purpose,bool show_examples) {
  u.open_feature_guide=false;]=] [=[void ShowDatasetPicker(Ui& u,DatasetPurpose purpose,bool show_examples) {
  perception::OpenWorkspacePage("Camera datasets");
  u.open_feature_guide=false;]=])
  perception_change(${source} [=[    u.open_feature_guide=!u.open_feature_guide;
    if(u.open_feature_guide)u.open_data_panel=false;]=] [=[    u.open_feature_guide=true;
    u.open_data_panel=false;
    perception::OpenWorkspacePage("Dataset tools");]=])
  perception_change(${source} [=[    u.open_feature_guide=guide_view;]=] [=[    u.open_feature_guide=guide_view;
    if(guide_view)perception::OpenWorkspacePage("Dataset tools");
    else if(u.open_data_panel)perception::OpenWorkspacePage("Camera datasets");]=])
  perception_change(${source} [=[  if(tab("Camera",!examples&&!mapping&&!research)) {
    if(IsSurround(s))ShowInputIn(u,6,3);]=] [=[  if(tab("Camera",!perception::WorkspacePageActive()&&!examples&&!mapping&&!research)) {
    perception::ReturnToNativeWorkspace();
    if(IsSurround(s))ShowInputIn(u,6,3);]=])
  perception_change(${source} [=[  if(tab("Mapping",mapping)&&!mapping) {
    u.page=7;]=] [=[  if(tab("Mapping",mapping&&!perception::WorkspacePageActive())) {
    perception::ReturnToNativeWorkspace();
    u.page=7;]=])
  perception_change(${source} [=[  if(tab("Research",research)&&!research) {
    u.page=5;]=] [=[  if(tab("Research",research&&!perception::WorkspacePageActive())) {
    perception::ReturnToNativeWorkspace();
    u.page=5;]=])
  perception_change(${source} [=[  if(tab("Examples",examples)) {
    u.page=kExamplesPage;]=] [=[  if(tab("Examples",examples&&!perception::WorkspacePageActive())) {
    perception::ReturnToNativeWorkspace();
    u.page=kExamplesPage;]=])
  perception_change(${source} [=[  ImGui::Separator();

  if(u.page==1||u.page==7||u.page==3) {]=] [=[  ImGui::Separator();
  if(perception::WorkspacePageActive()) return;

  if(u.page==1||u.page==7||u.page==3) {]=])
  perception_change(${source} [=[      const float body=std::max(120.f,ImGui::GetContentRegionAvail().y-footer);
      ImGui::BeginChild("Body",{0,body},false);
      if(u.page==2)Research(u,catalog);]=] [=[      const float body=std::max(1.f,ImGui::GetContentRegionAvail().y-
                                (perception::WorkspacePageActive()?0.f:footer));
      ImGui::BeginChild("Body",{0,body},false);
      const bool tool_page=perception::DrawWorkspacePage(perception::Workspace::Vision,s.busy||s.prepared_frame_pending);
      if(perception::BeginWorkspacePage("Camera datasets")) {
        u.open_data_panel=true;
        DatasetLibrary(u,backend,s,settings,downloader,download,datasets);
        if(!u.open_data_panel)perception::ReturnToNativeWorkspace();
        perception::EndWorkspacePage();
        u.playing=false;
      } else if(perception::BeginWorkspacePage("Dataset tools")) {
        u.open_feature_guide=true;
        DatasetFeatureGuide(u,backend,s,datasets);
        if(!u.open_feature_guide)perception::CloseWorkspacePage();
        perception::EndWorkspacePage();
        u.playing=false;
      } else if(tool_page) {
        perception::DrawWorkspacePageFallback();
        u.playing=false;
      }
      else if(u.page==2)Research(u,catalog);]=])
  perception_change(${source} [=[      DatasetBar(u,s,datasets,download);
      if(has_timeline)PlaybackTransport(u,backend,s);
      else u.playing=false;
      if(!s.error.empty())ImGui::TextColored({1,.48f,.43f,1},"%s",s.error.c_str());
      else if(s.busy)Muted(s.status);]=] [=[      if(!tool_page) {
        DatasetBar(u,s,datasets,download);
        if(has_timeline)PlaybackTransport(u,backend,s);
        else u.playing=false;
        if(!s.error.empty())ImGui::TextColored({1,.48f,.43f,1},"%s",s.error.c_str());
        else if(s.busy)Muted(s.status);
      }]=])
  string(FIND "${${source}}" "      if(u.open_feature_guide) {" panels_start REVERSE)
  string(FIND "${${source}}" "      ImGui::Render();int w=0,h=0;" panels_end)
  if(panels_start LESS 0 OR panels_end LESS_EQUAL panels_start)
    message(FATAL_ERROR "Vision auxiliary panel locations changed upstream")
  endif()
  string(SUBSTRING "${${source}}" 0 ${panels_start} before_panels)
  string(SUBSTRING "${${source}}" ${panels_end} -1 after_panels)
  set(${source} "${before_panels}      if(!perception::WorkspacePageActive(\"Camera datasets\"))u.open_data_panel=false;\n      if(!perception::WorkspacePageActive(\"Dataset tools\"))u.open_feature_guide=false;\n${after_panels}")
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_workspace_pages source)
  perception_change(${source} [=[    if(state.loading_bag_source) state.input_load_autoplay=true;
    state.open_data_panel=false;
    std::cout<<"Example ready | cached "]=] [=[    if(state.loading_bag_source) {
      state.input_load_autoplay=true;
      if(perception::WorkspacePageActive("LiDAR recordings")) perception::ReturnToNativeWorkspace();
    }
    state.open_data_panel=false;
    std::cout<<"Example ready | cached "]=])
  perception_change(${source} [=[void KeyCallback(GLFWwindow * window, int key, int, int action, int mods)
{
  if (action != GLFW_PRESS && action != GLFW_REPEAT) return;]=]
    [=[void KeyCallback(GLFWwindow * window, int key, int, int action, int mods)
{
  if (perception::WorkspacePageActive()) return;
  if (action != GLFW_PRESS && action != GLFW_REPEAT) return;]=])
  perception_change(${source} [=[  BuildViewerHeader(state,studio,dataset_input);
  if (studio.page == StudioPage::Samples || studio.page == StudioPage::Training) BuildDatasetBar(state,studio);]=] [=[  BuildViewerHeader(state,studio,dataset_input);
  const bool workspace_busy = studio.live_stats.record_busy || studio.live_stats.recording || studio.export_future.valid() ||
    studio.detector_setup_progress.Active() || (studio.training_workspace && studio.training_workspace->Running());
  if (perception::DrawLidarWorkspacePage(layout.header.y + layout.header.h, workspace_busy, [&] {
      if (!state.review_window) BuildOpenData(studio,s);
      BuildFolderPicker(state);
      BuildLiveDialog(state);
      BuildRoiExportDialog(state);
      BuildDatasetReviewDialog(state);
      BuildBagTopicChoice(state,s);
      BuildExampleDetails(studio,s);
      BuildAppSettings(studio,s);
      if ((studio.open_benchmark || perception::WorkspacePageActive("Perception benchmark")) && !studio.benchmark_workspace)
        studio.benchmark_workspace = std::make_unique<lidar_viewer::BenchmarkWorkspace>();
      if (studio.benchmark_workspace) studio.benchmark_workspace->Draw(studio.open_benchmark,s);
    })) return;
  if (studio.page == StudioPage::Samples || studio.page == StudioPage::Training) BuildDatasetBar(state,studio);]=])
  perception_change(${source} [=[      SelectStudioPage(state,StudioPage::Scans);
    TraceUi("review_back");]=] [=[      { perception::ReturnToNativeWorkspace(); SelectStudioPage(state,StudioPage::Scans); }
    TraceUi("review_back");]=])
  perception_change(${source} [=[      SelectStudioPage(state,StudioPage::Mapping);
    TraceUi("open_mapping");]=] [=[      { perception::ReturnToNativeWorkspace(); SelectStudioPage(state,StudioPage::Mapping); }
    TraceUi("open_mapping");]=])
  perception_change(${source} [=[  if (action("##DatasetWorkspace",UiIcon::Folder,"Dataset",dataset,true) && !dataset)
    SelectStudioPage(state,StudioPage::Samples);]=] [=[  if (action("##DatasetWorkspace",UiIcon::Folder,"Dataset",dataset && !perception::WorkspacePageActive(),true)) {
    perception::ReturnToNativeWorkspace();
    if (!dataset) SelectStudioPage(state,StudioPage::Samples);
  }]=])
  perception_change(${source} [=[    if (action("##ViewerWorkspace",UiIcon::Cloud,"Scan Viewer",studio.page == StudioPage::Scans,true))]=]
    [=[    if (action("##ViewerWorkspace",UiIcon::Cloud,"Scan Viewer",studio.page == StudioPage::Scans && !perception::WorkspacePageActive(),true))]=])
  perception_change(${source} [=[    if (action("##Mapping",UiIcon::Box,"Mapping",studio.page == StudioPage::Mapping,true))]=]
    [=[    if (action("##Mapping",UiIcon::Box,"Mapping",studio.page == StudioPage::Mapping && !perception::WorkspacePageActive(),true))]=])
  perception_change(${source} [=[  if (action("##ApplicationSettings", UiIcon::Settings, "Settings", studio.open_app_settings, true))
    studio.open_app_settings = !studio.open_app_settings;]=]
    [=[  const bool settings = perception::WorkspacePageActive("Application settings");
  if (action("##ApplicationSettings", UiIcon::Settings, "Settings", settings, true)) {
    if (settings) perception::CloseWorkspacePage();
    else studio.open_app_settings = true;
  }]=])
  perception_change(${source} [=[  if (!studio.open_app_settings) return;
  ImGui::SetNextWindowPos({ImGui::GetIO().DisplaySize.x-16*s,70*s},ImGuiCond_Always,{1,0});
  ImGui::SetNextWindowSize({350*s,0});
  ImGui::Begin("Application settings",&studio.open_app_settings,
    ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoCollapse|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_AlwaysAutoResize);]=]
  [=[  if (std::exchange(studio.open_app_settings,false)) perception::OpenWorkspacePage("Application settings");
  if (!perception::BeginWorkspacePage("Application settings")) return;]=])
  perception_change(${source} [=[  ImGui::TextUnformatted("Appearance");ImGui::SetNextItemWidth(-1);]=]
    [=[  const auto settings_width = std::min(420.f*s, ImGui::GetContentRegionAvail().x);
  ImGui::TextUnformatted("Appearance");ImGui::SetNextItemWidth(settings_width);]=])
  perception_change(${source} "ImGui::TextUnformatted(\"Interface scale\");ImGui::SetNextItemWidth(-1);"
    "ImGui::TextUnformatted(\"Interface scale\");ImGui::SetNextItemWidth(settings_width);")
  perception_change(${source} "ImGui::TextUnformatted(\"Inspector width\");ImGui::SetNextItemWidth(-1);"
    "ImGui::TextUnformatted(\"Inspector width\");ImGui::SetNextItemWidth(settings_width);")
  perception_change(${source} [=[  if (!studio.app_settings_error.empty()) ImGui::TextWrapped("Could not save settings: %s",studio.app_settings_error.c_str());
  ImGui::End();
}]=] [=[  if (!studio.app_settings_error.empty()) ImGui::TextWrapped("Could not save settings: %s",studio.app_settings_error.c_str());
  perception::EndWorkspacePage();
}]=])
  perception_lidar_native_panel(${source} "BuildOpenData" "BeginChromeStrip")
  perception_lidar_native_panel(${source} "BuildFolderPicker" "BuildLiveDialog")
  perception_lidar_native_panel(${source} "BuildLiveDialog" "BuildLiveTransport")
  perception_lidar_native_panel(${source} "BuildDatasetReviewDialog" "UpdateDatasetEdits")
  perception_lidar_native_panel(${source} "BuildRoiExportDialog" "BuildRoiEditor")
  perception_lidar_recording_detail_pages(${source})
  perception_change(${source} [=[    if (in_export_dialog) ImGui::CloseCurrentPopup();
    SelectStudioPage(state,StudioPage::Samples);]=] [=[    if (in_export_dialog) perception::ReturnToNativeWorkspace();
    SelectStudioPage(state,StudioPage::Samples);]=])
  perception_change(${source} [=[  BuildFolderPicker(state);
  if (state.open_live_dialog) {ImGui::OpenPopup("Live sensors");state.open_live_dialog=false;}
  BuildLiveDialog(state);
  BuildRoiExportDialog(state);
  ImGui::End();]=] [=[  ImGui::End();]=])
  perception_change(${source} [=[  if(!state.review_window) BuildOpenData(studio,s);]=] "")
  perception_change(${source} [=[  BuildDatasetReviewDialog(state);
  DrawStudioWorkspaces(state,studio);]=] [=[  DrawStudioWorkspaces(state,studio);]=])
  perception_change(${source} [=[  if (studio.open_benchmark && !studio.benchmark_workspace)
    studio.benchmark_workspace = std::make_unique<lidar_viewer::BenchmarkWorkspace>();
  if (studio.benchmark_workspace) studio.benchmark_workspace->Draw(studio.open_benchmark,layout.scale);]=] "")
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_recording_detail_pages source)
  perception_change(${source} [=[    bool autoplay{false};
  };
  struct FolderScanResult]=] [=[    bool autoplay{false};
    bool presented{};
  };
  struct FolderScanResult]=])
  perception_change(${source} [=[  constexpr auto window = "Bag LiDAR topics";
  if (!ImGui::IsPopupOpen(window)) ImGui::OpenPopup(window);
  const auto display = ImGui::GetIO().DisplaySize;
  const float width = std::min(520.f*scale,display.x-25);
  ImGui::SetNextWindowPos({display.x*.5f,display.y*.5f},ImGuiCond_Appearing,{.5f,.5f});
  ImGui::SetNextWindowSizeConstraints({width,0},{width,display.y-25});
  if (!ImGui::BeginPopupModal(window,nullptr,ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) return;]=]
    [=[  constexpr auto window = "Bag LiDAR topics";
  if (!std::exchange(choice.presented,true)) perception::OpenWorkspacePage(window);
  else if (!perception::WorkspacePageActive(window)) {state.bag_topic_choice.reset();return;}
  if (!perception::BeginWorkspacePage(window)) return;
  const auto display = ImGui::GetIO().DisplaySize;]=])
  perception_change(${source} [=[  const bool cancel = ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape);
  if (open || cancel) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
  if (open) {]=] [=[  const bool cancel = ImGui::Button("Cancel");
  if (open) perception::ReturnToNativeWorkspace();
  else if (cancel) perception::CloseWorkspacePage();
  perception::EndWorkspacePage();
  if (open) {]=])
  perception_change(${source} "\n  BuildBagTopicChoice(state,s);\n" "\n")
  perception_change(${source} [=[  const auto screen=ImGui::GetIO().DisplaySize;
  const float width=std::min(440.f*scale,screen.x-32.f*scale);
  ImGui::SetNextWindowSizeConstraints({width,0},{width,screen.y-32.f*scale});
  ImGui::SetNextWindowSize({width,0},ImGuiCond_Always);
  ImGui::SetNextWindowPos({screen.x*.5f,screen.y*.5f},ImGuiCond_Appearing,{.5f,.5f});
  if (!ImGui::BeginPopupModal("Recording details",nullptr,
      ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) return;]=]
    [=[  if (!perception::BeginWorkspacePage("Recording details")) return;]=])
  perception_change(${source} [=[  if (ImGui::Button(close_label,{close_width,0}) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
    ImGui::CloseCurrentPopup();
    state.example_info_kind.reset();
  }
  TraceUi("example_details_close");
  ImGui::EndPopup();]=] [=[  if (ImGui::Button(close_label,{close_width,0})) {
    perception::CloseWorkspacePage();
    state.example_info_kind.reset();
  }
  TraceUi("example_details_close");
  perception::EndWorkspacePage();]=])
  perception_change(${source} [=[    state.example_info_kind=details->kind;
    ImGui::OpenPopup("Recording details");]=] [=[    state.example_info_kind=details->kind;
    perception::OpenWorkspacePage("Recording details");]=])
  perception_change(${source} "  BuildExampleDetails(state,scale);" "")
  perception_change(${source} [=[  if (state.roi_details_requested && !EditedRoi(state).boxes.empty()) {ImGui::OpenPopup("Region details");state.roi_details_requested=false;}
  size_modal(440);
  if (ImGui::BeginPopupModal("Region details",nullptr,ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoSavedSettings)) {
    if (EditedRoi(state).boxes.empty()) ImGui::CloseCurrentPopup();
    else {]=] [=[  if (state.roi_details_requested && !EditedRoi(state).boxes.empty()) {
    ImGui::SeparatorText("Region details");
    {]=])
  perception_change(${source} [=[ImGuiColorEditFlags_NoTooltip|ImGuiColorEditFlags_NoDragDrop,{30*s,30*s})]=]
    [=[ImGuiColorEditFlags_NoTooltip|ImGuiColorEditFlags_NoDragDrop,{22*s,22*s})]=])
  perception_change(${source} [=[      if (ImGui::Button("Done",{-1,0})) {state.roi_reveal_selection=true;ImGui::CloseCurrentPopup();}
      TraceUi("roi_done");
    }
    ImGui::EndPopup();
  }]=] [=[      if (ImGui::Button("Done",{-1,0})) {state.roi_reveal_selection=true;state.roi_details_requested=false;}
      TraceUi("roi_done");
    }
  }]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_native_panel source tool subsequent)
  string(FIND "${${source}}" "void ${tool}(" start)
  if(start LESS 0)
    message(FATAL_ERROR "LiDAR workspace panel changed upstream: ${tool}")
  endif()
  string(SUBSTRING "${${source}}" ${start} -1 remainder)
  string(FIND "${remainder}" "\nvoid ${subsequent}(" length)
  if(length LESS 0)
    message(FATAL_ERROR "LiDAR workspace panel boundary changed upstream: ${tool}")
  endif()
  math(EXPR finish "${start}+${length}")
  string(SUBSTRING "${${source}}" 0 ${start} before)
  string(SUBSTRING "${${source}}" ${start} ${length} panel)
  string(SUBSTRING "${${source}}" ${finish} -1 after)
  if(tool STREQUAL "BuildOpenData")
    perception_change(panel [=[  if(!state.open_data_panel) return;]=]
      [=[  if(std::exchange(state.open_data_panel,false)) perception::OpenWorkspacePage("LiDAR recordings");
  if(!perception::BeginWorkspacePage("LiDAR recordings")) return;
  state.open_data_panel = true;]=])
    perception_change(panel [=[  const auto display = ImGui::GetIO().DisplaySize;
  const float width = std::min(680.f * scale, display.x - 24.f * scale);
  const float left = std::clamp(state.open_data_anchor_x, 12.f * scale, display.x - width - 12.f * scale);
  const float bottom = state.ui_layout.transport.y - 6.f * scale;
  const float height = std::max(1.f, bottom - state.ui_layout.header.h - 6.f * scale);
  ImGui::SetNextWindowPos({left, bottom}, ImGuiCond_Always, {0.f, 1.f});
  ImGui::SetNextWindowSize({width, 0}, ImGuiCond_Always);
  ImGui::SetNextWindowSizeConstraints({width, 0}, {width, height});
  ImGui::Begin("Open data", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove |
    ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize);]=] "")
    perception_change(panel [=[  ImGui::End();
}]=] [=[  if (!std::exchange(state.open_data_panel,false) && !state.open_folder_picker) perception::CloseWorkspacePage();
  perception::EndWorkspacePage();
}]=])
  else()
    if(tool STREQUAL "BuildFolderPicker")
      perception_change(panel [=[  constexpr auto popup = "Add folder to library###Add data folder";]=]
        [=[  constexpr auto popup = "Add folder to library";]=])
      perception_change(panel [=[    ImGui::OpenPopup(popup);
  }
  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowPos({display.x * .5f, display.y * .5f}, ImGuiCond_Appearing, {.5f, .5f});
  ImGui::SetNextWindowSize({std::min(700.f * state.ui_layout.scale, display.x - 32.f),
    std::min(560.f * state.ui_layout.scale, display.y - 32.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(popup, nullptr, ImGuiWindowFlags_NoSavedSettings)) return;]=]
        [=[    perception::OpenWorkspacePage(popup);
  }
  if (!perception::BeginWorkspacePage(popup)) return;]=])
    elseif(tool STREQUAL "BuildLiveDialog")
      perception_change(panel [=[  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowPos({display.x * .5f, display.y * .5f}, ImGuiCond_Appearing, {.5f, .5f});
  const float s = state.ui_layout.scale;
  ImGui::SetNextWindowSize({std::min(540.f * s, display.x - 32.f), 0}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal("Live sensors", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) return;]=]
        [=[  if (std::exchange(state.open_live_dialog,false)) perception::OpenWorkspacePage("Live sensors");
  if (!perception::BeginWorkspacePage("Live sensors")) return;
  const float s = state.ui_layout.scale;]=])
      perception_change(panel [=[  if (ros_available) {
    if (ImGui::RadioButton("Direct Ethernet", !state.live_select_ros)) state.live_select_ros = false;
    TraceUi("live_direct_source");
    ImGui::SameLine();
    if (ImGui::RadioButton("ROS 2 topics", state.live_select_ros)) state.live_select_ros = true;
    TraceUi("live_ros_source");
    ImGui::Spacing();
  }]=] [=[  if (ImGui::RadioButton("Direct Ethernet", !ros_available || !state.live_select_ros)) state.live_select_ros = false;
  TraceUi("live_direct_source");
  ImGui::SameLine();
  ImGui::BeginDisabled(!ros_available);
  if (ImGui::RadioButton("ROS 2 topics", ros_available && state.live_select_ros)) state.live_select_ros = true;
  TraceUi("live_ros_source");
  ImGui::EndDisabled();
  if (!ros_available && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip("Use a Perception Studio build with the ROS 2 Jazzy input backend.");
  ImGui::Spacing();]=])
    elseif(tool STREQUAL "BuildDatasetReviewDialog")
      perception_change(panel [=[  if(state.open_dataset_review) {ImGui::OpenPopup("Open point clouds");state.open_dataset_review=false;state.close_dataset_review=false;}
  const float s=state.ui_layout.scale,w=std::min(680*s,ImGui::GetIO().DisplaySize.x-32*s);
  ImGui::SetNextWindowSizeConstraints({w,0},{w,ImGui::GetIO().DisplaySize.y-32*s});
  if(!ImGui::BeginPopupModal("Open point clouds",nullptr,ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoSavedSettings)) return;
  if(state.close_dataset_review) {ImGui::CloseCurrentPopup();state.close_dataset_review=false;ImGui::EndPopup();return;}]=]
        [=[  if(std::exchange(state.open_dataset_review,false)) {
    perception::OpenWorkspacePage("Open point clouds");
    state.close_dataset_review=false;
  }
  if(!perception::BeginWorkspacePage("Open point clouds")) return;
  if(std::exchange(state.close_dataset_review,false)) {
    perception::CloseWorkspacePage();
    perception::EndWorkspacePage();
    return;
  }
  const float s=state.ui_layout.scale;]=])
    elseif(tool STREQUAL "BuildRoiExportDialog")
      perception_change(panel [=[    ImGui::OpenPopup("Export ROI dataset");state.open_roi_export=false;]=]
        [=[    perception::OpenWorkspacePage("Export ROI dataset");state.open_roi_export=false;]=])
      perception_change(panel [=[  const auto display=ImGui::GetIO().DisplaySize;
  const bool running=state.export_future.valid(),picking=state.export_picker.Active();
  const float width=std::min(600*s,display.x-32*s);
  const float height=std::min((running ? 240.f : 770.f)*s,display.y-32*s);
  ImGui::SetNextWindowPos({display.x*.5f,display.y*.5f},ImGuiCond_Always,{.5f,.5f});
  ImGui::SetNextWindowSize({width,height});
  if (!ImGui::BeginPopupModal("Export ROI dataset",nullptr,
      ImGuiWindowFlags_NoResize|ImGuiWindowFlags_NoMove|ImGuiWindowFlags_NoSavedSettings)) return;]=]
        [=[  const bool running=state.export_future.valid(),picking=state.export_picker.Active();
  if (!perception::BeginWorkspacePage("Export ROI dataset")) return;]=])
    endif()
    string(REPLACE "ImGui::CloseCurrentPopup()" "perception::CloseWorkspacePage()" panel "${panel}")
    perception_change(panel [=[ImGui::EndPopup();
}]=] [=[perception::EndWorkspacePage();
}]=])
  endif()
  set(${source} "${before}${panel}${after}" PARENT_SCOPE)
endfunction()

function(perception_lidar_benchmark_page source)
  perception_change(${source} [=[void BenchmarkWorkspace::Draw(bool & open, float scale)
{
  auto & state = *impl_;
  state.Poll();
  if (!open) return;
  const ImVec2 display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(900.f * scale, display.x - 24.f * scale),
    std::min(720.f * scale, display.y - 24.f * scale)}, ImGuiCond_FirstUseEver);
  if (ImGui::Begin("Perception benchmark", &open, ImGuiWindowFlags_NoCollapse)) {]=]
    [=[void BenchmarkWorkspace::Draw(bool & open, float scale)
{
  if (std::exchange(open,false)) perception::OpenWorkspacePage("Perception benchmark");
  if (perception::BeginWorkspacePage("Perception benchmark")) {
    DrawInline(scale);
    perception::EndWorkspacePage();
  } else impl_->Poll();
}

void BenchmarkWorkspace::DrawInline(float scale)
{
    auto & state = *impl_;
    state.Poll();]=])
  perception_change(${source} [=[  }
  ImGui::End();
}
}  // namespace lidar_viewer]=] [=[}
}  // namespace lidar_viewer]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_training_inline source)
  perception_change(${source} [=[void TrainingWorkspace::Draw(bool open,const UiLayout & layout,const fs::path & active_dataset,
  const DatasetAnnotations * sample_annotations,bool select_dataset)
{]=] [=[void TrainingWorkspace::Draw(bool open,const UiLayout & layout,const fs::path & active_dataset,
  const DatasetAnnotations * sample_annotations,bool select_dataset)
{
  DrawContent(open,layout,active_dataset,sample_annotations,select_dataset,false);
}

void TrainingWorkspace::DrawInline(bool open,float scale,const fs::path & active_dataset,
  const DatasetAnnotations * sample_annotations,bool select_dataset)
{
  UiLayout layout{};
  layout.scale=scale;
  DrawContent(open,layout,active_dataset,sample_annotations,select_dataset,true);
}

void TrainingWorkspace::DrawContent(bool open,const UiLayout & layout,const fs::path & active_dataset,
  const DatasetAnnotations * sample_annotations,bool select_dataset,bool in_scene)
{]=])
  perception_change(${source} "  const auto & rect = layout.workspace;" "  if (!in_scene) {\n  const auto & rect = layout.workspace;")
  perception_change(${source} [=[    ImGuiWindowFlags_NoSavedSettings)) {ImGui::End();return;}
  if(state.recipes.empty()) {]=] [=[    ImGuiWindowFlags_NoSavedSettings)) {ImGui::End();return;}
  }
  if(state.recipes.empty()) {]=])
  perception_change(${source} [=[    ImGui::End();return;
  }
  const auto & recipe]=] [=[    if (!in_scene) ImGui::End();
    return;
  }
  const auto & recipe]=])
  perception_change(${source} "  ImGui::End();\n}\n}  // namespace lidar_viewer"
    "  if (!in_scene) ImGui::End();\n}\n}  // namespace lidar_viewer")
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_detail_headers original generated)
  foreach(name IN ITEMS training_ui benchmark_ui)
    set(header_file "${original}/${name}.hpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${header_file}")
    file(READ "${header_file}" header)
    if(name STREQUAL "training_ui")
      perception_change(header "  bool Running() const;" [=[  void DrawInline(bool open,float scale,const std::filesystem::path & dataset,
    const DatasetAnnotations * sample_annotations,bool select_dataset);
  bool Running() const;]=])
      perception_change(header "private:" [=[private:
  void DrawContent(bool open,const UiLayout & layout,const std::filesystem::path & dataset,
    const DatasetAnnotations * sample_annotations,bool select_dataset,bool in_scene);]=])
    else()
      perception_change(header "  void Draw(bool & open, float scale);"
        "  void Draw(bool & open, float scale);\n  void DrawInline(float scale);")
    endif()
    file(CONFIGURE OUTPUT "${generated}/${name}.hpp" CONTENT "@header@" @ONLY)
  endforeach()
endfunction()

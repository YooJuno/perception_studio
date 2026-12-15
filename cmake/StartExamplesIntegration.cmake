# Use the pinned workspaces' normal example download and playback paths.
function(perception_vision_start_examples source)
  perception_change(${source} [=[constexpr const char* DrivingMapExampleId="kitti_stereo_0005_16";]=] [=[constexpr const char* DrivingMapExampleId="kitti_stereo_0005_16";
constexpr int kExamplesPage=4;]=])
  perception_change(${source} [=[void WorkspaceTabs(Ui& u,const Snapshot& s) {
  const bool mapping=u.page==1||u.page==7||u.page==3;
  auto tab=[](const char* label,bool selected) {
    if(selected)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
    const bool clicked=ImGui::Button(label);
    if(selected)ImGui::PopStyleColor();
    return clicked;
  };
  ImGui::AlignTextToFramePadding();
  Text("VISION STUDIO");
  ImGui::SameLine();
  if(tab("Camera Viewer",!mapping)) {
    if(IsSurround(s))ShowInputIn(u,6,3);
    else u.page=0;
  }
  ImGui::SameLine();
  if(tab("Mapping",mapping)) {
    u.page=7;
    u.playing=false;
  }
  ImGui::Separator();
  if(u.page==1||u.page==7||u.page==3) {
    if(tab("3D Map",u.page==7))ShowInputIn(u,7,0);
    ImGui::SameLine();
    if(tab("Camera Trajectory",u.page==1)) {
      if(IsSurround(s))u.page=1;
      else ShowInputIn(u,1,0);
    }
    ImGui::SameLine();
    if(tab("Results",u.page==3))u.page=3;
  } else {
    if(tab("Perception",u.page==0))u.page=0;
    ImGui::SameLine();
    if(tab("Surround View",u.page==6)) {
      if(IsSurround(s))ShowInputIn(u,6,3);
      else {u.page=6;u.playing=false;}
    }
    ImGui::SameLine();
    if(tab("Models",u.page==5))u.page=5;
    ImGui::SameLine();
    if(tab("Algorithm library",u.page==2))u.page=2;
  }
  ImGui::Separator();
}]=] [=[void WorkspaceTabs(Ui& u,const Snapshot& s) {
  const bool examples=u.page==kExamplesPage;
  const bool mapping=u.page==1||u.page==7||u.page==3;
  const bool research=u.page==5||u.page==2;
  const auto tab=[](const char* label,bool selected) {
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize,0.f);
    ImGui::PushStyleColor(ImGuiCol_Button,{0.f,0.f,0.f,0.f});
    const bool clicked=ImGui::Button(label);
    if(selected) {
      const auto start=ImGui::GetItemRectMin();
      const auto end=ImGui::GetItemRectMax();
      const float inset=ImGui::GetStyle().FramePadding.x;
      ImGui::GetWindowDrawList()->AddRectFilled({start.x+inset,end.y-2.f},{end.x-inset,end.y},
                                               ImGui::GetColorU32(ImGuiCol_CheckMark));
    }
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    return clicked;
  };
  const float examples_x=ImGui::GetCursorPosX()+ImGui::GetContentRegionAvail().x-
                         ImGui::CalcTextSize("Examples").x-2.f*ImGui::GetStyle().FramePadding.x;
  ImGui::AlignTextToFramePadding();
  Text("VISION STUDIO");
  perception::SameLineIfFits("Camera");
  if(tab("Camera",!examples&&!mapping&&!research)) {
    if(IsSurround(s))ShowInputIn(u,6,3);
    else u.page=0;
  }
  perception::SameLineIfFits("Mapping");
  if(tab("Mapping",mapping)&&!mapping) {
    u.page=7;
    u.playing=false;
  }
  perception::SameLineIfFits("3D Machine Vision");
  ImGui::BeginDisabled(s.busy);
  if(tab("3D Machine Vision",false)) {
    u.playing=false;
    perception::OpenIndustrialWorkspace();
  }
  ImGui::EndDisabled();
  perception::SameLineIfFits("Research");
  if(tab("Research",research)&&!research) {
    u.page=5;
    u.playing=false;
  }
  perception::SameLineIfFits("Examples");
  ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(),examples_x));
  if(tab("Examples",examples)) {
    u.page=kExamplesPage;
    u.playing=false;
  }
  ImGui::Separator();

  if(u.page==1||u.page==7||u.page==3) {
    const auto kind=Field(*s.workspace,"kind","empty");
    const bool recorded=kind=="empty"&&perception::PreparedVisionRecording(
      std::filesystem::u8path(Field(s.source,"input_path"))).has_value();
    const char* canvas=(kind=="scene"||recorded)&&!SupportsMapping(s)?"3D scene":"3D map";
    if(tab(canvas,u.page==7))ShowInputIn(u,7,0);
    perception::SameLineIfFits("Camera trajectory");
    if(tab("Camera trajectory",u.page==1)) {
      if(IsSurround(s))u.page=1;
      else ShowInputIn(u,1,0);
    }
    perception::SameLineIfFits("Results");
    if(tab("Results",u.page==3))u.page=3;
    ImGui::Separator();
  } else if(u.page==5||u.page==2) {
    if(tab("Models",u.page==5))u.page=5;
    perception::SameLineIfFits("Algorithm library");
    if(tab("Algorithm library",u.page==2))u.page=2;
    ImGui::Separator();
  }
}]=])
  perception_change(${source} [=[    if(ImGui::MenuItem(u.show_import_path?"Hide path":"Enter path"))u.show_import_path=!u.show_import_path;]=]
    [=[    if(ImGui::MenuItem("Open prepared recording...",nullptr,false,perception::CanOpenPreparedRecording())&&
       perception::OpenPreparedRecordingPicker())u.open_data_panel=false;
    if(ImGui::MenuItem(u.show_import_path?"Hide path":"Enter path"))u.show_import_path=!u.show_import_path;]=])
  perception_change(${source} [=[Ui u;u.page=workbench?7:surround?6:model_library?5:library?2:odometry?1:0;]=]
    [=[Ui u;u.page=dataset_home?kExamplesPage:workbench?7:surround?6:model_library?5:library?2:odometry?1:0;]=])
  perception_change(${source} [=[      } else if(u.page==0&&(s.source.empty()||IsSurround(s))) {
        ImGui::SeparatorText("Perception");
        if(IsSurround(s)) {
          if(!u.feature_notice.empty())Muted(u.feature_notice);
          Muted("The current dataset has four calibrated cameras for Surround View.");
          if(PrimaryButton("Open Surround View"))ShowInputIn(u,6,3);
          SameLineIfFits("Choose camera dataset");
          if(ImGui::Button("Choose camera dataset"))ShowDatasetPicker(u,DatasetPurpose::Perception,true);
        } else {
          Muted("Open a camera dataset to see which tools can run on it.");
          if(PrimaryButton("Choose camera dataset"))ShowDatasetPicker(u,DatasetPurpose::Perception,true);
          SameLineIfFits("Try driving example");
          ExampleButton(u,backend,s,datasets,settings,downloader,download,DrivingExampleId,
            "Try driving example","A sequence of 120 camera frames. Downloads about 120 MB if needed.",0,RecordingAction::Preview);
          ImGui::SeparatorText("Start with a tool");
          for(const auto purpose:{DatasetPurpose::Detection,DatasetPurpose::Stereo,DatasetPurpose::Mapping,DatasetPurpose::Surround}) {
            if(purpose!=DatasetPurpose::Detection)SameLineIfFits(PurposeLabel(purpose));
            if(ImGui::Button(PurposeLabel(purpose)))ShowDatasetPicker(u,purpose,true);
          }
        }
      } else if(u.page==0) {]=] [=[      } else if(u.page==kExamplesPage) {
          ImGui::TextWrapped("Use a public recording to see what the cameras or LiDAR captured, measure distance, or build a 3D map.");
          ImGui::Spacing();
          ImGui::SeparatorText("Try an example");
          const float width=ImGui::GetContentRegionAvail().x;
          const int columns=width>=920.f?3:width>=560.f?2:1;
          if(ImGui::BeginTable("Start examples",columns,
              ImGuiTableFlags_SizingStretchSame|ImGuiTableFlags_BordersInnerV,{std::min(1160.f,width),0.f})) {
            ImGui::TableNextColumn();
            ExampleButton(u,backend,s,datasets,settings,downloader,download,RgbdExampleId,
              "Build an indoor 3D map",nullptr,7,RecordingAction::Mapping);
            ImGui::TextWrapped("Combine five color and depth images into a 3D view of a room.");
            ImGui::TextDisabled("Open3D Redwood · 4 MB if needed");
            ImGui::Spacing();
            ImGui::TableNextColumn();
            ExampleButton(u,backend,s,datasets,settings,downloader,download,DrivingMapExampleId,
              "Measure road depth",nullptr,0,RecordingAction::Stereo);
            ImGui::TextWrapped("Compare two camera views and see a color-coded distance image.");
            ImGui::TextDisabled("KITTI · 32 MB if needed");
            ImGui::Spacing();
            ImGui::TableNextColumn();
            ImGui::BeginDisabled(s.busy||download.active);
            if(ImGui::Button("Browse LiDAR recordings"))perception::OpenLidarExamples();
            ImGui::EndDisabled();
            ImGui::TextWrapped("Play scans from a recorded drive and explore the 3D points.");
            ImGui::TextDisabled("Choose a recording and its length next");
            ImGui::Spacing();
            ImGui::EndTable();
          }
          ImGui::Spacing();
          ImGui::SeparatorText("More camera examples");
          if(ImGui::Button(PurposeLabel(DatasetPurpose::Detection)))
            ShowDatasetPicker(u,DatasetPurpose::Detection,true);
          SameLineIfFits(PurposeLabel(DatasetPurpose::Surround));
          if(ImGui::Button(PurposeLabel(DatasetPurpose::Surround)))
            ShowDatasetPicker(u,DatasetPurpose::Surround,true);
      } else if(u.page==0&&s.source.empty()) {
        ImGui::TextWrapped(s.busy?"Opening the recording...":"Open a recording to see the camera images and available tools.");
      } else if(u.page==0&&IsSurround(s)) {
        if(!u.feature_notice.empty())Muted(u.feature_notice);
        Muted("The current dataset has four calibrated cameras for Surround View.");
        if(PrimaryButton("Open Surround View"))ShowInputIn(u,6,3);
        SameLineIfFits("Choose camera dataset");
        if(ImGui::Button("Choose camera dataset"))ShowDatasetPicker(u,DatasetPurpose::Perception,true);
      } else if(u.page==0) {]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

function(perception_lidar_start_examples source)
  perception_change(${source} [=[    ConfigureInterface(window, state);
    glfwGetCursorPos(window,&state.camera.last_x,&state.camera.last_y);]=] [=[    ConfigureInterface(window, state);
    if (perception::TakeLidarExamplesRequest()) {
      state.open_data_panel = true;
      state.open_data_examples = true;
    }
    glfwGetCursorPos(window,&state.camera.last_x,&state.camera.last_y);]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

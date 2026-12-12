# Adapt Vision Studio's pinned dataset controls in the combined app.
function(perception_vision_dataset_guide source_var)
  perception_change("${source_var}" [=[void DatasetBar(Ui& u,const Snapshot& s,const std::vector<Json>& datasets,const DatasetDownloadSnapshot& download) {
  const bool panel_open=u.open_data_panel;
  const auto purpose=u.page==6?DatasetPurpose::Surround:DatasetPurpose::All;
  if(panel_open)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
  if(ImGui::Button(s.source.empty()?"Open dataset":"Dataset")) {
    if(panel_open)u.open_data_panel=false;
    else ShowDatasetPicker(u,purpose,u.show_examples||(purpose==DatasetPurpose::Surround&&u.dataset_purpose!=purpose));
  }
  if(panel_open)ImGui::PopStyleColor();
  u.open_data_anchor=ImGui::GetItemRectMin();
  ImGui::SameLine();
  if(ImGui::Button("What can I run?")) {
    u.open_feature_guide=!u.open_feature_guide;
    if(u.open_feature_guide)u.open_data_panel=false;
  }
  ImGui::SameLine();
  ImGui::AlignTextToFramePadding();
  if(s.operation=="open")Muted("Opening dataset...");
  else if(s.source.empty())Muted("No dataset selected");
  else {
    Text(RecordingName(s,datasets));
    const auto path=Field(s.source,"input_path");
    if(!path.empty()&&ImGui::IsItemHovered())ImGui::SetTooltip("%s",path.c_str());
    if(u.page==0&&SupportsMapping(s)) {
      ImGui::SameLine();
      ImGui::BeginDisabled(s.busy);
      if(ImGui::Button("Map recording"))ShowInputIn(u,7,0);
      ImGui::EndDisabled();
    }
  }
  if(download.active||!download.error.empty()) {
    ImGui::SameLine();
    if(ImGui::Button(download.active?"Download progress":"Download failed"))
      ShowDatasetPicker(u,DatasetPurpose::All,true);
  }
}]=]
    [=[void DatasetBar(Ui& u,const Snapshot& s,const std::vector<Json>& datasets,const DatasetDownloadSnapshot& download) {
  const bool panel_open=u.open_data_panel;
  const auto purpose=u.page==6?DatasetPurpose::Surround:DatasetPurpose::All;
  const bool opening=s.operation=="open";
  const bool have_recording=!opening&&!s.source.empty();
  const bool can_map=have_recording&&u.page==0&&SupportsMapping(s);
  const auto path=have_recording?Field(s.source,"input_path"):std::string{};
  const auto prepared=perception::PreparedVisionRecording(std::filesystem::u8path(path));
  const auto name=prepared?prepared->name:have_recording?RecordingName(s,datasets):opening?"Opening dataset...":"No dataset selected";
  constexpr const char* dataset_label="Open";
  const char* guide_label="What can I run?";
  const char* map_label=can_map?"Map recording":nullptr;
  const char* download_status=download.active?"Download progress":!download.error.empty()?"Download failed":nullptr;
  const char* download_label=download_status;
  const auto& style=ImGui::GetStyle();
  const float available=ImGui::GetContentRegionAvail().x;
  const auto button_slot=[&](const char* label) {
    return label?ImGui::CalcTextSize(label,nullptr,true).x+2.f*style.FramePadding.x+style.ItemSpacing.x:0.f;
  };
  const auto text_width=[&] {
    return available-button_slot(dataset_label)-button_slot(guide_label)-button_slot(map_label)-button_slot(download_label);
  };
  if(text_width()<-style.ItemSpacing.x) {
    guide_label="Tool guide###What can I run?";
    if(download.active)download_label="Download###Download progress";
  }
  if(text_width()<-style.ItemSpacing.x) {
    guide_label="Tools###What can I run?";
    if(can_map)map_label="Map###Map recording";
    if(download_status&&!download.active)download_label="Failed###Download failed";
  }
  constexpr const char* ellipsis="…";
  const float ellipsis_width=ImGui::CalcTextSize(ellipsis).x;
  const float title_width=text_width();
  const auto recording_tooltip=[&] {
    if(!ImGui::BeginTooltip())return;
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+std::clamp(available-24.f,80.f,640.f));
    Text(name);
    if(!path.empty())Text(path);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
  };

  if(panel_open)ImGui::PushStyleColor(ImGuiCol_Button,{.12f,.32f,.4f,1});
  if(ImGui::Button(dataset_label)) {
    if(panel_open)u.open_data_panel=false;
    else ShowDatasetPicker(u,purpose,u.show_examples||(purpose==DatasetPurpose::Surround&&u.dataset_purpose!=purpose));
  }
  if(panel_open)ImGui::PopStyleColor();
  u.open_data_anchor=ImGui::GetItemRectMin();
  if(title_width<ellipsis_width&&have_recording&&ImGui::IsItemHovered())recording_tooltip();
  ImGui::SameLine();
  if(ImGui::Button(guide_label)) {
    u.open_feature_guide=!u.open_feature_guide;
    if(u.open_feature_guide)u.open_data_panel=false;
  }
  if(map_label) {
    ImGui::SameLine();
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button(map_label))ShowInputIn(u,7,0);
    ImGui::EndDisabled();
  }
  if(download_label) {
    ImGui::SameLine();
    if(ImGui::Button(download_label))ShowDatasetPicker(u,DatasetPurpose::All,true);
    if(download_label!=download_status&&ImGui::IsItemHovered())ImGui::SetTooltip("%s",download_status);
  }
  if(title_width>=ellipsis_width) {
    auto visible=name;
    if(ImGui::CalcTextSize(name.c_str()).x>title_width) {
      const char* end=nullptr;
      ImGui::GetFont()->CalcTextSizeA(ImGui::GetFontSize(),title_width-ellipsis_width,0.f,
        name.data(),name.data()+name.size(),&end);
      visible.assign(name.data(),end);
      visible+=ellipsis;
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if(have_recording)Text(visible);
    else ImGui::TextDisabled("%s",visible.c_str());
    if((have_recording||visible!=name)&&ImGui::IsItemHovered())recording_tooltip();
  }
}]=])
  perception_change("${source_var}" [=[  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,{6,5});
  if(ImGui::BeginTable("DatasetCapabilities",4,ImGuiTableFlags_BordersInnerH|ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Tool",ImGuiTableColumnFlags_WidthFixed,160.f);
    ImGui::TableSetupColumn("Status",ImGuiTableColumnFlags_WidthFixed,105.f);
    ImGui::TableSetupColumn("What it needs",ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("##Action",ImGuiTableColumnFlags_WidthFixed,137.f);
    ImGui::TableHeadersRow();]=]
    [=[  const auto& style=ImGui::GetStyle();
  constexpr float tool_width=160.f,status_width=105.f,requirement_width=180.f;
  const float action_width=std::max({ImGui::CalcTextSize("Open ADAS demo").x,ImGui::CalcTextSize("Find dataset").x,
    ImGui::CalcTextSize("Open grid tools").x,ImGui::CalcTextSize("Open tool").x})+2.f*style.FramePadding.x;
  constexpr ImVec2 cell_padding{6.f,5.f};
  const float table_width=tool_width+status_width+requirement_width+action_width+8.f*cell_padding.x;
  const bool compact=ImGui::GetContentRegionAvail().x<table_width;
  ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,cell_padding);
  if(ImGui::BeginTable("DatasetCapabilities",compact?1:4,ImGuiTableFlags_BordersInnerH|ImGuiTableFlags_RowBg)) {
    if(compact)ImGui::TableSetupColumn("Tool",ImGuiTableColumnFlags_WidthStretch);
    else {
      ImGui::TableSetupColumn("Tool",ImGuiTableColumnFlags_WidthFixed,tool_width);
      ImGui::TableSetupColumn("Status",ImGuiTableColumnFlags_WidthFixed,status_width);
      ImGui::TableSetupColumn("What it needs",ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("##Action",ImGuiTableColumnFlags_WidthFixed,action_width);
    }
    ImGui::TableHeadersRow();]=])
  perception_change("${source_var}" [=[      ImGui::TableSetColumnIndex(0);ImGui::TextWrapped("%s",FeatureName(feature));
      ImGui::TableSetColumnIndex(1);CapabilityBadge(capability.status);
      ImGui::TableSetColumnIndex(2);ImGui::TextWrapped("%s",capability.detail.c_str());
      ImGui::TableSetColumnIndex(3);
      ImGui::BeginDisabled(s.busy&&!find_dataset);
      const char* label=adas_demo?"Open ADAS demo":find_dataset?"Find dataset":
        feature==DatasetFeature::Grid?"Open grid tools":"Open tool";
      if(ImGui::SmallButton(label)) {]=]
    [=[      ImGui::TableSetColumnIndex(0);ImGui::TextWrapped("%s",FeatureName(feature));
      if(compact)SameLineIfFits(CapabilityLabel(capability.status));
      else ImGui::TableSetColumnIndex(1);
      CapabilityBadge(capability.status);
      if(!compact)ImGui::TableSetColumnIndex(2);
      ImGui::TextWrapped("%s",capability.detail.c_str());
      if(!compact)ImGui::TableSetColumnIndex(3);
      ImGui::BeginDisabled(s.busy&&!find_dataset);
      const char* label=adas_demo?"Open ADAS demo":find_dataset?"Find dataset":
        feature==DatasetFeature::Grid?"Open grid tools":"Open tool";
      if(ImGui::Button(label)) {]=])
  perception_change("${source_var}" [=[      if(u.open_feature_guide) {
        ImGui::SetNextWindowPos({io.DisplaySize.x*.5f,io.DisplaySize.y*.5f},ImGuiCond_Appearing,{.5f,.5f});
        ImGui::SetNextWindowSize({std::min(1070.f,io.DisplaySize.x-24.f),std::min(664.f,io.DisplaySize.y-36.f)},ImGuiCond_Always);]=]
    [=[      if(u.open_feature_guide) {
        static ImVec2 guide_viewport{};
        const bool viewport_changed=guide_viewport.x!=io.DisplaySize.x||guide_viewport.y!=io.DisplaySize.y;
        guide_viewport=io.DisplaySize;
        ImGui::SetNextWindowPos({io.DisplaySize.x*.5f,io.DisplaySize.y*.5f},
          viewport_changed?ImGuiCond_Always:ImGuiCond_Appearing,{.5f,.5f});
        ImGui::SetNextWindowSize({std::min(1070.f,io.DisplaySize.x-24.f),std::min(664.f,io.DisplaySize.y-36.f)},ImGuiCond_Always);]=])
  set("${source_var}" "${${source_var}}" PARENT_SCOPE)
endfunction()

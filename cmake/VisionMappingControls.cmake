# Show the recording, map action and saved result before optional mapping controls.
function(perception_vision_mapping_controls source)
  perception_change(${source} [=[    ImGui::TextDisabled("%d frames",frames);
  }
  if(can_map) {
    Muted(s.source.value("stereo_mapping_supported",false)?"Calibrated stereo":"Registered RGB-D");
    ImGui::BeginDisabled(s.busy);
    if(ImGui::SmallButton("Change dataset"))ShowDatasetPicker(u,DatasetPurpose::Mapping,true);
    ImGui::Spacing();
    u.map_first=std::clamp(u.map_first,0,frames-2);
    const auto clamp_last=[&] {
      const int max_last=std::min(frames-1,u.map_first+MaxMappingFrames-1);
      u.map_last=u.map_last<0?max_last:std::clamp(u.map_last,u.map_first+1,max_last);
    };
    clamp_last();
    if(ImGui::CollapsingHeader("Frame range",ImGuiTreeNodeFlags_SpanLabelWidth)) {]=] [=[  }
  const auto clamp_last=[&] {
    const int max_last=std::min(frames-1,u.map_first+MaxMappingFrames-1);
    u.map_last=u.map_last<0?max_last:std::clamp(u.map_last,u.map_first+1,max_last);
  };
  const auto draw_frame_range=[&] {
    if(!can_map)return;
    ImGui::BeginDisabled(s.busy);
    if(ImGui::CollapsingHeader("Frame range",ImGuiTreeNodeFlags_SpanLabelWidth)) {]=])
  perception_change(${source} [=[      if(ImGui::SmallButton("Next frame"))request({{"action","mapping_step"}});
      ImGui::EndDisabled();
    }
    const int count=u.map_last-u.map_first+1;
    ImGui::TextDisabled("%d frames selected",count);]=] [=[      if(ImGui::SmallButton("Next frame"))request({{"action","mapping_step"}});
      ImGui::EndDisabled();
    }
    ImGui::EndDisabled();
  };
  if(can_map) {
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button("Change dataset",{-1,0}))ShowDatasetPicker(u,DatasetPurpose::Mapping,true);
    ImGui::Spacing();
    u.map_first=std::clamp(u.map_first,0,frames-2);
    clamp_last();
    const int count=u.map_last-u.map_first+1;
    ImGui::TextDisabled("%d of %d frames selected",count,frames);]=])
  perception_change(${source} [=[    ImGui::Text("Frames %d to %d",first,last);
    ImGui::Text("%d / %d processed",report.value("processed_frames",0),last-first+1);
    ImGui::Text("%d poses   %d points",report.value("accepted_poses",0),report.value("cloud_points",0));]=]
    [=[    ImGui::Text("%d / %d frames processed",report.value("processed_frames",0),last-first+1);
    ImGui::Text("%d points",report.value("cloud_points",0));]=])
  perception_change(${source} [=[    if(ImGui::CollapsingHeader("Export location",ImGuiTreeNodeFlags_SpanLabelWidth)) {
      ImGui::SetNextItemWidth(-1);
      ImGui::InputTextWithHint("##MapExportPath","Default: .cache/exports",u.export_folder,sizeof(u.export_folder));
    }
  }
  if(can_map) {
    if(u.open_localization) {]=] [=[  }
  if(u.open_localization||u.open_grid_tools||u.open_scene_tools)
    ImGui::SetNextItemOpen(true);
  const auto tools_flags=ImGuiTreeNodeFlags_SpanAvailWidth|(kind=="occupancy_grid"?ImGuiTreeNodeFlags_DefaultOpen:0);
  if(ImGui::TreeNodeEx("More mapping tools",tools_flags)) {
  draw_frame_range();
  if(has_session&&ImGui::CollapsingHeader("Export location",ImGuiTreeNodeFlags_SpanLabelWidth)) {
    ImGui::SetNextItemWidth(-1);
    ImGui::InputTextWithHint("##MapExportPath","Default: .cache/exports",u.export_folder,sizeof(u.export_folder));
  }
  if(can_map) {
    if(u.open_localization) {]=])
  perception_change(${source} [=[  if(!report.empty()&&ImGui::CollapsingHeader("Technical details",ImGuiTreeNodeFlags_SpanLabelWidth))
    ImGui::TextWrapped("%s",report.dump(2).c_str());
  ImGui::EndChild();

  ImGui::TableNextColumn();
  ImGui::BeginChild("WorkbenchScene",{0,0},true);]=] [=[  if(!report.empty()&&ImGui::CollapsingHeader("Technical details",ImGuiTreeNodeFlags_SpanLabelWidth))
    ImGui::TextWrapped("%s",report.dump(2).c_str());
  ImGui::TreePop();
  }
  ImGui::EndChild();

  ImGui::TableNextColumn();
  ImGui::BeginChild("WorkbenchScene",{0,0},true);]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

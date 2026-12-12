# Preserve the upstream transport when its action row has enough room.
function(perception_lidar_transport source_var)
  set(contents "${${source_var}}")
  perception_change(contents [=[void BuildScansOpenButton(ViewerState & state, bool input_busy)
{
  const float scale = state.ui_layout.scale;
  const float width = ImGui::CalcTextSize("Open").x + 40.f * scale;]=] [=[struct PlaybackTransportRows
{
  const char * open = "Open";
  const char * live = "Live sensor";
  const char * map = "Map recording";
  bool separate_metadata{};
};

float TransportActionWidth(const char * label, float scale)
{
  return label ? ImGui::CalcTextSize(label).x + 40.f * scale : 30.f * scale;
}

PlaybackTransportRows FitPlaybackTransport(const ViewerState & state)
{
  PlaybackTransportRows rows;
  if (state.review_window || state.live_mode || state.file_groups.empty()) return rows;

  const auto & layout = state.ui_layout;
  const float scale = layout.scale;
  const float available = std::max(0.f, layout.transport.w - 24.f * scale - 2.f);
  const float gap = 8.f * scale;
  const auto actions_width = [&] {
    return TransportActionWidth(rows.open, scale) + TransportActionWidth(rows.live, scale) +
      TransportActionWidth(rows.map, scale) + 2.f * gap;
  };
  if (actions_width() > available) rows.map = "Map";
  if (actions_width() > available) rows.live = "Live";
  if (actions_width() > available) rows.open = rows.live = rows.map = nullptr;

  const float time_width = ImGui::CalcTextSize("00:00.0 / 00:00.0").x;
  rows.separate_metadata = actions_width() + gap + time_width + 12.f * scale > available;
  return rows;
}

void BuildScansOpenButton(ViewerState & state, bool input_busy, const char * label)
{
  const float scale = state.ui_layout.scale;
  const float width = TransportActionWidth(label, scale);]=])
  perception_change(contents [=[lidar_viewer::UiIcon::Folder, "Open", {width, 0}, scale);]=]
    [=[lidar_viewer::UiIcon::Folder, label, {width, 0}, scale);]=])
  perception_change(contents [=[void BuildLiveSensorButton(ViewerState & state, bool input_busy)
{
  const float scale = state.ui_layout.scale;
  constexpr auto label = "Live sensor";
  const float width = ImGui::CalcTextSize(label).x+40*scale;]=] [=[void BuildLiveSensorButton(ViewerState & state, bool input_busy, const char * label)
{
  const float scale = state.ui_layout.scale;
  const float width = TransportActionWidth(label, scale);]=])
  perception_change(contents [=[void BuildMapRecordingButton(ViewerState & state, const ViewerState::FileGroup & group, bool input_busy)
{
  constexpr auto label = "Map recording";]=] [=[void BuildMapRecordingButton(ViewerState & state, const ViewerState::FileGroup & group, bool input_busy, const char * label)
{]=])
  perception_change(contents [=[lidar_viewer::ActionButton("##MapRecording",lidar_viewer::UiIcon::Box,label,
      {ImGui::CalcTextSize(label).x + 40.f*scale,0},scale)]=] [=[lidar_viewer::ActionButton("##MapRecording",lidar_viewer::UiIcon::Box,label,
      {TransportActionWidth(label, scale),0},scale)]=])
  perception_change(contents [=[  const float time_width = ImGui::CalcTextSize(duration.c_str()).x * 2 + ImGui::CalcTextSize(" / ").x;
  const float time_x = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - time_width;
  const float source_width = std::max(1.f, ImGui::GetContentRegionAvail().x - time_width - 12.f * scale);]=]
    [=[  const float time_width = ImGui::CalcTextSize(time.c_str()).x;
  const float time_x = ImGui::GetCursorPosX() + std::max(0.f, ImGui::GetContentRegionAvail().x - time_width);
  const float source_width = std::max(1.f, ImGui::GetContentRegionAvail().x - time_width - 12.f * scale);]=])
  perception_change(contents [=[  Tip(recorded ? "Position in recorded time" : "Estimated time at the input scan rate");]=]
    [=[  TraceUi("playback_time");
  Tip(recorded ? "Position in recorded time" : "Estimated time at the input scan rate");]=])
  perception_change(contents [=[  const bool playing = state.is_playing;
  ImGui::BeginDisabled(!multiple);
  ImGui::PushStyleColor(ImGuiCol_Button, ui::SelectionColor());
  if (lidar_viewer::ActionButton("##PlayPause", playing ? UiIcon::Pause : UiIcon::Play,
      playing ? "Pause" : "Play", {88.f * scale, 0}, scale)) TogglePlayback(state);]=]
    [=[  const bool playing = state.is_playing;
  const auto & style = ImGui::GetStyle();
  const float loop_width = ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize("Loop").x;
  const float other_controls = (30.f + 30.f + 76.f) * scale + loop_width + 4.f * style.ItemSpacing.x;
  const float play_width = std::clamp(ImGui::GetContentRegionAvail().x - other_controls, 30.f * scale, 88.f * scale);
  const char * play_label = playing ? "Pause" : "Play";
  if (play_width < ImGui::CalcTextSize(play_label).x + 24.f * scale) play_label = nullptr;
  ImGui::BeginDisabled(!multiple);
  ImGui::PushStyleColor(ImGuiCol_Button, ui::SelectionColor());
  if (lidar_viewer::ActionButton("##PlayPause", playing ? UiIcon::Pause : UiIcon::Play,
      play_label, {play_width, 0}, scale)) TogglePlayback(state);]=])
  perception_change(contents [=[void BuildViewerInterface(ViewerState & state, GLFWwindow *)
{
  const auto layout = state.ui_layout;]=] [=[void BuildViewerInterface(ViewerState & state, GLFWwindow *)
{
  auto playback_rows = FitPlaybackTransport(state);
  if (playback_rows.separate_metadata) {
    // Keep the transport bottom fixed and reserve one row above the timeline.
    auto & layout = state.ui_layout;
    const auto & studio = state.studio_parent ? *state.studio_parent : state;
    const float row_height = ImGui::GetTextLineHeight() + 13.f * layout.scale;
    if (studio.page != StudioPage::Mapping && studio.page != StudioPage::Training && layout.viewport.h >= row_height) {
      layout.viewport.h -= row_height;
      layout.transport.y -= row_height;
      layout.transport.h += row_height;
    } else {
      playback_rows.separate_metadata = false;
    }
  }
  const auto layout = state.ui_layout;]=])
  perception_change(contents [=[      BuildScansOpenButton(state, input_busy);
      ImGui::SameLine();
      BuildLiveSensorButton(state,input_busy);]=] [=[      BuildScansOpenButton(state, input_busy, playback_rows.open);
      ImGui::SameLine();
      BuildLiveSensorButton(state, input_busy, playback_rows.live);]=])
  perception_change(contents [=[        BuildMapRecordingButton(state,*group,input_busy || changing_sequence);
      }
      if (show_details) ImGui::SameLine();]=] [=[        BuildMapRecordingButton(state, *group, input_busy || changing_sequence, playback_rows.map);
      }
      if (show_details && !playback_rows.separate_metadata) ImGui::SameLine();]=])
  set("${source_var}" "${contents}" PARENT_SCOPE)
endfunction()

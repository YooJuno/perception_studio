function(perception_lidar_mapping_entry_points source)
  perception_change(${source} "In Scan Viewer, open a recording with at least two scans."
    "Open a recording with at least two scans in Point clouds.")
  perception_change(${source} "Use the scan shown in Scan Viewer as the first scan."
    "Use the scan shown in Point clouds as the first scan.")
  perception_change(${source} [=[    if (ImGui::BeginTable("##Scan range",2,ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_NoPadOuterX)) {
      ImGui::TableNextColumn();
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted("First scan");
      ImGui::SetNextItemWidth(-1);
      ImGui::InputInt("##FirstScan",&first,0);
      Trace("first_scan");
      ImGui::TableNextColumn();
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted("Last scan");
      ImGui::SetNextItemWidth(-1);
      ImGui::InputInt("##LastScan",&last,0);
      Trace("last_scan");
      ImGui::EndTable();
    }
    first = std::clamp(first, 1, maximum);
    last = std::clamp(last, 1, maximum);]=] [=[    first = std::clamp(first, 1, maximum - 1);
    last = std::clamp(last, first + 1, maximum);
    ImGui::TextUnformatted("First scan");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##FirstScan",&first,1,maximum-1,"%d",ImGuiSliderFlags_AlwaysClamp))
      last = std::max(last, first + 1);
    Trace("first_scan");
    ImGui::SetItemTooltip("Drag to select the first scan. Ctrl+click to enter a scan number.");
    ImGui::TextUnformatted("Last scan");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##LastScan",&last,2,maximum,"%d",ImGuiSliderFlags_AlwaysClamp))
      first = std::min(first, last - 1);
    Trace("last_scan");
    ImGui::SetItemTooltip("Drag to select the last scan. Ctrl+click to enter a scan number.");
    ImGui::TextDisabled("%d scans selected",last-first+1);]=])
  perception_change(${source} "  bool compare{true}, show_corrected"
    "  bool show_map_points{true}, compare{false}, show_corrected")
  perception_change(${source} [=[      ImGui::TableSetupColumn("Map");]=]
    [=[      ImGui::TableSetupColumn("Method");]=])
  perception_change(${source} [=[        ImGui::PopStyleColor();
        ImGui::TableSetColumnIndex(1); ImGui::Text("%zu", stats[i].accepted);]=]
    [=[        ImGui::PopStyleColor();
        ImGui::SetItemTooltip("Show this method's map and trajectory.");
        ImGui::TableSetColumnIndex(1); ImGui::Text("%zu", stats[i].accepted);]=])
  perception_change(${source} [=[    ImGui::Checkbox("Compare paths", &compare);]=] [=[    ImGui::Checkbox("Map points", &show_map_points);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(192*scale);
    if (ImGui::BeginCombo("##PathDisplay",compare ? "All trajectories" : "Selected trajectory")) {
      if (ImGui::Selectable("Selected trajectory",!compare)) compare = false;
      if (ImGui::Selectable("All trajectories",compare)) compare = true;
      ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("The map always uses the selected result. This setting controls the trajectories.");
    Trace("trajectory_visibility");]=])
  perception_change(${source} [=[    } else if (Displayed().loop_corrected) {
      ImGui::TextDisabled("Gray: original path");
    }
    const int drawn_scan = inspect;
    DrawMap(view, Displayed(), Original(), result->methods, points, compare, anchor, revisit, inspect, scale, nullptr,]=]
    [=[    } else if (Displayed().loop_corrected && compare) {
      ImGui::TextDisabled("Gray: original path");
    }
    const int drawn_scan = inspect;
    const m::MethodResult no_original_path{};
    const std::vector<Vec3> no_map_points;
    DrawMap(view, Displayed(), compare ? Original() : no_original_path, result->methods,
      show_map_points ? points : no_map_points, compare, anchor, revisit, inspect, scale, nullptr,]=])
  perception_change(${source} [=[    const auto & points = VisibleMap();
    ViewControls(view, [&] {view.Fit(points.empty() ? Displayed().map : points);});]=]
    [=[    const auto & scans = Displayed().scans;
    if (scans.empty()) return;
    const auto & style = ImGui::GetStyle();
    const float transport_height = 2*ImGui::GetFrameHeightWithSpacing() + 2*style.WindowPadding.y;
    ImGui::BeginChild("##MapPreview", {0, -transport_height - style.ItemSpacing.y});
    const auto & points = VisibleMap();
    ViewControls(view, [&] {view.Fit(points.empty() ? Displayed().map : points);});]=])
  perception_change(${source} [=[    Trace("trajectory_visibility");
    ImGui::SameLine();
    if (ImGui::Checkbox("LiDAR playback", &show_lidar)) lidar_playback.playing = false;
    Trace("lidar_playback");
    const auto & scans = Displayed().scans;
    if (scans.empty()) return;]=]
    [=[    Trace("trajectory_visibility");]=])
  perception_change(${source} [=[    } else if (Displayed().loop_corrected && compare) {
      ImGui::TextDisabled("Gray: original path");
    }]=] [=[    } else {
      lidar_playback.Advance(scans, inspect, begin, end);
      if (Displayed().loop_corrected && compare) ImGui::TextDisabled("Gray: original path");
    }]=])
  perception_change(${source} [=[    if (show_lidar) {
      lidar_playback.DrawButton(inspect, begin, end, "lidar_play", "lidar_pause");
      ImGui::SameLine();
    }
    ImGui::SetNextItemWidth(150*scale);
    if (ImGui::SliderInt("Inspect scan", &inspect, begin, end)) lidar_playback.playing = false;
    ImGui::SetItemTooltip("You can also click the trajectory to pick a scan.");
    const auto & scan = scans[static_cast<std::size_t>(inspect - begin)];
    ImGui::SameLine();]=] [=[    const auto & scan = scans[static_cast<std::size_t>(inspect - begin)];]=])
  perception_change(${source} [=[    if (ImGui::SmallButton("Use as revisit B") && revisit != inspect) {
      revisit = inspect;
      ClearPreview();
    }
    ImGui::EndDisabled();
  }
};]=] [=[    if (ImGui::SmallButton("Use as revisit B") && revisit != inspect) {
      revisit = inspect;
      ClearPreview();
    }
    ImGui::EndDisabled();
    ImGui::EndChild();
    if (ImGui::BeginChild("##MappingPlayback", {0, transport_height}, ImGuiChildFlags_Borders)) {
      lidar_playback.DrawButton(inspect, begin, end, "lidar_play", "lidar_pause");
      ImGui::SameLine();
      ImGui::BeginDisabled(inspect == begin);
      if (ImGui::Button("Prev")) { --inspect; lidar_playback.playing = false; }
      ImGui::EndDisabled();
      ImGui::SameLine();
      ImGui::BeginDisabled(inspect == end);
      if (ImGui::Button("Next")) { ++inspect; lidar_playback.playing = false; }
      ImGui::EndDisabled();
      ImGui::SameLine();
      if (ImGui::Checkbox("LiDAR overlay", &show_lidar)) lidar_playback.playing = false;
      Trace("lidar_playback");
      ImGui::SetNextItemWidth(-1);
      char timeline[48];
      std::snprintf(timeline,sizeof(timeline),"Scan %%d / %d",end);
      if (ImGui::SliderInt("##InspectScan", &inspect, begin, end, timeline, ImGuiSliderFlags_AlwaysClamp))
        lidar_playback.playing = false;
      ImGui::SetItemTooltip("Drag to inspect a scan or click its position on the trajectory.");
    }
    ImGui::EndChild();
  }
};]=])
  perception_change(${source} [=[    ImGui::BeginDisabled(Processing() || !scan.pose);
    if (ImGui::SmallButton("Use as anchor A") && anchor != inspect) {]=]
    [=[    perception::SameLineIfFits("Use as anchor A    Use as revisit B");
    ImGui::BeginDisabled(Processing() || !scan.pose);
    if (ImGui::SmallButton("Use as anchor A") && anchor != inspect) {]=])
  perception_change(${source} [=[    if (is_live || loading || input.scan_count < 2) return;]=]
    [=[    const auto method = [&](const char* name,bool& selected,bool available,const char* trace,const char* explanation) {
      ImGui::BeginDisabled(!available);
      ImGui::Checkbox(name,&selected);
      if (trace) Trace(trace);
      ImGui::EndDisabled();
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s",explanation);
    };
    const auto registration_methods = [&](bool available,const char* explanation) {
      constexpr std::array traces{"icp_method","gicp_method","ndt_method"};
      for (std::size_t i=0;i<methods.size();++i) {
        if (i) ImGui::SameLine();
        method(m::MethodName(m::kMethods[i]),methods[i],available,traces[i],explanation);
      }
    };
    if (is_live || loading || input.scan_count < 2) {
      const auto* reason=loading ? "Wait for the recording to open." : is_live ? "Open a saved recording to run offline mapping." :
        "Open a saved recording with at least two LiDAR scans.";
      ImGui::BeginDisabled();
      ImGui::Button("Run mapping", {-1, 30*scale});
      ImGui::EndDisabled();
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s",reason);
      ImGui::SeparatorText("Odometry");
      registration_methods(false,reason);
      method("KISS-ICP",kiss_on,false,"kiss_icp",reason);
      method("LOAM features",loam_on,false,nullptr,reason);
      method("Continuous-time ICP",continuous_on,false,nullptr,reason);
      ImGui::SeparatorText("LiDAR + IMU");
      method("Elevator-LIO",elevator_on,false,"elevator_lio",reason);
      method("ESKF-LIO",lio_on,false,"lio",reason);
      method("RKO-LIO",rko_on,false,"rko_lio",reason);
      if (ImGui::Button("Open Elevator-LIO recordings")) perception::OpenElevatorLioExamples();
      ImGui::SeparatorText("LiDAR + wheel odometry");
      method("Kinematic-ICP",kinematic_on,false,nullptr,reason);
      return;
    }]=])
  string(FIND "${${source}}" "    if (lio_ready || rko_ready) {" begin)
  string(FIND "${${source}}" "    if (m::HasKissIcp()) {\n      ImGui::SeparatorText(\"LiDAR + wheel odometry\");" end)
  if(begin LESS 0 OR end LESS_EQUAL begin)
    message(FATAL_ERROR "LiDAR odometry controls changed upstream")
  endif()
  string(SUBSTRING "${${source}}" 0 ${begin} before)
  string(SUBSTRING "${${source}}" ${end} -1 after)
  set(input_panel [=[    ImGui::SeparatorText("LiDAR + IMU");
    const auto* elevator_requirement=lio_worker.empty() ? "The Elevator-LIO engine is unavailable in this build." :
      first_scan.motion_profile!=MotionProfile::Mid360Indoor ? "Choose a MID-360 indoor recording with synchronized IMU." :
      "Prepare this recording's per-point capture times and IMU.";
    method("Elevator-LIO",elevator_on,lio_ready,"elevator_lio",lio_ready ? "Runs the elevator-aware LiDAR and IMU estimator." : elevator_requirement);
    method("ESKF-LIO",lio_on,lio_ready,"lio",lio_ready ? "Uses the Elevator-LIO estimator in ordinary motion mode." : elevator_requirement);
    method("RKO-LIO",rko_on,rko_ready,"rko_lio",rko_worker.empty() ? "The RKO-LIO engine is unavailable in this build." :
      rko_ready ? "Runs LiDAR and IMU odometry using per-point capture times." : "This recording needs synchronized IMU and per-point capture times.");
    if (!lio_ready) {
      if (ImGui::Button("Open Elevator-LIO recordings")) perception::OpenElevatorLioExamples();
    }
    if (lio_ready || rko_ready) {
      if (ImGui::SmallButton("Compare across full recording")) {
        kiss_on=m::HasKissIcp();
        methods={false,!kiss_on,false};
        rko_on=rko_ready;
        lio_on=elevator_on=lio_ready;
        first=1;
        last=maximum;
      }
      Trace("lio_compare_all");
    }
]=])
  set(${source} "${before}${input_panel}${after}")
  perception_change(${source} [=[    if (m::HasKissIcp()) {
      ImGui::Checkbox("KISS-ICP",&kiss_on);
      Trace("kiss_icp");
      ImGui::SetItemTooltip("LiDAR-only odometry. Deskews scans that have per-point timestamps.");
    }
]=] [=[    method("KISS-ICP",kiss_on,m::HasKissIcp(),"kiss_icp",m::HasKissIcp() ?
      "LiDAR-only odometry. Deskews scans that have per-point timestamps." : "KISS-ICP is unavailable in this build.");
]=])
  perception_change(${source} [=[    if (loam_ready) {
      ImGui::Checkbox("LOAM features",&loam_on);
      ImGui::SetItemTooltip("Matches edge and plane features using recorded scan lines.");
    }
    if (continuous_ready) {
      ImGui::Checkbox("Continuous-time ICP",&continuous_on);
      ImGui::SetItemTooltip("Fits motion within each scan using recorded per-point timestamps.");
    }
]=] [=[    method("LOAM features",loam_on,loam_ready,nullptr,!m::HasLoam() ? "LOAM is unavailable in this build." :
      loam_ready ? "Matches edge and plane features using recorded scan lines." : "This recording needs LiDAR ring or scan-line IDs.");
    method("Continuous-time ICP",continuous_on,continuous_ready,nullptr,continuous_ready ?
      "Fits motion within each scan using recorded per-point timestamps." : "This recording needs per-point capture times.");
]=])
  perception_change(${source} [=[    if (m::HasKissIcp()) {
      ImGui::SeparatorText("LiDAR + wheel odometry");
      ImGui::Checkbox("Kinematic-ICP",&kinematic_on);
      if (kinematic_on) {]=] [=[    {
      ImGui::SeparatorText("LiDAR + wheel odometry");
      method("Kinematic-ICP",kinematic_on,m::HasKissIcp() && !wheel.csv.empty(),nullptr,!m::HasKissIcp() ?
        "Kinematic-ICP requires the KISS-ICP backend." : wheel.csv.empty() ? "Open a wheel-pose CSV aligned to this recording." :
        "Uses the wheel poses and the LiDAR-to-robot calibration below.");
      if (m::HasKissIcp()) {]=])
  perception_change(${source} [=[        if (ImGui::CollapsingHeader("LiDAR to robot calibration",ImGuiTreeNodeFlags_DefaultOpen)) {]=]
    [=[        if (kinematic_on && ImGui::CollapsingHeader("LiDAR to robot calibration",ImGuiTreeNodeFlags_DefaultOpen)) {]=])
  set(run_mapping [=[    const bool any_method=std::any_of(methods.begin(),methods.end(),[](bool on) {return on;}) ||
      (kiss_on && m::HasKissIcp()) || (lio_ready && (lio_on || elevator_on)) || (rko_ready && rko_on) ||
      (loam_ready && loam_on) || (continuous_ready && continuous_on) ||
      (kinematic_on && m::HasKissIcp() && !wheel.csv.empty());
    ImGui::BeginDisabled(first >= last || !any_method);
    ImGui::PushStyleColor(ImGuiCol_Button,ui::SelectionColor());
    if (ImGui::Button("Run mapping", {-1, 30*scale})) Start(frames,ground);
    ImGui::PopStyleColor();
    Trace("run");
    ImGui::EndDisabled();
]=])
  set(source_readiness [=[    const bool loam_ready=m::HasLoam() && m::CanUseScanRings(first_scan);
    const bool continuous_ready=m::CanUseScanTiming(first_scan);
]=])
  set(lio_readiness [=[    const bool timed=m::HasLioPointTiming(first_scan);
    const bool lio_ready=timed && first_scan.motion_profile==MotionProfile::Mid360Indoor && !lio_worker.empty();
    const bool rko_ready=timed && !rko_worker.empty();
]=])
  perception_change(${source} "    const auto & first_scan=frames.at(input.first_index);\n    method(\"KISS-ICP\""
    "    method(\"KISS-ICP\"")
  perception_change(${source} "${source_readiness}" "")
  perception_change(${source} "${lio_readiness}" "")
  perception_change(${source} "    ImGui::Spacing();\n${run_mapping}" "")
  set(odometry_controls "    ImGui::SeparatorText(\"Odometry\");\n    constexpr std::array method_traces")
  perception_change(${source} "${odometry_controls}"
    "    const auto & first_scan=frames.at(input.first_index);\n${source_readiness}${lio_readiness}${run_mapping}${odometry_controls}")
  perception_change(${source} [=[    constexpr std::array method_traces{"icp_method","gicp_method","ndt_method"};
    for (std::size_t i = 0; i < methods.size(); ++i) {
      if (i) ImGui::SameLine();
      ImGui::Checkbox(m::MethodName(m::kMethods[i]), &methods[i]);
      Trace(method_traces[i]);
    }]=] [=[    registration_methods(true,"Registers scans using the selected odometry method.");]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

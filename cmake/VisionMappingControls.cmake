# Show the recording, map action and saved result before optional mapping controls.
function(perception_vision_mapping_controls source)
  perception_change(${source} [=[  bool work_fit_pending{true},work_show_preview{};]=]
    [=[  bool work_fit_pending{true},work_show_preview{},work_show_input{};
  bool work_was_building{},work_follow_build{};
  int work_input_index{};]=])
  perception_change(${source} [=[#include <fstream>]=] [=[#include <fstream>
#include <functional>]=])
  perception_change(${source} [=[void DrawSceneViewport(Renderer& renderer,const Scene& scene,Camera& camera,ImVec2 area,float minimum_distance) {]=]
    [=[void DrawSceneViewport(Renderer& renderer,const Scene& scene,Camera& camera,ImVec2 area,float minimum_distance,
                       const std::function<void(bool)>& update_camera={}) {]=])
  perception_change(${source} [=[  const auto& input=ImGui::GetIO();
  if(ImGui::IsItemActive()) {
    const bool left=ImGui::IsMouseDragging(ImGuiMouseButton_Left,0.f);]=]
    [=[  const auto& input=ImGui::GetIO();
  bool moved=false;
  if(ImGui::IsItemActive()) {
    const bool left=ImGui::IsMouseDragging(ImGuiMouseButton_Left,0.f);]=])
  perception_change(${source} [=[    if(pan) {
      PanCamera(camera,input.MouseDelta.x,input.MouseDelta.y,area.y);]=]
    [=[    moved=(pan||left)&&(input.MouseDelta.x!=0.f||input.MouseDelta.y!=0.f);
    if(pan) {
      PanCamera(camera,input.MouseDelta.x,input.MouseDelta.y,area.y);]=])
  perception_change(${source} [=[  if(ImGui::IsItemHovered()&&input.MouseWheel!=0)
    camera.distance=std::clamp(camera.distance*std::pow(.9f,input.MouseWheel),minimum_distance,2000.f);
  if(!ImGui::IsItemVisible())return;]=]
    [=[  if(ImGui::IsItemHovered()&&input.MouseWheel!=0) {
    camera.distance=std::clamp(camera.distance*std::pow(.9f,input.MouseWheel),minimum_distance,2000.f);
    moved=true;
  }
  if(update_camera)update_camera(moved);
  if(!ImGui::IsItemVisible())return;]=])
  perception_change(${source} [=[void FitWorkbenchView(Ui& u) {]=] [=[void FitWorkbenchView(Ui& u,ImVec2 area) {]=])
  perception_change(${source} [=[  u.work_camera.distance=float(std::max({hi.x-lo.x,hi.y-lo.y,hi.z-lo.z,1.})*1.4);]=]
    [=[  if(area.x<=0.f||area.y<=0.f) {
    u.work_camera.distance=float(std::max({hi.x-lo.x,hi.y-lo.y,hi.z-lo.z,1.})*1.4);
    return;
  }
  const auto [forward,right,up]=CameraBasis(u.work_camera);
  const auto dot=[](Vec3 a,Vec3 b){return a.x*b.x+a.y*b.y+a.z*b.z;};
  const double aspect=double(area.x)/area.y;
  const double half_height=.88*(u.work_camera.top?TopViewHalfHeightScale:std::tan(CameraHalfFov));
  double distance=1.;
  // Fit the projected bounds using the renderer's perspective or top-view camera.
  for(const double x:{lo.x,hi.x})for(const double y:{lo.y,hi.y})for(const double z:{lo.z,hi.z}) {
    const auto offset=Sub({x,y,z},u.work_camera.target);
    const double depth=dot(forward,offset);
    const double span=std::max(std::abs(dot(right,offset))/aspect,std::abs(dot(up,offset)));
    distance=std::max({distance,.15-depth,span/half_height-(u.work_camera.top?0.:depth)});
  }
  u.work_camera.distance=float(distance);]=])
  perception_change(${source} [=[          u.vo_first=0;u.map_first=0;u.map_last=-1;u.work_show_preview=false;u.perception_scene=false;]=]
    [=[          u.vo_first=0;u.map_first=0;u.map_last=-1;u.work_show_preview=false;u.work_show_input=false;u.perception_scene=false;]=])
  perception_change(${source} [=[      const bool has_timeline=s.source.value("count",0)>1&&((u.page==0&&!IsSurround(s))||]=] [=[      if(u.page!=7&&u.work_show_input) {
        u.work_show_input=false;
        u.needs_frame=true;
      }
      const bool has_timeline=s.source.value("count",0)>1&&((u.page==0&&!IsSurround(s))||]=])
  perception_change(${source} [=[  ImGui::SeparatorText("Dataset");
  if(s.source.empty())Muted("No recording selected");
  else {
    const auto name=RecordingName(s,datasets);
    ImGui::TextWrapped("%s",name.c_str());
    ImGui::TextDisabled("%d frames",frames);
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
    if(ImGui::CollapsingHeader("Frame range",ImGuiTreeNodeFlags_SpanLabelWidth)) {]=] [=[  const float toolbar_height=std::max(28.f,ImGui::GetFrameHeight());
  const bool building_map=s.busy&&s.operation=="mapping";
  const bool finishing_build=!building_map&&u.work_was_building;
  if(building_map&&!u.work_was_building&&!s.mapping_resuming) {
    u.work_follow_build=true;
    u.work_fit_pending=true;
  }
  u.work_was_building=building_map;
  const auto vision_input=std::filesystem::u8path(active_path);
  const auto prepared=perception::PreparedVisionRecording(vision_input);
  const bool raw_prepared=!can_map&&saved_kind=="empty"&&prepared.has_value();
  const bool prepared_scene=raw_prepared||(kind=="scene"&&prepared.has_value());
  std::optional<perception::PreparedVisionScene> label_scene;
  if(prepared_scene&&kind=="scene"&&report.contains("timestamp_ns")&&report.at("timestamp_ns").is_number_integer()) {
    label_scene=perception::PreparedVisionScene{Field(report,"scene_id"),report.at("timestamp_ns").get<std::int64_t>(),
      Field(report,"timestamp_domain"),Field(report,"frame_id")};
  }
  const bool stereo_input=s.source.value("stereo_mapping_supported",false);
  const char* input_view=stereo_input?"mapping_stereo":"mapping_rgbd";
  const auto request_input_frame=[&](int index) {
    u.playing=false;
    u.needs_frame=false;
    u.work_input_index=index;
    u.pending_ticket=backend.Frame(index,false,input_view,"annotation",s.source_generation,u.preview_width);
  };
  const auto clamp_last=[&] {
    const int max_last=std::min(frames-1,u.map_first+MaxMappingFrames-1);
    u.map_last=u.map_last<0?max_last:std::clamp(u.map_last,u.map_first+1,max_last);
  };
  if(can_map) {
    u.map_first=std::clamp(u.map_first,0,frames-2);
    clamp_last();
  }
  const bool resume_available=can_map&&Backend::CanResumeMapping(s,active_path,u.map_first,u.map_last-u.map_first+1);
  const bool preserve_camera_on_input=building_map||finishing_build||
    (has_session&&s.paused_mapping_generation==s.source_generation);
  const auto launch_map=[&](bool resume) {
    u.playing=false;
    if(!resume)u.work_fit_pending=true;
    u.work_show_preview=false;
    if(u.work_show_input)u.needs_frame=true;
    u.work_show_input=false;
    backend.RunMapping(active_path,u.map_first,u.map_last-u.map_first+1,resume);
  };
  ImGui::SeparatorText("Input recording");
  if(s.source.empty())Muted("No recording selected");
  else {
    auto name=prepared?prepared->name:RecordingName(s,datasets);
    if(can_map) {
      const auto detail=name.find(" — ");
      if(detail!=std::string::npos)name.resize(detail);
    }
    ImGui::TextWrapped("%s",name.c_str());
    if(!active_path.empty()&&ImGui::BeginItemTooltip()) {
      ImGui::PushTextWrapPos(ImGui::GetFontSize()*30.f);
      ImGui::TextUnformatted(active_path.c_str());
      ImGui::PopTextWrapPos();
      ImGui::EndTooltip();
    }
    if(can_map) {
      ImGui::TextDisabled("%s",stereo_input?"Calibrated stereo":"Registered RGB-D");
      ImGui::TextDisabled("Frames %d–%d of %d",u.map_first+1,u.map_last+1,frames);
    } else if(prepared_scene) {
      ImGui::TextDisabled("Frame %zu of %zu",prepared->frame_number,prepared->frame_count);
      const bool has_review=(raw_prepared||label_scene)&&
        perception::DrawPreparedVisionRecordingReview(vision_input,label_scene,s.busy,toolbar_height);
      if(has_review)u.work_show_input=false;
      else if(ImGui::Button(u.work_show_input?"Back to 3D scene":"View camera frame",{-1,toolbar_height}))
        u.work_show_input=!u.work_show_input;
    } else if(frames>0)ImGui::TextDisabled("%d frame%s",frames,frames==1?"":"s");
  }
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
      if(resume_available) {
        SameLineIfFits("Start over");
        if(ImGui::SmallButton("Start over"))launch_map(false);
      }
    }
    ImGui::EndDisabled();
  };
  if(can_map) {
    ImGui::BeginDisabled(s.busy);
    if(ImGui::Button(u.work_show_input?"Back to map":"View input frames",{-1,toolbar_height})) {
      u.work_show_input=!u.work_show_input;
      if(u.work_show_input)request_input_frame(std::clamp(s.index,u.map_first,u.map_last));
      else u.needs_frame=true;
    }
    if(ImGui::Button("Change dataset",{-1,toolbar_height}))ShowDatasetPicker(u,DatasetPurpose::Mapping,true);
    ImGui::Spacing();]=])
  perception_change(${source} [=[    if(PrimaryButton("Build 3D map",{-1,0})) {
      u.playing=false;
      u.work_fit_pending=true;
      u.work_show_preview=false;
      backend.RunMapping(active_path,u.map_first,count);
    }]=] [=[    const auto build_label=resume_available||(building_map&&s.mapping_resuming)?"Continue mapping":"Build 3D map";
    if(PrimaryButton(build_label,{-1,0}))launch_map(resume_available);]=])
  perception_change(${source} [=[      ImGui::SetNextItemWidth(64.f);
      ImGui::InputInt("First",&u.map_first,0);
      u.map_first=std::clamp(u.map_first,0,frames-2);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(64.f);
      ImGui::InputInt("Last",&u.map_last,0);
      clamp_last();]=] [=[      int first=u.map_first+1;
      int last=u.map_last+1;
      ImGui::SetNextItemWidth(64.f);
      if(ImGui::InputInt("First",&first,0))u.map_first=std::clamp(first,1,frames-1)-1;
      ImGui::SameLine();
      ImGui::SetNextItemWidth(64.f);
      if(ImGui::InputInt("Last",&last,0))u.map_last=std::clamp(last,1,frames)-1;
      clamp_last();]=])
  perception_change(${source} [=[      u.work_fit_pending=true;
      u.work_show_preview=false;]=] [=[      u.work_fit_pending=true;
      u.work_show_preview=false;
      if(u.work_show_input)u.needs_frame=true;
      u.work_show_input=false;]=])
  perception_change(${source} [=[    if(action=="localize"||action=="plan")u.work_show_preview=true;]=] [=[    if(action=="localize"||action=="plan") {
      u.work_show_preview=true;
      if(u.work_show_input)u.needs_frame=true;
      u.work_show_input=false;
    }]=])
  perception_change(${source} [=[    ImGui::Text("Frames %d to %d",first,last);
    ImGui::Text("%d / %d processed",report.value("processed_frames",0),last-first+1);
    ImGui::Text("%d poses   %d points",report.value("accepted_poses",0),report.value("cloud_points",0));]=]
    [=[    const int processed=report.value("processed_frames",0);
    const int tracked=report.value("accepted_poses",0);
    ImGui::Text("%d / %d frames processed",processed,last-first+1);
    if(tracked<processed)ImGui::TextDisabled("%d / %d poses tracked",tracked,processed);
    ImGui::Text("%d points",report.value("cloud_points",0));]=])
  perception_change(${source} [=[  if(has_session&&report.value("processed_frames",0)>0) {]=]
    [=[  if(has_session&&report.value("processed_frames",0)>0&&!building_map) {]=])
  perception_change(${source} [=[      Muted(directory);
      if(ImGui::Button("Copy saved folder"))ImGui::SetClipboardText(directory.c_str());]=]
    [=[      if(ImGui::Button("Copy saved folder"))ImGui::SetClipboardText(directory.c_str());
      if(ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize()*30.f);
        ImGui::TextUnformatted(directory.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
      }]=])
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
  perception_change(${source} [=[  if(u.open_localization||u.open_grid_tools||u.open_scene_tools)
    ImGui::SetNextItemOpen(true);]=] [=[  const bool mapping_camera=can_map&&has_session&&!u.work_show_input&&report.value("processed_frames",0)>0&&
    (!building_map||s.completed>0)&&!report.contains("localization");
  if(mapping_camera) {
    const bool live_camera=workspace.contains("mapping_input");
    if(u.work_image.handle&&u.work_image.width>0&&u.work_image.height>0&&
        (live_camera||Field(workspace,"preview_kind")=="frame")) {
      const int index=live_camera?workspace.at("mapping_input").at("index").get<int>():report.value("preview_frame",-1);
      const char* camera=stereo_input?"Left camera":"RGB camera";
      ImGui::TextDisabled("%s / frame %d",camera,index+1);
      const auto room=ImGui::GetContentRegionAvail();
      const float height=std::clamp(room.y-32.f,64.f,160.f);
      const float scale=std::min(room.x/u.work_image.width,height/u.work_image.height);
      ImGui::Image(ImTextureID(u.work_image.handle),{u.work_image.width*scale,u.work_image.height*scale});
    } else if(workspace.contains("input_preview_error")) {
      Muted("Input image unavailable");
      if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",Field(workspace,"input_preview_error").c_str());
    }
  }
  if(u.open_localization||u.open_grid_tools||u.open_scene_tools)
    ImGui::SetNextItemOpen(true);]=])
  perception_change(${source} [=[ImGui::CollapsingHeader("Scene import and teacher boxes",ImGuiTreeNodeFlags_SpanLabelWidth)]=]
    [=[ImGui::CollapsingHeader("Scene boxes",ImGuiTreeNodeFlags_SpanLabelWidth)]=])
  perception_change(${source} [=[ImGui::CollapsingHeader("Occupancy grid / A*",grid_flags)]=]
    [=[ImGui::CollapsingHeader("Occupancy grid",grid_flags)]=])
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
  perception_change(${source} [=[  ImGui::SeparatorText(kind=="scene"?"3D scene":kind=="occupancy_grid"?"Occupancy grid":"3D map");]=] [=[  if(can_map&&u.work_show_input) {
    if(!s.busy&&!u.pending_ticket&&(u.work_input_index<u.map_first||u.work_input_index>u.map_last))
      request_input_frame(std::clamp(u.work_input_index,u.map_first,u.map_last));
    ImGui::BeginDisabled(s.busy||u.pending_ticket||u.work_input_index<=u.map_first);
    if(ImGui::Button("Previous frame",{0,toolbar_height}))request_input_frame(u.work_input_index-1);
    ImGui::EndDisabled();
    SameLineIfFits("Next frame");
    ImGui::BeginDisabled(s.busy||u.pending_ticket||u.work_input_index>=u.map_last);
    if(ImGui::Button("Next frame",{0,toolbar_height}))request_input_frame(u.work_input_index+1);
    ImGui::EndDisabled();
    char frame_position[64];
    std::snprintf(frame_position,sizeof(frame_position),"Frame %d of %d",u.work_input_index+1,frames);
    SameLineIfFits(frame_position);
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled("%s",frame_position);
    if(!u.pending_ticket&&s.error.empty()&&u.image.handle&&u.image.width>0&&u.image.height>0&&
        Field(s.frame,"view")==input_view&&s.index==u.work_input_index) {
      const auto& panels=s.frame.at("input_panels");
      const auto area=ImGui::GetContentRegionAvail();
      const auto label_height=ImGui::GetTextLineHeightWithSpacing();
      const float scale=std::min(area.x/u.image.width,(area.y-label_height)/u.image.height);
      if(scale>0.f) {
        const auto width=u.image.width*scale;
        const auto start=ImGui::GetCursorPosX()+(area.x-width)*.5f;
        ImGui::SetCursorPosX(start);
        ImGui::TextUnformatted(panels.at(0).get_ref<const std::string&>().c_str());
        ImGui::SameLine(start+width*.5f);
        ImGui::TextUnformatted(panels.at(1).get_ref<const std::string&>().c_str());
        ImGui::SetCursorPosX(start);
        ImGui::Image(ImTextureID(u.image.handle),{width,u.image.height*scale});
      }
    } else if(s.error.empty())Muted("Loading input frames...");
    ImGui::EndChild();
    ImGui::EndTable();
    return;
  }
  if(prepared_scene&&!can_map&&u.work_show_input) {
    if(u.image.handle&&u.image.width>0&&u.image.height>0) {
      const auto area=ImGui::GetContentRegionAvail();
      const float scale=std::min(area.x/u.image.width,area.y/u.image.height);
      if(scale>0.f) {
        const float width=u.image.width*scale;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX()+(area.x-width)*.5f);
        ImGui::Image(ImTextureID(u.image.handle),{width,u.image.height*scale});
      }
    }
    ImGui::EndChild();
    ImGui::EndTable();
    return;
  }
  if(kind=="occupancy_grid")ImGui::SeparatorText("Occupancy grid");]=])
  perception_change(${source} [=[  if(!can_map&&kind=="empty") {]=] [=[  if(!can_map&&kind=="empty"&&!raw_prepared) {]=])
  perception_change(${source} [=[  Scene work_scene;]=] [=[  Scene work_scene;
  std::uint64_t work_point_source{};
  std::size_t work_recorded_points{};
  std::string work_points_error;]=])
  perception_change(${source} [=[  if(!stale_map&&u.work_built!=s.workspace_revision) {]=]
    [=[  const bool sensor_local_scan=raw_prepared||(label_scene&&label_scene->coordinates=="lidar_flu");
  const auto fit_view=[&](ImVec2 area) {
    FitWorkbenchView(u,has_session?area:ImVec2{});
    if(u.work_recorded_points&&sensor_local_scan) {
      u.work_camera.target={0.,0.,-1.};
      u.work_camera.distance=std::min(u.work_camera.distance,65.f);
    }
  };
  if(!stale_map&&(u.work_built!=s.workspace_revision||
      ((raw_prepared||kind=="scene"||u.work_recorded_points)&&u.work_point_source!=s.source_generation))) {]=])
  perception_change(${source} [=[    const auto& primitives=workspace.contains("primitives")?workspace.at("primitives"):empty;]=]
    [=[    const auto& primitives=!raw_prepared&&workspace.contains("primitives")?workspace.at("primitives"):empty;]=])
  perception_change(${source} [=[    if((was_empty||u.work_fit_pending)&&(!u.work_scene.lines.empty()||!u.work_scene.points.empty())) {]=] [=[    u.work_recorded_points=0;
    u.work_points_error.clear();
    u.work_point_source=s.source_generation;
    if(raw_prepared||label_scene) {
      try {
        const auto points=perception::PreparedVisionLidarPoints(vision_input,label_scene);
        u.work_scene.points.reserve(u.work_scene.points.size()+points.size());
        for(const auto& point:points) {
          const float shade=sensor_local_scan?std::clamp((point[2]+2.f)/5.f,0.f,1.f):.55f;
          u.work_scene.points.push_back(V({point[0],point[1],point[2]},
            {.32f+.35f*shade,.51f+.25f*shade,.61f+.23f*shade,1.f}));
        }
        u.work_recorded_points=points.size();
      } catch(const std::exception& error) {
        u.work_points_error=error.what();
      }
    }
    if(!u.work_scene.lines.empty()||!u.work_scene.points.empty()) {]=])
  perception_change(${source} [=[      FitWorkbenchView(u);
      u.work_fit_pending=false;]=] [=[      u.work_fit_pending|=was_empty||u.work_recorded_points||
        (has_session&&u.work_follow_build&&(building_map||finishing_build));]=])
  perception_change(${source} [=[    u.work_built=s.workspace_revision;
  }]=] [=[    u.work_built=s.workspace_revision;
  }
  if(kind=="scene"||raw_prepared) {
    if(!u.work_points_error.empty())ImGui::TextWrapped("%s",u.work_points_error.c_str());
    else if(u.work_recorded_points)ImGui::TextDisabled("LiDAR scan / %zu points",u.work_recorded_points);
    else if(u.work_scene.points.empty()&&!u.work_scene.lines.empty())ImGui::TextDisabled("Annotations only / no matching LiDAR scan");
  }]=])
  perception_change(${source} [=[  if(kind=="scene"||raw_prepared) {
    if(!u.work_points_error.empty())]=] [=[  if(kind=="scene"||raw_prepared) {
    const auto model=Field(report.value("provenance",Json::object()),"model_id");
    if(Field(report,"source")=="ground_truth")ImGui::TextDisabled("Dataset labels");
    else if(!model.empty()) {
      if(report.contains("counts")&&report.at("counts").value("polylines",0)>0)
        ImGui::TextDisabled("%s / %zu BEV vectors",model.c_str(),report.at("counts").at("polylines").get<std::size_t>());
      else ImGui::TextDisabled("%s",model.c_str());
    }
    if(!u.work_points_error.empty())]=])
  perception_change(${source} [=[  if(u.work_image.handle&&kind!="empty"&&(!has_session||report.value("processed_frames",0)>0)) {
    const bool grid_preview=has_grid&&Field(workspace,"preview_kind")!="frame";
    if(kind!="occupancy_grid"&&ImGui::SmallButton(u.work_show_preview?"Show 3D map":grid_preview?"Show grid preview":"Show frame preview"))
      u.work_show_preview=!u.work_show_preview;
    if(u.work_show_preview||kind=="occupancy_grid") {
      if(!grid_preview&&report.contains("localization"))
        ImGui::TextDisabled("Query frame %d",report.at("localization").value("query_frame",0));
      else if(!grid_preview&&report.contains("preview_frame"))ImGui::TextDisabled("Frame %d",report.at("preview_frame").get<int>());
      const auto size=ImGui::GetContentRegionAvail();
      const float scale=std::min(size.x/u.work_image.width,std::max(1.f,size.y)/u.work_image.height);
      ImGui::Image(ImTextureID(u.work_image.handle),{u.work_image.width*scale,u.work_image.height*scale});
      ImGui::EndChild();
      ImGui::EndTable();
      return;
    }
    ImGui::SameLine();
  }
  if(!stale_map&&(!u.work_scene.lines.empty()||!u.work_scene.points.empty())) {
    if(ImGui::Button(u.work_camera.top?"Perspective":"Top view"))u.work_camera.top=!u.work_camera.top;
    ImGui::SameLine();
    if(ImGui::Button("Fit map"))FitWorkbenchView(u);]=] [=[  const bool mapping_waiting=building_map&&s.completed==0;
  const bool has_result_preview=!mapping_waiting&&u.work_image.handle&&kind!="empty"&&
    (!has_session||report.value("processed_frames",0)>0);
  const bool grid_preview=has_grid&&Field(workspace,"preview_kind")!="frame";
  const bool has_query_preview=report.contains("localization");
  const bool can_toggle_result=has_result_preview&&kind!="occupancy_grid"&&(!can_map||grid_preview||has_query_preview);
  const auto toolbar_toggle=[&](const char* label,bool active) {
    return active?PrimaryButton(label,{0,toolbar_height}):ImGui::Button(label,{0,toolbar_height});
  };
  if(can_toggle_result) {
    const char* label=grid_preview?"Grid preview":has_query_preview?"Localization preview":"Frame preview";
    if(toolbar_toggle(label,u.work_show_preview))u.work_show_preview=!u.work_show_preview;
  }
  const bool show_result_preview=has_result_preview&&(kind=="occupancy_grid"||(can_toggle_result&&u.work_show_preview));
  const bool has_map=!mapping_waiting&&!stale_map&&(!u.work_scene.lines.empty()||!u.work_scene.points.empty());
  if(has_map) {
    if(can_toggle_result)SameLineIfFits("Top view");
    ImGui::BeginDisabled(show_result_preview);
    if(toolbar_toggle("Top view",u.work_camera.top)) {
      u.work_camera.top=!u.work_camera.top;
      if(has_session&&building_map&&u.work_follow_build)u.work_fit_pending=true;
    }
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",u.work_camera.top?"Switch to perspective":"Look down at the map");
    const char* fit=kind=="scene"||raw_prepared
      ?(u.work_recorded_points?(sensor_local_scan?"Center scan":"Fit scan"):"Fit scene"):"Fit map";
    SameLineIfFits(fit);
    if(ImGui::Button(fit,{0,toolbar_height})) {
      u.work_fit_pending=true;
      if(preserve_camera_on_input)u.work_follow_build=false;
    }
    ImGui::EndDisabled();
  }
  if(show_result_preview) {
    if(!grid_preview&&has_query_preview)
      ImGui::TextDisabled("Query frame %d",report.at("localization").value("query_frame",0)+1);
    else if(!grid_preview&&report.contains("preview_frame"))ImGui::TextDisabled("Frame %d",report.at("preview_frame").get<int>()+1);
    const auto size=ImGui::GetContentRegionAvail();
    const float scale=std::min(size.x/u.work_image.width,std::max(1.f,size.y)/u.work_image.height);
    ImGui::Image(ImTextureID(u.work_image.handle),{u.work_image.width*scale,u.work_image.height*scale});
    ImGui::EndChild();
    ImGui::EndTable();
    return;
  }
  if(has_map) {]=])
  perception_change(${source} [=[    DrawSceneViewport(renderer,u.work_scene,u.work_camera,area,.3f);
    SceneViewportHelp(u.work_camera);]=] [=[    DrawSceneViewport(renderer,u.work_scene,u.work_camera,area,.3f,[&](bool moved) {
      if(moved&&preserve_camera_on_input) {
        u.work_follow_build=false;
        u.work_fit_pending=false;
      }
      if(u.work_fit_pending) {
        fit_view(area);
        u.work_fit_pending=false;
      }
    });
    if(building_map) {
      const int previewed=report.value("processed_frames",0);
      const int tracked=report.value("accepted_poses",0);
      ImGui::TextDisabled("Preview through frame %d",report.value("first_frame",0)+previewed);
      if(tracked<previewed&&ImGui::IsItemHovered())ImGui::SetTooltip("%d / %d poses tracked",tracked,previewed);
    } else SceneViewportHelp(u.work_camera);]=])
  set(${source} "${${source}}" PARENT_SCOPE)
endfunction()

# Studio feeds either dataset labels or packed RGB through the renderer's
# existing integer attribute. The source cloud and its annotations stay intact.
function(perception_camera_color_shader)
  set(source "src/viewer/render/gl_programs.cpp")
  get_target_property(sources lidar_viewer_rendering SOURCES)
  if(NOT source IN_LIST sources)
    message(FATAL_ERROR "LiDAR renderer shader source changed upstream")
  endif()
  set(original "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
  file(READ "${original}" shader)
  perception_change(shader "      if (u_color_mode == 3) {" [=[      if (u_color_mode == 5 || u_color_mode == 6) {
        if (v_label < 0) {
          if (u_color_mode == 6) discard;
          frag_color = vec4(0.33, 0.38, 0.43, 1.0);
        } else {
          ivec3 rgb = ivec3(v_label >> 16, (v_label >> 8) & 255, v_label & 255);
          frag_color = vec4(vec3(rgb) / 255.0, 1.0);
        }
        return;
      }
      if (u_color_mode == 3) {]=])
  set(generated "${CMAKE_CURRENT_BINARY_DIR}/perception/gl_programs.cpp")
  file(CONFIGURE OUTPUT "${generated}" CONTENT "@shader@" @ONLY)
  list(REMOVE_ITEM sources "${source}")
  list(APPEND sources "${generated}")
  set_property(TARGET lidar_viewer_rendering PROPERTY SOURCES "${sources}")
  target_include_directories(lidar_viewer_rendering PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/viewer/render")
endfunction()

function(perception_camera_color_viewer variable)
  set(code "${${variable}}")
  string(PREPEND code "#include \"perception/lidar_camera_rgb.hpp\"\n")
  perception_change(code "  int color_mode{0};" [=[  int color_mode{0};
  perception::CameraRgbView camera_rgb;]=])
  perception_change(code "void UploadFrame(ViewerState & state)" [=[const perception::SessionFrame* CameraRgbCapture(const ViewerState& state)
{
  if (state.live_mode || state.current_index >= state.frames.size()) return nullptr;
  return perception::MatchedLidarFrame(state.frames[state.current_index], state.current_index);
}

void UploadFrame(ViewerState & state)]=])
  perception_change(code "state.renderer->UploadPoints(frame.points,labels ? &labels->point_labels : nullptr);"
    [=[const auto* attributes = state.camera_rgb.ready() ? &state.camera_rgb.result().pixels :
    labels ? &labels->point_labels : nullptr;
  state.renderer->UploadPoints(frame.points, attributes);]=])
  # Pair the colors with playback geometry before committing either to the canvas.
  perception_change(code [=[struct GeometryWork
{]=] [=[struct GeometryWork
{
  std::optional<perception::CameraRgbJob> rgb;]=])
  perception_change(code "  work.base_frame = std::move(base);" [=[  work.base_frame = std::move(base);
  if (state.color_mode == 3 && !state.live_mode && index && *index < state.frames.size()) {
    if (const auto* capture = perception::MatchedLidarFrame(state.frames[*index], *index))
      work.rgb = perception::CameraRgbJob{*capture, state.camera_rgb.channel, {}};
  }]=])
  perception_change(code "      work.applied_exclusions = std::move(options.exclusions);"
    [=[      if (work.rgb && result.display.frame)
        work.rgb->colors = perception::ColorLidarPoints(work.rgb->capture, *result.display.frame,
                                                      result.coordinates, work.rgb->channel);
      work.applied_exclusions = std::move(options.exclusions);]=])
  perception_change(code "  StoreGeometryResult(state, work.result, !state.geometry_roi_only);"
    [=[  StoreGeometryResult(state, work.result, !state.geometry_roi_only);
  if (work.rgb && state.color_mode == 3)
    state.camera_rgb.Adopt(std::move(*work.rgb), state.display_frame);]=])
  perception_change(code "  if (has_input && state.ground_removal_enabled && state.ground_removed_count>0 &&"
    [=[  if (has_input && (!state.camera_rgb.ready() || (panorama && state.camera.panorama.color_mode == 0)) &&
      state.ground_removal_enabled && state.ground_removed_count>0 &&]=])
  perception_change(code "state.color_mode = std::clamp(ParseStrictInt(value), 0, 2);"
                         "state.color_mode = std::clamp(ParseStrictInt(value), 0, 3);")
  perception_change(code "state->color_mode = (state->color_mode + 1) % 3;"
                         "state->color_mode = (state->color_mode + 1) % (CameraRgbCapture(*state) ? 4 : 3);")
  perception_change(code [=[Intensity\0Height\0Uniform\0"]=] [=[Intensity\0Height\0Uniform\0Camera RGB\0"]=])
  perception_change(code [=[      ImGui::TextDisabled("Point size");ImGui::SetNextItemWidth(-1);]=]
    [=[      if (state.color_mode == 3 && (!panorama || (state.camera.panorama.color_mode != 0 && !labels)))
        state.camera_rgb.DrawControls(CameraRgbCapture(state));
      ImGui::TextDisabled("Point size");ImGui::SetNextItemWidth(-1);]=])
  perception_change(code [=[      const bool uploaded_frame = canvas_visible && state.frame_dirty;
      if (uploaded_frame) {]=] [=[      const auto& annotations = state.DisplayedFrame().annotations;
      const bool show_labels = state.dataset_show_labels && annotations && !annotations->point_labels.empty();
      const auto* capture = state.color_mode == 3 && !show_labels ? CameraRgbCapture(state) : nullptr;
      const bool colors_changed = canvas_visible &&
        state.camera_rgb.Update(capture, state.display_frame, state.roi_frame);
      const bool uploaded_frame = canvas_visible && state.frame_dirty;
      if (uploaded_frame || colors_changed) {]=])
  perception_change(code [=[          state.dataset_show_labels && display.annotations && !display.annotations->point_labels.empty() ? 3 : state.color_mode;]=]
    [=[          show_labels ? 3 : state.color_mode != 3 ? state.color_mode :
          !state.camera_rgb.ready() ? 2 : state.camera_rgb.matched_only ? 6 : 5;]=])
  set("${variable}" "${code}" PARENT_SCOPE)
endfunction()

#include "industrial_study.hpp"
#include "industrial_image.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <memory>
#include <algorithm>
#include <cstdio>

namespace perception::industrial {
namespace {
std::unique_ptr<studio::render::Renderer> preview_renderer;
studio::render::Texture preview_texture;
std::filesystem::path preview_file;
std::string preview_run;
int preview_frame{};
int preview_display{};

void DrawStudyImages(const Json& render, const std::string& run, const char* selector, bool stereo = false)
{
  if (!render.contains("preview_frames") || render.at("preview_frames").empty()) return;
  if (preview_run != run) {
    preview_run = run; preview_frame = 0;
    preview_display = render.value("preferred_display", "rgb") == "depth" ? 1 : 0;
  }
  const auto& frames = render.at("preview_frames");
  preview_frame = std::clamp(preview_frame, 0, static_cast<int>(frames.size()) - 1);
  if (!stereo) {
    ImGui::SetNextItemWidth(310);
    if (ImGui::BeginCombo(selector, frames.at(preview_frame).at("label").get_ref<const std::string&>().c_str())) {
      for (std::size_t index = 0; index < frames.size(); ++index) {
        if (ImGui::Selectable(frames[index].at("label").get_ref<const std::string&>().c_str(), index == static_cast<std::size_t>(preview_frame)))
          preview_frame = static_cast<int>(index);
      }
      ImGui::EndCombo();
    }
  }
  const auto& selected = frames.at(preview_frame);
  const bool depth_only = render.value("depth_only", false);
  if (selected.contains("depth_file") && !depth_only) {
    if (!stereo) ImGui::SameLine();
    ImGui::SetNextItemWidth(stereo ? 200 : 110);
    ImGui::Combo("Display", &preview_display, stereo ? "Pair and disparity\0Depth\0" : "RGB\0Depth\0");
  }
  const bool depth_selected = selected.contains("depth_file") && (depth_only || preview_display == 1);
  if (depth_selected && selected.contains("depth_range_m")) {
    const auto& range = selected.at("depth_range_m");
    if (stereo) ImGui::TextDisabled("Depth display %.3f to %.3f m · missing predictions: magenta", range.at(0).get<double>(), range.at(1).get<double>());
    else if (selected.contains("depth_error_limit_m")) ImGui::TextDisabled("Shared depth %.3f to %.3f m (blue to red) · error 0 to %.0f mm · missing: magenta",
      range.at(0).get<double>(), range.at(1).get<double>(), selected.at("depth_error_limit_m").get<double>() * 1000);
    else ImGui::TextDisabled("Shared depth %.3f to %.3f m (blue to red) · missing predictions: magenta", range.at(0).get<double>(), range.at(1).get<double>());
  } else if (frames.at(preview_frame).contains("crop_px")) {
    ImGui::TextDisabled("Selected region enlarged for inspection; scores use the original evaluation mask.");
  }
  try {
    const auto file = std::filesystem::u8path(selected.at(depth_selected ? "depth_file" : "file").get<std::string>());
    if (file != preview_file || !preview_texture.handle) {
      auto image = ReadImage(file, cv::IMREAD_COLOR);
      cv::Mat rgba;
      cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
      if (!preview_renderer) preview_renderer = studio::render::CreateOpenGLRenderer();
      preview_texture = preview_renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
      preview_file = file;
    }
    const float scale = std::min(ImGui::GetContentRegionAvail().x / preview_texture.width, 280.f / preview_texture.height);
    if (scale > 0) ImGui::Image(ImTextureID(preview_texture.handle), {preview_texture.width * scale, preview_texture.height * scale});
  } catch (const std::exception&) { ImGui::TextDisabled("The saved render comparison image is unavailable"); }
}
}

void ReleaseStudyPreview()
{
  preview_renderer.reset();
  preview_texture = {};
  preview_file.clear();
}

void DrawDatasetStudyReport(const Json& report)
{
  const auto& study = report.at("dataset_study");
  const auto& metrics = study.at("metrics");
  const auto operation = study.at("operation").get<std::string>();
  const auto status = metrics.at("status").get<std::string>();
  const auto* status_label = status == "ready" ? "Ready" : status == "prepared" ? "Inputs prepared" :
    status == "incomplete" || status == "partial" ? "Partial results" :
    status == "unscored" ? "No reference scores" :
    status == "completed_step_budget" || status == "trained" ? "Step budget completed" : status == "iteration_limit" ? "Iteration limit" :
    status == "rendered_saved_model" ? "Saved model rendered" :
    status == "no_surface_at_threshold" ? "No surface at this threshold" : status == "face_budget_reached" ? "Triangle budget reached" :
    status == "no_accepted_pairs" ? "No sensor pair passed" : status == "no_improvement" ? "No improvement" :
    status == "rejected_large_correction" ? "Correction rejected" : status == "rejected_heldout_regression" ? "Held-out error increased" : status.c_str();
  ImGui::Separator();
  ImGui::TextWrapped("%s", metrics.at("method").get_ref<const std::string&>().c_str());
  ImGui::TextDisabled("Dataset only · %s · %.2f s", status_label,
                      study.at("elapsed_ms").get<double>() / 1000);
  if (study.contains("render_assets") && !study.at("render_assets").at("missing").empty())
    ImGui::TextWrapped("%zu raw render files were unavailable at export.", study.at("render_assets").at("missing").size());
  if (metrics.contains("features")) {
    const auto& features = metrics.at("features");
    ImGui::TextDisabled("Image features: %s", features.value("method", "sift").c_str());
    if (features.contains("revision") && ImGui::IsItemHovered())
      ImGui::SetTooltip("Original SuperPoint + LightGlue · CPU · source %s", features.at("revision").get_ref<const std::string&>().c_str());
  }
  if (operation == "fast_foundationstereo") {
    ImGui::Text("%d × %d px · %.1f ms inference · %s / %s", metrics.at("width").get<int>(), metrics.at("height").get<int>(),
      metrics.at("inference_ms").get<double>(), metrics.at("device").get_ref<const std::string&>().c_str(),
      metrics.at("precision").get_ref<const std::string&>().c_str());
    ImGui::Text("Valid predicted depth %.1f%%", 100. * metrics.at("valid_depth_fraction").get<double>());
    const auto& depth = metrics.at("median_depth_m");
    const auto& disparity = metrics.at("median_disparity_px");
    if (depth.is_number() && disparity.is_number())
      ImGui::Text("Median depth %.3f m · Median disparity %.2f px", depth.get<double>(), disparity.get<double>());
    ImGui::TextDisabled("Predicted optical-axis depth in the rectified left camera");
    if (metrics.contains("reference_disparity")) {
      const auto& scores = metrics.at("reference_disparity");
      ImGui::Text("ETH3D training pair %s", scores.at("case").get_ref<const std::string&>().c_str());
      if (ImGui::BeginTable("ETH3D disparity scores", 4, ImGuiTableFlags_SizingStretchSame)) {
        for (const auto* label : {"Reference pixels", "Count", "Bad >1 px", "MAE (px)"}) ImGui::TableSetupColumn(label);
        ImGui::TableHeadersRow();
        for (const auto* key : {"nonoccluded_gt", "all_gt"}) {
          const auto& row = scores.at(key);
          ImGui::TableNextRow();
          ImGui::TableNextColumn(); ImGui::TextUnformatted(key == std::string_view("all_gt") ? "All valid" : "Non-occluded");
          ImGui::TableNextColumn(); ImGui::Text("%zu", row.at("pixels").get<std::size_t>());
          for (const auto* metric : {"bad_1_percent", "mae_px"}) {
            const auto& number = row.at(metric);
            ImGui::TableNextColumn();
            if (number.is_number()) ImGui::Text(metric == std::string_view("bad_1_percent") ? "%.3f%%" : "%.3f", number.get<double>());
            else ImGui::TextDisabled("—");
          }
        }
        ImGui::EndTable();
      }
    }
    DrawStudyImages(metrics, study.at("output").get<std::string>(), "Stereo pair", true);
    if (ImGui::TreeNode("Saved stereo data")) {
      const auto& files = metrics.at("files");
      for (const auto& [name, key] : std::initializer_list<std::pair<const char*, const char*>>{
             {"Disparity", "disparity"}, {"Depth", "metric_depth"}, {"Point cloud", "point_cloud"}}) {
        if (files.contains(key) && files.at(key).is_string()) ImGui::Text("%s  %s", name, files.at(key).get_ref<const std::string&>().c_str());
      }
      ImGui::TreePop();
    }
  } else if (operation == "mapanything_reconstruction") {
    ImGui::Text("%zu / %zu input views scored against measured depth", metrics.at("measured").get<std::size_t>(),
      metrics.at("total").get<std::size_t>());
    ImGui::TextDisabled("Dataset intrinsics and poses were supplied. Measured depth was used for scoring.");
    const auto metric = [](const Json& row, const char* key, double scale, const char* format) {
      const auto value = row.value(key, Json(nullptr));
      if (value.is_number()) ImGui::Text(format, scale * value.get<double>());
      else ImGui::TextDisabled("—");
    };
    if (ImGui::BeginTable("MapAnything depth scores", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      for (const auto* name : {"View", "Depth RMSE (mm)", "Depth MAE (mm)", "Coverage (%)", "Valid / reference pixels"})
        ImGui::TableSetupColumn(name);
      ImGui::TableHeadersRow();
      for (const auto& row : metrics.at("views")) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(row.at("view").get_ref<const std::string&>().c_str());
        ImGui::TableSetColumnIndex(1); metric(row, "depth_rmse_mm", 1., "%.2f");
        ImGui::TableSetColumnIndex(2); metric(row, "depth_mae_mm", 1., "%.2f");
        ImGui::TableSetColumnIndex(3); metric(row, "coverage", 100., "%.1f");
        ImGui::TableSetColumnIndex(4); ImGui::Text("%zu / %zu", row.value("valid_pixels", std::size_t{}),
          row.value("reference_pixels", std::size_t{}));
      }
      ImGui::EndTable();
    }
    if (metrics.at("depth_rmse_mm").is_number()) {
      ImGui::Text("Overall depth RMSE %.2f mm", metrics.at("depth_rmse_mm").get<double>());
      ImGui::SameLine();
      ImGui::TextDisabled("Coverage");
      ImGui::SameLine();
      metric(metrics, "coverage", 100., "%.1f%%");
    }
  } else if (operation == "bundle_adjustment") {
    ImGui::Text("%zu cameras · %zu fitting tracks · %zu held-out tracks", metrics.at("cameras").get<std::size_t>(),
      metrics.at("fitting_tracks").get<std::size_t>(), metrics.at("held_out_tracks").get<std::size_t>());
    ImGui::Text("Held-out reprojection   %.2f to %.2f px RMS", metrics.at("held_out_before_rmse_px").get<double>(),
      metrics.at("held_out_after_rmse_px").get<double>());
    ImGui::TextDisabled("First camera fixed. Measured depth anchors metric scale; evaluation tracks stay outside fitting.");
    if (!metrics.at("solver_success").get<bool>()) ImGui::TextWrapped("%s", metrics.value("solver_message", "Refinement stopped before convergence").c_str());
  } else if (operation == "registration") {
    ImGui::Text("Point-to-plane residual   %.2f to %.2f mm · %zu points",
      metrics.at("before_rmse_m").get<double>() * 1000, metrics.at("after_rmse_m").get<double>() * 1000,
      metrics.at("points").get<std::size_t>());
    ImGui::TextDisabled("First camera fixed. Residual improvement is separate from reference pose accuracy.");
    if (ImGui::TreeNode("Camera corrections")) {
      for (const auto& row : metrics.at("camera_poses")) ImGui::Text("%s   %.2f mm / %.2f deg",
        row.at("view").get_ref<const std::string&>().c_str(), row.at("camera_shift_m").get<double>() * 1000,
        row.at("camera_rotation_change_deg").get<double>());
      ImGui::TreePop();
    }
  } else if (operation == "tsdf") {
    ImGui::Text("Surface %zu points · %.2f mm voxels · %.2f mm truncation", metrics.at("points").get<std::size_t>(),
      metrics.at("voxel_m").get<double>() * 1000, metrics.at("truncation_m").get<double>() * 1000);
    ImGui::Text("Depth-to-surface residual   %.2f mm RMS", metrics.at("observed_to_surface_rmse_m").get<double>() * 1000);
    ImGui::TextDisabled("Only observed zero crossings. Unknown space stays unobserved.");
    if (metrics.contains("mesh")) {
      const auto& mesh = metrics.at("mesh");
      if (mesh.value("status", "") == "ready") ImGui::Text("Triangle mesh   %zu vertices / %zu faces · surface-mesh.ply",
        mesh.at("vertices").get<std::size_t>(), mesh.at("faces").get<std::size_t>());
      else ImGui::TextDisabled("Mesh: %s", mesh.value("status", "unavailable").c_str());
    }
  } else if (operation == "nerf_surface") {
    ImGui::Text("Density %.1f /m · %zu vertices / %zu faces", metrics.at("density_threshold_m_inv").get<double>(),
      metrics.at("vertices").get<std::size_t>(), metrics.at("faces").get<std::size_t>());
    const auto& range = metrics.at("density_range_m_inv");
    const auto& shape = metrics.at("grid_shape");
    ImGui::TextDisabled("Sampled %d x %d x %d · density range %.2f to %.2f /m · no optimizer updates",
      shape.at(0).get<int>(), shape.at(1).get<int>(), shape.at(2).get<int>(), range.at(0).get<double>(), range.at(1).get<double>());
    ImGui::TextWrapped("Learned density surface. Unobserved geometry may be invented; this is separate from measured TSDF reconstruction.");
    ImGui::TextDisabled("The threshold selects a density contour. Change it in Saved model to inspect the learned field.");
    if (status == "ready" && !metrics.contains("mesh_validation"))
      ImGui::TextDisabled("Extract a fresh surface from the saved render to attach evaluation inputs.");
    if (metrics.value("boundary_vertices", 0) > 0)
      ImGui::TextWrapped("%d vertices touch the sampled box. These boundaries remain open.", metrics.at("boundary_vertices").get<int>());
    if (status == "no_surface_at_threshold") ImGui::TextWrapped("No surface crosses this density threshold. Choose another threshold in Saved model.");
    else if (status == "face_budget_reached") ImGui::TextWrapped("Surface exceeds the triangle budget. Reduce the grid resolution.");
  } else if (operation == "tsdf_holdout" || operation == "nerf_surface_holdout") {
    const auto& render = metrics.at("evaluation");
    ImGui::Text("%d fitting views · %d / %d held-out depth views measured",
      metrics.at("fit_views").get<int>(), render.at("measured").get<int>(), render.at("total").get<int>());
    if (metrics.contains("voxel_m")) {
      ImGui::SameLine();
      ImGui::TextDisabled("%.2f mm voxels", metrics.at("voxel_m").get<double>() * 1000.);
    } else if (metrics.contains("density_threshold_m_inv")) {
      ImGui::SameLine();
      ImGui::TextDisabled("Density threshold %.1f /m", metrics.at("density_threshold_m_inv").get<double>());
    }
    ImGui::TextDisabled("Coverage and inliers (within %.1f mm) use all measured depth in each scored mask.",
      render.at("depth_tolerance_m").get<double>() * 1000.);
    const auto number = [](const Json& row, const char* key, double scale, const char* format) {
      if (row.contains(key) && row.at(key).is_number()) ImGui::Text(format, row.at(key).get<double>() * scale);
      else ImGui::TextDisabled("—");
    };
    if (ImGui::BeginTable("Held-out TSDF depth", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Capture / sensor", ImGuiTableColumnFlags_WidthStretch, 2.);
      ImGui::TableSetupColumn("RMSE (mm)");
      ImGui::TableSetupColumn("Coverage (%)");
      ImGui::TableSetupColumn("Inliers (%)");
      ImGui::TableSetupColumn("Valid pairs");
      ImGui::TableHeadersRow();
      for (const auto& row : render.at("views")) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(row.at("view").get_ref<const std::string&>().c_str());
        if (ImGui::IsItemHovered()) {
          const auto reason = row.value("depth_reason", row.value("reason", ""));
          if (!reason.empty()) ImGui::SetTooltip("%s", reason.c_str());
        }
        ImGui::TableSetColumnIndex(1); number(row, "depth_rmse_m", 1000., "%.2f");
        ImGui::TableSetColumnIndex(2); number(row, "depth_coverage", 100., "%.1f");
        ImGui::TableSetColumnIndex(3); number(row, "depth_inlier_ratio", 100., "%.1f");
        ImGui::TableSetColumnIndex(4); number(row, "depth_pixels", 1., "%.0f");
      }
      ImGui::EndTable();
    }
    DrawStudyImages(render, study.at("output").get<std::string>(), "Held-out frame");
  } else if (operation == "calibration") {
    ImGui::TextWrapped("Source depth and mutual image features estimate sensor extrinsics. Held-out matches and dataset poses score the result.");
    if (ImGui::BeginTable("Sensor pair checks", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      for (const auto* title : {"Target", "Held-out (px)", "Depth (mm)", "Pose (mm / deg)", "Matches", "Result"}) ImGui::TableSetupColumn(title);
      ImGui::TableHeadersRow();
      for (const auto& row : metrics.at("pairs")) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(row.at("target").get_ref<const std::string&>().c_str());
        if (row.contains("held_out_reprojection_median_px")) {
          ImGui::TableSetColumnIndex(1); ImGui::Text("%.2f", row.at("held_out_reprojection_median_px").get<double>());
          ImGui::TableSetColumnIndex(2);
          if (row.contains("held_out_3d_median_m")) ImGui::Text("%.2f", row.at("held_out_3d_median_m").get<double>() * 1000);
          else ImGui::TextDisabled("Unavailable");
        }
        if (row.contains("reference_position_error_m")) {
          ImGui::TableSetColumnIndex(3); ImGui::Text("%.2f / %.2f", row.at("reference_position_error_m").get<double>() * 1000,
            row.at("reference_rotation_error_deg").get<double>());
        }
        ImGui::TableSetColumnIndex(4);
        if (row.contains("valid_matches") || row.contains("matches")) ImGui::Text("%d", row.value("valid_matches", row.value("matches", 0)));
        ImGui::TableSetColumnIndex(5);
        const auto status = row.at("status").get<std::string>();
        const bool depth_checked = row.value("held_out_target_depth_matches", 0) >= 4;
        const auto split = row.value("split_status", "");
        ImGui::TextUnformatted(status == "accepted" ? (depth_checked ? "Passed" : "Image only") : status == "outside_depth_limits" ? "Depth mismatch" :
          status == "outside_limits" ? "Reprojection high" :
          split == "insufficient_heldout_capture_matches" ? "Held-out matches missing" :
          split == "insufficient_fitting_capture_matches" ? "Fitting matches missing" : "Failed");
        if (ImGui::IsItemHovered()) {
          if (row.contains("reason")) ImGui::SetTooltip("%s", row.at("reason").get_ref<const std::string&>().c_str());
          else if (row.contains("held_out_3d_median_m")) ImGui::SetTooltip("Held-out RGB-D consistency: %.2f mm median / %.2f mm RMS (%zu depth matches)",
            row.at("held_out_3d_median_m").get<double>() * 1000, row.at("held_out_3d_rmse_m").get<double>() * 1000,
            row.at("held_out_target_depth_matches").get<std::size_t>());
        }
      }
      ImGui::EndTable();
    }
    const auto& pairs = metrics.at("pairs");
    const bool has_capture_checks = std::any_of(pairs.begin(), pairs.end(), [](const auto& row) {
      return row.contains("capture_checks") && !row.at("capture_checks").empty();
    });
    if (has_capture_checks && ImGui::TreeNode("Capture checks")) {
      if (ImGui::BeginTable("Calibration by capture", 7, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        for (const auto* title : {"Target", "Capture", "Fit matches", "Held-out matches", "Held-out (px)", "Depth (mm)", "Status"})
          ImGui::TableSetupColumn(title);
        ImGui::TableHeadersRow();
        for (const auto& pair : pairs) {
          if (!pair.contains("capture_checks")) continue;
          for (const auto& row : pair.at("capture_checks")) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(pair.at("target").get_ref<const std::string&>().c_str());
            ImGui::TableSetColumnIndex(1); ImGui::Text("%d", row.at("capture_id").get<int>());
            ImGui::TableSetColumnIndex(2); ImGui::Text("%d", row.value("fitting_matches", 0));
            ImGui::TableSetColumnIndex(3); ImGui::Text("%d", row.value("held_out_matches", 0));
            ImGui::TableSetColumnIndex(4);
            if (row.contains("held_out_reprojection_median_px") && row.at("held_out_reprojection_median_px").is_number())
              ImGui::Text("%.2f", row.at("held_out_reprojection_median_px").get<double>());
            else ImGui::TextDisabled("—");
            ImGui::TableSetColumnIndex(5);
            if (row.contains("held_out_3d_median_m") && row.at("held_out_3d_median_m").is_number())
              ImGui::Text("%.2f", row.at("held_out_3d_median_m").get<double>() * 1000);
            else ImGui::TextDisabled("—");
            ImGui::TableSetColumnIndex(6);
            const auto& status = row.at("status").get_ref<const std::string&>();
            const auto& role = row.at("role").get_ref<const std::string&>();
            ImGui::TextUnformatted(status == "missing_capture" ? "Missing capture" : status == "not_selected" ? "Out of split" :
              status == "no_matches" ? "No valid matches" : status == "matching_failed" ? "Matching failed" :
              status == "insufficient_matches" ? "Too few matches" : role == "fit_and_holdout" ? "Fit and held out" :
              role == "holdout" ? "Held out" : "Fitting");
            if (ImGui::IsItemHovered() && row.contains("reason")) ImGui::SetTooltip("%s", row.at("reason").get_ref<const std::string&>().c_str());
          }
        }
        ImGui::EndTable();
      }
      ImGui::TreePop();
    }
  } else if (operation == "evaluate_guidance") {
    const auto scene = metrics.at("scene").get<std::string>() + " · capture " + std::to_string(metrics.at("image").get<int>());
    const auto object = metrics.at("object_id").is_number() ? " · object " + std::to_string(metrics.at("object_id").get<int>()) : "";
    ImGui::TextUnformatted((scene + object).c_str());
    ImGui::TextDisabled("Single capture. Sensor holdout excludes that sensor's pose estimate.");
    if (metrics.contains("T_object_tcp")) {
      const auto& offset = metrics.at("T_object_tcp");
      ImGui::TextDisabled("Virtual CAD-frame offset   %.1f, %.1f, %.1f mm", offset.at(0).at(3).get<double>() * 1000,
                          offset.at(1).at(3).get<double>() * 1000, offset.at(2).at(3).get<double>() * 1000);
    }
    if (ImGui::BeginTable("Virtual TCP errors", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
      for (const auto* title : {"Sensor reference", "Single sensor (mm / deg)", "Sensor held out (mm / deg)", "All sensors (mm / deg)"})
        ImGui::TableSetupColumn(title);
      ImGui::TableHeadersRow();
      for (const auto& row : metrics.at("views")) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(row.at("sensor").get_ref<const std::string&>().c_str());
        int column = 1;
        for (const auto* key : {"single", "leave_one_sensor_out", "all_views"}) {
          const auto& score = row.at(key);
          ImGui::TableSetColumnIndex(column++);
          if (score.contains("position_error_m") && score.at("position_error_m").is_number())
            ImGui::Text("%.2f / %.2f", score.at("position_error_m").get<double>() * 1000, score.at("rotation_error_deg").get<double>());
          else {
            ImGui::TextDisabled("Unavailable");
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", score.value("reason", score.value("status", "")).c_str());
          }
        }
      }
      ImGui::EndTable();
    }
  } else if (operation == "export_neural") {
    ImGui::Text("%zu training views · %zu held-out views", metrics.at("train_views").get<std::size_t>(),
      metrics.at("evaluation_views").get<std::size_t>());
    ImGui::TextWrapped("Train a small CPU model or evaluate renders from a separate model environment.");
    if (metrics.contains("evaluation_sensor")) {
      std::string sources;
      for (const auto& name : metrics.at("fit_sensors")) {
        if (!sources.empty()) sources += ", ";
        sources += name.get_ref<const std::string&>();
      }
      ImGui::TextDisabled("Fitting sensors  %s  ·  Evaluation sensor  %s", sources.c_str(),
        metrics.at("evaluation_sensor").get_ref<const std::string&>().c_str());
    } else ImGui::TextDisabled("Capture IDs remain separate across training and evaluation sensors.");
  } else if (operation == "prepare_3dgs_holdout") {
    ImGui::Text("%zu held-out cameras at the original resolution", metrics.at("evaluation_views").get<std::size_t>());
    ImGui::TextWrapped("Use heldout-scene as the render input in the original 3DGS CUDA environment with your trained model.");
    ImGui::TextDisabled("The scene contains blank camera images. Dataset RGB and depth stay in the reference export.");
    if (ImGui::TreeNode("Render plan")) {
      ImGui::TextWrapped("Expected output folder: %s", metrics.at("expected_renders_directory").get_ref<const std::string&>().c_str());
      const auto argv = metrics.at("render_command").dump(2);
      if (ImGui::SmallButton("Copy command arguments")) ImGui::SetClipboardText(argv.c_str());
      ImGui::TextWrapped("Plan file: 3dgs-render-plan.json");
      ImGui::TreePop();
    }
  } else if (operation == "analyze_perception") {
    const auto& buckets = metrics.at("buckets");
    ImGui::Text("%zu cases · %d passed · %d mask-related · %d pose-related · %d unavailable",
      metrics.at("total").get<std::size_t>(), buckets.value("passed", 0), buckets.value("segmentation_failure", 0),
      buckets.value("pose_failure", 0), buckets.value("missing_mask_or_inference", 0) + buckets.value("missing_case", 0) + buckets.value("inconsistent_report", 0));
    if (metrics.contains("comparable_cases")) ImGui::TextDisabled("%zu cases with matching RGB-D/CAD hashes and camera settings",
      metrics.at("comparable_cases").get<std::size_t>());
    ImGui::TextDisabled("Select a case to inspect its saved pose or failure. Categories are diagnostic hints.");
    if (ImGui::CollapsingHeader("Run comparison")) {
      const auto draw_summary = [](const char* label, const Json& summary) {
        ImGui::TextUnformatted(label);
        for (const auto* method : {"pcl", "foundationpose"}) {
          if (!summary.contains(method)) continue;
          const auto& row = summary.at(method);
          ImGui::Text("%s   %zu / %zu measured   %zu passed (20 mm / 15 deg)", method,
            row.at("measured").get<std::size_t>(), row.at("total").get<std::size_t>(), row.at("within_20mm_15deg").get<std::size_t>());
        }
      };
      draw_summary("Current run", metrics.at("source_summary"));
      if (metrics.contains("reference_source_summary")) draw_summary("Reference run", metrics.at("reference_source_summary"));
    }
    const bool surface_metrics = std::any_of(metrics.at("cases").begin(), metrics.at("cases").end(), [](const Json& row) {
      return row.contains("surface_errors") && row.at("surface_errors").value("status", "") == "measured";
    });
    if (surface_metrics && ImGui::CollapsingHeader("Model surface errors")) {
      ImGui::TextWrapped("All CAD vertices, with declared symmetries for MSSD/MSPD. Fixed-case distances; the full BOP challenge score is separate.");
      if (ImGui::BeginTable("BOP surface distances", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp, {0, 220})) {
        for (const auto* title : {"Case", "Method", "MSSD (mm)", "MSPD (px)", "ADD (mm)", "ADI (mm)"}) ImGui::TableSetupColumn(title);
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableHeadersRow();
        for (const auto& row : metrics.at("cases")) {
          if (!row.contains("surface_errors") || row.at("surface_errors").value("status", "") != "measured") continue;
          const auto& errors = row.at("surface_errors");
          for (const auto* method : {"foundationpose", "pcl"}) {
            if (!errors.contains(method) || errors.at(method).value("status", "") != "measured") continue;
            const auto& values = errors.at(method);
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::Text("%s / %d", row.at("name").get_ref<const std::string&>().c_str(), row.at("image").get<int>());
            if (ImGui::IsItemHovered()) {
              const auto& provenance = errors.at("provenance");
              ImGui::SetTooltip("%s · %zu vertices · %zu symmetry transforms · MSSD %.2f%% diameter",
                row.at("sensor").get_ref<const std::string&>().c_str(), provenance.at("vertices").get<std::size_t>(),
                provenance.at("symmetry_transforms").get<std::size_t>(), values.at("mssd_diameter_fraction").get<double>() * 100);
            }
            ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(method);
            ImGui::TableSetColumnIndex(2); ImGui::Text("%.2f", values.at("mssd_m").get<double>() * 1000);
            ImGui::TableSetColumnIndex(3);
            if (values.at("mspd_px").is_null()) ImGui::TextDisabled("Unavailable");
            else ImGui::Text("%.2f", values.at("mspd_px").get<double>());
            ImGui::TableSetColumnIndex(4); ImGui::Text("%.2f", values.at("add_m").get<double>() * 1000);
            ImGui::TableSetColumnIndex(5); ImGui::Text("%.2f", values.at("adi_m").get<double>() * 1000);
          }
        }
        ImGui::EndTable();
      }
    }
    const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY;
    if (ImGui::BeginTable("Perception failure cases", 5, flags, {0, 275})) {
      for (const auto* title : {"Case", "Mask IoU", "Pose (mm / deg)", "Category", "Input match"}) ImGui::TableSetupColumn(title);
      ImGui::TableSetupScrollFreeze(0, 1);
      ImGui::TableHeadersRow();
      int index = 0;
      for (const auto& row : metrics.at("cases")) {
        ImGui::PushID(index++);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        const auto label = row.at("name").get<std::string>() + " / " + row.at("sensor").get<std::string>() +
                           " / " + std::to_string(row.at("image").get<int>());
        const auto path = row.at("report").get<std::string>();
        if (path.empty()) ImGui::TextUnformatted(label.c_str());
        else if (ImGui::Selectable(label.c_str())) OpenStudyBenchmarkCase(row);
        ImGui::TableSetColumnIndex(1);
        if (row.contains("mask_iou") && !row.at("mask_iou").is_null()) ImGui::Text("%.1f%%", row.at("mask_iou").get<double>() * 100);
        else ImGui::TextDisabled("--");
        ImGui::TableSetColumnIndex(2);
        const auto pose = row.value("foundationpose", Json::object());
        if (pose.contains("position_mm")) ImGui::Text("%.2f / %.2f", pose.at("position_mm").get<double>(), pose.at("rotation_deg").get<double>());
        else ImGui::TextDisabled("Unavailable");
        if (row.contains("surface_errors") && ImGui::IsItemHovered()) {
          const auto& surface = row.at("surface_errors");
          const auto values = surface.value("foundationpose", Json::object());
          if (values.value("status", "") == "measured") {
            if (values.at("mspd_px").is_null()) ImGui::SetTooltip("MSSD %.2f mm · projection unavailable", values.at("mssd_m").get<double>() * 1000);
            else ImGui::SetTooltip("MSSD %.2f mm · MSPD %.2f px · ADD %.2f mm · ADI %.2f mm",
              values.at("mssd_m").get<double>() * 1000, values.at("mspd_px").get<double>(),
              values.at("add_m").get<double>() * 1000, values.at("adi_m").get<double>() * 1000);
          } else if (surface.contains("reason")) ImGui::SetTooltip("CAD distances unavailable: %s", surface.at("reason").get_ref<const std::string&>().c_str());
        }
        ImGui::TableSetColumnIndex(3);
        const auto status = row.at("status").get<std::string>();
        ImGui::TextUnformatted(status == "passed" ? "Passed" : status == "segmentation_failure" ? "Mask overlap low" :
          status == "pose_failure" ? "Pose outside limits" : status == "missing_case" ? "Case missing" :
          status == "inconsistent_report" ? "Report mismatch" : "Mask / inference missing");
        if (row.contains("reason") && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", row.at("reason").get_ref<const std::string&>().c_str());
        ImGui::TableSetColumnIndex(4);
        if (row.contains("comparison")) {
          const auto state = row.at("comparison").get<std::string>();
          ImGui::TextUnformatted(state == "same_rgbd_cad" ? "Matched" : state == "different_inputs" ? "Changed" : "Unverified");
          if (row.contains("position_change_mm") && ImGui::IsItemHovered()) ImGui::SetTooltip(
            "Position change %+.2f mm · Rotation change %+.2f deg", row.at("position_change_mm").get<double>(), row.at("rotation_change_deg").get<double>());
        }
        else ImGui::TextDisabled("--");
        ImGui::PopID();
      }
      ImGui::EndTable();
    }
  } else if (operation == "compare_renders" || operation == "compare_surface_depth") {
    const bool depth_only = operation == "compare_surface_depth";
    ImGui::Text("%zu / %zu %s views compared", metrics.at("measured").get<std::size_t>(), metrics.at("total").get<std::size_t>(),
      depth_only ? "depth" : "RGB");
    if (metrics.value("depth_requested", 0) > 0) ImGui::Text("Depth compared in %d / %d requested views",
      metrics.value("depth_compared", 0), metrics.at("depth_requested").get<int>());
    const bool separate_exports = metrics.value("reference_match", "") == "identical_heldout_views";
    const auto run_label = [&](const char* key, const char* fallback, const char* fit_key) {
      auto label = metrics.value(key, fallback);
      if (separate_exports) {
        const auto& sensors = metrics.at(fit_key).at("sensors");
        if (!sensors.empty()) label += " · fit";
        for (const auto& sensor : sensors) label += " " + sensor.get<std::string>();
      }
      return label;
    };
    ImGui::TextWrapped("A · %s   |   B · %s", run_label("baseline_label", "Baseline", "baseline_fit").c_str(),
                       run_label("candidate_label", "Candidate", "candidate_fit").c_str());
    if (separate_exports && ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Identical evaluation views\nA fitting captures %s\nB fitting captures %s",
        metrics.at("baseline_fit").at("capture_ids").dump().c_str(), metrics.at("candidate_fit").at("capture_ids").dump().c_str());
    }
    ImGui::TextDisabled("Depth errors use common valid reference pixels. Coverage is reported for each run.");
    if (ImGui::BeginTable("Paired render scores", depth_only ? 5 : 7, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("View");
      if (!depth_only) {
        ImGui::TableSetupColumn("PSNR dB A / B");
        ImGui::TableSetupColumn("SSIM A / B");
      }
      for (const auto* title : {"Depth mm A / B", "Coverage % A / B", "Common pixels", "Result"}) ImGui::TableSetupColumn(title);
      ImGui::TableHeadersRow();
      const auto psnr_text = [](const Json& score) -> std::string {
        if (score.is_null()) return "Exact";
        char text[48];
        std::snprintf(text, sizeof(text), "%.2f", score.get<double>());
        return text;
      };
      for (const auto& row : metrics.at("views")) {
        int column = 1;
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(row.at("view").get_ref<const std::string&>().c_str());
        if (!depth_only) {
          ImGui::TableSetColumnIndex(column++);
          if (row.at("status") == "measured" && row.contains("baseline_psnr_db") && row.contains("candidate_psnr_db")) {
            ImGui::Text("%s / %s", psnr_text(row.at("baseline_psnr_db")).c_str(), psnr_text(row.at("candidate_psnr_db")).c_str());
          }
          ImGui::TableSetColumnIndex(column++);
          if (row.at("status") == "measured") ImGui::Text("%.3f / %.3f", row.at("baseline_ssim").get<double>(), row.at("candidate_ssim").get<double>());
        }
        if (row.contains("common_depth_pixels")) {
          ImGui::TableSetColumnIndex(column);
          if (!row.at("baseline_common_rmse_m").is_null()) ImGui::Text("%.2f / %.2f", row.at("baseline_common_rmse_m").get<double>() * 1000, row.at("candidate_common_rmse_m").get<double>() * 1000);
          else ImGui::TextDisabled("No common depth");
          ImGui::TableSetColumnIndex(column + 1);
          if (row.at("baseline_depth_coverage").is_number() && row.at("candidate_depth_coverage").is_number())
            ImGui::Text("%.1f / %.1f", row.at("baseline_depth_coverage").get<double>() * 100, row.at("candidate_depth_coverage").get<double>() * 100);
          else ImGui::TextDisabled("No reference depth");
          ImGui::TableSetColumnIndex(column + 2); ImGui::Text("%zu", row.at("common_depth_pixels").get<std::size_t>());
        }
        ImGui::TableSetColumnIndex(column + 3); ImGui::TextUnformatted(row.at("status") == "measured" ?
          (row.contains("depth_pair_status") && row.at("depth_pair_status") != "measured" ? "RGB only" : "Compared") : "Unavailable");
        if (row.contains("reason") && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", row.at("reason").get_ref<const std::string&>().c_str());
      }
      ImGui::EndTable();
    }
    if (ImGui::TreeNode("Compared runs")) {
      ImGui::TextWrapped("A: %s", metrics.at("baseline_method").get_ref<const std::string&>().c_str());
      ImGui::TextWrapped("B: %s", metrics.at("candidate_method").get_ref<const std::string&>().c_str());
      if (!metrics.value("baseline_depth_original_hashes", true) || !metrics.value("candidate_depth_original_hashes", true))
        ImGui::TextDisabled("Legacy depth has no original file hash; comparison scores the current files.");
      if (!metrics.value("baseline_rgb_original_hashes", true) || !metrics.value("candidate_rgb_original_hashes", true))
        ImGui::TextDisabled("Previously unavailable RGB has no original hash; comparison scores the current files.");
      ImGui::TreePop();
    }
    DrawStudyImages(metrics, study.at("output").get<std::string>(), "Compared frame");
  } else if (operation == "evaluate_render" || operation == "render_baseline" || operation == "train_nerf" ||
             operation == "render_nerf" || operation == "evaluate_3dgs_holdout" || IsGaussianCpuStudy(operation)) {
    const auto& render = operation == "evaluate_render" ? metrics : metrics.at("evaluation");
    if (operation == "train_nerf") {
      ImGui::Text("%s · small CPU network · %d steps · %.1f s training", metrics.at("settings").value("depth_loss_weight", 0.) > 0 ? "RGB-D" : "RGB",
        metrics.at("settings").at("training_steps").get<int>(),
        metrics.at("training_ms").get<double>() / 1000);
      ImGui::TextDisabled(metrics.contains("opacity_scope") ?
        "Separate training/evaluation captures. Renders include pixels outside the annotation mask." :
        "Training and evaluation use separate captures.");
      if (metrics.contains("fixed_foreground_train_probe")) {
        const auto& probe = metrics.at("fixed_foreground_train_probe");
        ImGui::Text("Fixed training foreground MSE   %.4f to %.4f", probe.at("before_mse").get<double>(), probe.at("after_mse").get<double>());
      }
    }
    if (operation == "render_nerf" || operation == "render_gaussian_cpu")
      ImGui::TextDisabled("Saved model weights reused. No optimizer updates.");
    if (operation == "evaluate_3dgs_holdout") ImGui::TextDisabled("Numbered renders matched to original camera names using the render plan.");
    if (IsGaussianCpuStudy(operation)) {
      ImGui::Text("%d Gaussian primitives · %d fitting steps", metrics.at("actual_gaussians").get<int>(),
                  metrics.at("settings").at("training_steps").get<int>());
      if (operation == "train_gaussian_cpu" && metrics.contains("fixed_foreground_train_probe")) {
        const auto& probe = metrics.at("fixed_foreground_train_probe");
        ImGui::Text("Fixed training foreground MSE   %.4f to %.4f", probe.at("before_mse").get<double>(), probe.at("after_mse").get<double>());
      }
    }
    ImGui::Text("%zu / %zu held-out RGB renders measured · %zu missing or failed", render.at("measured").get<std::size_t>(),
      render.at("total").get<std::size_t>(), render.at("failed").get<std::size_t>());
    if (render.value("depth_provided", 0) > 0) ImGui::Text("Depth measured in %d / %d provided views",
      render.value("depth_measured", 0), render.at("depth_provided").get<int>());
    if (!render.at("mean_ssim").is_null()) ImGui::Text("Mean SSIM   %.4f", render.at("mean_ssim").get<double>());
    if (ImGui::TreeNode("Per-view render metrics")) {
      for (const auto& row : render.at("views")) {
        ImGui::TextUnformatted(row.at("view").get_ref<const std::string&>().c_str());
        if (row.at("status") == "measured") {
          if (row.at("psnr_db").is_null()) ImGui::TextDisabled("Exact RGB match · SSIM %.4f", row.at("ssim").get<double>());
          else ImGui::Text("PSNR %.2f dB · SSIM %.4f", row.at("psnr_db").get<double>(), row.at("ssim").get<double>());
          if (row.contains("depth_rmse_m") && row.at("depth_rmse_m").is_number()) ImGui::Text("Depth %.2f mm RMS", row.at("depth_rmse_m").get<double>() * 1000);
          if (row.contains("depth_coverage") && row.at("depth_coverage").is_number()) ImGui::Text("Valid depth   %.1f%%", row.at("depth_coverage").get<double>() * 100);
          if (row.contains("depth_reason")) ImGui::TextWrapped("Depth: %s", row.at("depth_reason").get_ref<const std::string&>().c_str());
          if (row.contains("roi_opacity_mask_iou")) ImGui::Text("ROI opacity / visible mask IoU   %.1f%%", row.at("roi_opacity_mask_iou").get<double>() * 100);
        } else ImGui::TextWrapped("%s", row.at("reason").get_ref<const std::string&>().c_str());
      }
      ImGui::TreePop();
    }
    DrawStudyImages(render, render.at("render_directory").get<std::string>(), "Rendered frame");
  }
  if ((operation == "calibration" || operation == "bundle_adjustment") && metrics.contains("preview_frames"))
    DrawStudyImages(metrics, study.at("output").get<std::string>(), "Match pair");
  if (study.at("inputs").contains("excluded") && !study.at("inputs").at("excluded").empty() && ImGui::TreeNode("Excluded views")) {
    for (const auto& row : study.at("inputs").at("excluded")) ImGui::TextWrapped("%s: %s",
      row.at("view").get_ref<const std::string&>().c_str(), row.at("reason").get_ref<const std::string&>().c_str());
    ImGui::TreePop();
  }
  if (ImGui::Button("Copy output folder")) ImGui::SetClipboardText(study.at("output").get_ref<const std::string&>().c_str());
}
}

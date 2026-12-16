#include "perception/session_quality.hpp"

#include "camera_lidar_preview.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <future>
#include <limits>
#include <utility>

namespace perception {
namespace {
struct QualityReview {
  std::shared_ptr<const PreparedSession> session;
  std::shared_ptr<const SessionQuality> quality;
  double limit_ms;
  std::filesystem::path saved_report;
};

struct QualityExport {
  std::shared_ptr<const SessionQuality> quality;
  std::filesystem::path file;
};

std::optional<QualityReview> review;
std::future<QualityReview> checking;
std::future<QualityExport> exporting;
std::string selected_scene;
std::string error;
double limit_ms = DefaultSessionSkewMs;
bool show_review{};

void CheckQuality(std::shared_ptr<const PreparedSession> session, std::filesystem::path manifest)
{
  if (checking.valid()) return;
  error.clear();
  const double requested = limit_ms;
  checking = std::async(std::launch::async, [session = std::move(session), path = std::move(manifest), requested]() mutable {
    if (!session) session = std::make_shared<PreparedSession>(ReadPreparedSession(path));
    auto quality = std::make_shared<const SessionQuality>(AnalyzeSessionQuality(*session,requested));
    return QualityReview{std::move(session),std::move(quality),requested,{}};
  });
}

void PollQuality()
{
  if (!checking.valid() || checking.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    review = checking.get();
    if (review->quality->count(selected_scene) == 0) selected_scene = review->quality->begin()->first;
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void ExportQuality(const std::filesystem::path& folder)
{
  error.clear();
  try {
    exporting = std::async(std::launch::async,[snapshot = *review,folder] {
      auto file = SaveSessionQualityReport(folder,*snapshot.session,*snapshot.quality,snapshot.limit_ms);
      return QualityExport{snapshot.quality,std::move(file)};
    });
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void PollQualityExport()
{
  if (!exporting.valid() || exporting.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  try {
    auto saved = exporting.get();
    if (review && review->quality == saved.quality) review->saved_report = std::move(saved.file);
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void OpenQualityOverlay(std::size_t frame, std::string_view camera)
{
  try {
    OpenCameraLidarTimingReview(review->session,frame,camera);
    ImGui::CloseCurrentPopup();
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void DrawTimingRow(const char* name, const SessionTimingQuality& timing, bool busy)
{
  ImGui::TableNextRow();
  ImGui::TableNextColumn();
  ImGui::TextUnformatted(name);
  ImGui::TableNextColumn();
  ImGui::Text("%zu", timing.paired);
  ImGui::TableNextColumn();
  if (timing.p95_ms) ImGui::Text("%.2f ms", *timing.p95_ms);
  else ImGui::TextDisabled("—");
  ImGui::TableNextColumn();
  if (timing.maximum_overlay_frame) {
    char label[48];
    std::snprintf(label,sizeof(label),"%.2f ms",*timing.maximum_ms);
    ImGui::PushID(name);
    ImGui::BeginDisabled(busy);
    if (ImGui::SmallButton(label)) OpenQualityOverlay(*timing.maximum_overlay_frame,name);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Open camera and LiDAR overlay for frame %zu.",*timing.maximum_overlay_frame + 1);
    ImGui::PopID();
  } else if (timing.maximum_ms) {
    ImGui::Text("%.2f ms",*timing.maximum_ms);
  } else {
    ImGui::TextDisabled("—");
  }
  ImGui::TableNextColumn();
  ImGui::Text("%zu", timing.above_limit);
}

void DrawTiming(const SessionSceneQuality& scene, bool busy)
{
  if (!ImGui::BeginTable("Timing coverage", 5,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp)) return;
  ImGui::TableSetupColumn("Sensor");
  ImGui::TableSetupColumn("Paired");
  ImGui::TableSetupColumn("P95 skew");
  ImGui::TableSetupColumn("Max skew");
  ImGui::TableSetupColumn("Above limit");
  ImGui::TableHeadersRow();
  for (const auto& [camera, timing] : scene.cameras) DrawTimingRow(camera.c_str(),timing,busy);
  DrawTimingRow("Ego pose",scene.ego,busy);
  ImGui::EndTable();
}

std::optional<Workspace> DrawIssues(const SessionSceneQuality& scene, bool busy, const QualityNavigation& navigate)
{
  std::optional<Workspace> target;
  if (scene.issues.empty()) {
    ImGui::TextDisabled("No issues in this scene.");
    return target;
  }
  if (!ImGui::BeginTable("Session quality issues", 5,
      ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_ScrollY, {0.f, 260.f})) return target;
  const auto& style = ImGui::GetStyle();
  const float actions_width = ImGui::CalcTextSize("ScanImageOverlay").x + 6.f*style.FramePadding.x + 2.f*style.ItemSpacing.x;
  ImGui::TableSetupColumn("Frame", ImGuiTableColumnFlags_WidthFixed, 58.f);
  ImGui::TableSetupColumn("Sensor", ImGuiTableColumnFlags_WidthFixed, 118.f);
  ImGui::TableSetupColumn("Issue", ImGuiTableColumnFlags_WidthStretch);
  ImGui::TableSetupColumn("Timing", ImGuiTableColumnFlags_WidthFixed, 87.f);
  ImGui::TableSetupColumn("Open", ImGuiTableColumnFlags_WidthFixed, actions_width);
  ImGui::TableHeadersRow();

  ImGuiListClipper clipper;
  clipper.Begin(static_cast<int>(std::min(scene.issues.size(),
                static_cast<std::size_t>(std::numeric_limits<int>::max()))));
  while (clipper.Step()) {
    for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index) {
      const auto& issue = scene.issues[static_cast<std::size_t>(index)];
      ImGui::PushID(index);
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::Text("%zu", issue.frame + 1);
      ImGui::TableNextColumn();
      const char* sensor = issue.sensor == QualitySensor::Lidar ? "LiDAR" :
                           issue.sensor == QualitySensor::Ego ? "Ego pose" : "Camera";
      ImGui::TextUnformatted(issue.camera.empty() ? sensor : issue.camera.c_str());
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(issue.detail.data(), issue.detail.data() + issue.detail.size());
      ImGui::TableNextColumn();
      if (issue.offset_ms) ImGui::Text("%+.2f ms", *issue.offset_ms);
      else if (issue.interval_ms) ImGui::Text("%.2f ms", *issue.interval_ms);
      else ImGui::TextDisabled("—");
      ImGui::TableNextColumn();
      const bool camera = issue.sensor == QualitySensor::Camera && !issue.camera.empty() &&
                          issue.code != "missing_camera" && issue.code != "missing_image" &&
                          issue.code != "duplicate_channel";
      ImGui::BeginDisabled(busy || issue.code == "missing_scan");
      const bool open_scan = ImGui::SmallButton("Scan");
      ImGui::EndDisabled();
      ImGui::SameLine();
      ImGui::BeginDisabled(busy || !camera);
      const bool open_image = ImGui::SmallButton("Image");
      ImGui::EndDisabled();
      bool open_overlay = false;
      if (issue.offset_ms && issue.camera_overlay_available) {
        ImGui::SameLine();
        ImGui::BeginDisabled(busy);
        open_overlay = ImGui::SmallButton("Overlay");
        ImGui::EndDisabled();
        ImGui::SetItemTooltip("Inspect the camera and LiDAR alignment for this capture.");
      }
      if (open_overlay) {
        OpenQualityOverlay(issue.frame,issue.camera);
      } else if (open_scan || open_image) {
        const auto workspace = open_scan ? Workspace::Lidar : Workspace::Vision;
        try {
          navigate(review->session, issue.frame, workspace, open_image ? std::string_view(issue.camera) : "");
          target = workspace;
          ImGui::CloseCurrentPopup();
        } catch (const std::exception& problem) {
          error = problem.what();
        }
      }
      ImGui::PopID();
    }
  }
  ImGui::EndTable();
  return target;
}
}

bool SessionQualityBusy()
{
  return checking.valid() || exporting.valid();
}

void OpenSessionQuality(std::shared_ptr<const PreparedSession> session)
{
  review.reset();
  selected_scene.clear();
  show_review = true;
  CheckQuality(std::move(session), {});
}

void OpenSessionQuality(const std::filesystem::path& manifest)
{
  review.reset();
  selected_scene.clear();
  show_review = true;
  CheckQuality({}, manifest);
}

void ResumeSessionQuality()
{
  show_review = review.has_value();
}

void ShowSessionQualityError(std::string message)
{
  review.reset();
  error = std::move(message);
  show_review = true;
}

std::optional<Workspace> DrawSessionQuality(bool busy, const QualityNavigation& navigate,
                                            const std::filesystem::path& reports)
{
  PollQuality();
  PollQualityExport();
  if (std::exchange(show_review, false)) ImGui::OpenPopup("Session quality");
  const auto* viewport = ImGui::GetMainViewport();
  const auto width = std::clamp(viewport->WorkSize.x - 24.f,1.f,760.f);
  const auto height = std::max(1.f,viewport->WorkSize.y - 24.f);
  ImGui::SetNextWindowPos(viewport->GetWorkCenter(),ImGuiCond_Always,{.5f,.5f});
  ImGui::SetNextWindowSizeConstraints({width,0.f},{width,height});
  if (!ImGui::BeginPopupModal("Session quality", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
    return std::nullopt;
  }

  std::optional<Workspace> target;
  if (review) {
    ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x);
    if (ImGui::BeginCombo("##Quality scene", selected_scene.c_str())) {
      for (const auto& [name, unused] : *review->quality) {
        if (ImGui::Selectable(name.c_str(), name == selected_scene)) selected_scene = name;
      }
      ImGui::EndCombo();
    }
    const auto& scene = review->quality->at(selected_scene);
    ImGui::Text("%zu / %zu frames with issues  |  offset limit %.2f ms",
                scene.affected_frames, scene.frames, review->limit_ms);
    if (scene.maximum_scan_gap_ms) {
      ImGui::Text("Largest LiDAR interval: %.2f ms", *scene.maximum_scan_gap_ms);
      if (scene.typical_scan_interval_ms) {
        ImGui::SameLine();
        ImGui::TextDisabled("Median %.2f ms", *scene.typical_scan_interval_ms);
      }
    }
    DrawTiming(scene,busy || checking.valid());
    if (!checking.valid()) target = DrawIssues(scene, busy, navigate);
    ImGui::SetNextItemWidth(150.f);
    ImGui::BeginDisabled(SessionQualityBusy());
    ImGui::InputDouble("Time offset limit (ms)", &limit_ms, 0., 0., "%.2f");
    ImGui::SameLine();
    if (ImGui::Button("Run checks")) CheckQuality(review->session, {});
    ImGui::EndDisabled();
  }
  if (checking.valid()) ImGui::TextUnformatted("Checking recording…");
  if (!error.empty()) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x);
    ImGui::TextUnformatted(error.c_str());
    ImGui::PopTextWrapPos();
  }
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  if (review && !reports.empty()) {
    ImGui::SameLine();
    ImGui::BeginDisabled(SessionQualityBusy());
    if (ImGui::Button("Export JSON")) ExportQuality(reports);
    ImGui::EndDisabled();
    if (exporting.valid()) {
      ImGui::SameLine();
      ImGui::TextDisabled("Saving report…");
    } else if (!review->saved_report.empty()) {
      ImGui::SameLine();
      if (ImGui::SmallButton("Copy report path")) ImGui::SetClipboardText(review->saved_report.u8string().c_str());
    }
  }
  ImGui::EndPopup();
  return target;
}
}

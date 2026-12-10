#include "perception/loop_review.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
constexpr ImU32 kAnchor = IM_COL32(67, 213, 236, 175);
constexpr ImU32 kQuery = IM_COL32(255, 173, 85, 175);
constexpr const char* kTitle = "Loop closure review";

std::future<std::vector<LoopCandidate>> report_job;
std::future<LoopOverlay> overlay_job;
std::vector<LoopCandidate> candidates;
std::optional<LoopOverlay> overlay;
std::string error;
bool open_popup{};
int selected = 1;
int draft = 1;
bool show_anchor = true, show_query = true;
ImVec2 center, pan;
float extent = 10.f, zoom = 1.f;

void FitOverlay()
{
  if (!overlay) return;
  ImVec2 low{}, high{};
  for (const auto* scan : {&overlay->anchor, &overlay->query}) {
    for (const auto& point : scan->points) {
      low.x = std::min(low.x, -point.y);
      low.y = std::min(low.y, -point.x);
      high.x = std::max(high.x, -point.y);
      high.y = std::max(high.y, -point.x);
    }
  }
  center = {(low.x + high.x) / 2, (low.y + high.y) / 2};
  extent = std::max({high.x - low.x, high.y - low.y, 5.f});
  pan = {};
  zoom = 1.f;
}

void StartOverlay()
{
  const auto& candidate = candidates.at(static_cast<std::size_t>(selected - 1));
  overlay.reset();
  error.clear();
  overlay_job = std::async(std::launch::async, BuildLoopOverlay, candidate);
}

void PollJobs()
{
  try {
    if (report_job.valid() && report_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      candidates = report_job.get();
      if (candidates.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        candidates.clear();
        throw std::runtime_error("The loop report has too many candidates to browse");
      }
      if (!candidates.empty()) StartOverlay();
    }
    if (overlay_job.valid() && overlay_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      overlay = overlay_job.get();
      FitOverlay();
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void DrawOverlay()
{
  const auto available = ImGui::GetContentRegionAvail();
  const ImVec2 size{available.x, std::max(220.f, available.y - ImGui::GetFrameHeightWithSpacing() * 2)};
  const auto origin = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("Loop clouds", size);
  const auto& io = ImGui::GetIO();
  if (ImGui::IsItemActive()) {
    pan.x += io.MouseDelta.x;
    pan.y += io.MouseDelta.y;
  }
  if (ImGui::IsItemHovered() && io.MouseWheel != 0) {
    zoom = std::clamp(zoom * std::exp(.17f * io.MouseWheel), .2f, 32.f);
  }
  auto* draw = ImGui::GetWindowDrawList();
  const ImVec2 end{origin.x + size.x, origin.y + size.y};
  draw->AddRectFilled(origin, end, IM_COL32(12, 19, 27, 255), 8);
  draw->PushClipRect(origin, end, true);
  const auto scale = zoom * .9f * std::min(size.x, size.y) / extent;
  const auto screen = [&](const Vec3& point) {
    return ImVec2{origin.x + size.x / 2 + pan.x + (-point.y - center.x) * scale,
                  origin.y + size.y / 2 + pan.y + (-point.x - center.y) * scale};
  };
  const auto points = [&](const lidar_viewer::mapping::ScanOverlay& scan, ImU32 colour) {
    for (const auto& point : scan.points) {
      const auto pixel = screen(point);
      if (pixel.x < origin.x || pixel.x >= end.x || pixel.y < origin.y || pixel.y >= end.y) continue;
      draw->AddRectFilled(pixel, ImVec2{pixel.x + 1.4f, pixel.y + 1.4f}, colour);
    }
    draw->AddCircle(screen(scan.origin), 4.f, colour, 12, 1.8f);
    draw->AddLine(screen(scan.origin), screen(scan.axis_ends[0]), colour, 1.6f);
  };
  if (show_anchor) points(overlay->anchor, kAnchor);
  if (show_query) points(overlay->query, kQuery);
  draw->AddText(ImVec2{origin.x + 10, origin.y + 8}, IM_COL32(177, 189, 203, 255), "Anchor frame | forward up");
  draw->PopClipRect();
}
}

void OpenLoopReview(const std::filesystem::path& path)
{
  candidates.clear();
  overlay.reset();
  error.clear();
  selected = draft = 1;
  show_anchor = show_query = true;
  open_popup = true;
  report_job = std::async(std::launch::async, ReadLoopReview, path);
}

void ShowLoopReviewError(std::string message)
{
  candidates.clear();
  overlay.reset();
  error = std::move(message);
  open_popup = true;
}

void DrawLoopReview()
{
  if (std::exchange(open_popup, false)) ImGui::OpenPopup(kTitle);
  const auto display = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowSize({std::min(860.f, display.x - 24), std::min(680.f, display.y - 24)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(kTitle, nullptr)) return;
  PollJobs();
  if (candidates.empty()) {
    if (report_job.valid()) ImGui::TextUnformatted("Reading loop review…");
    else if (error.empty()) ImGui::TextUnformatted("No loop candidates in this report.");
  } else {
    ImGui::SetNextItemWidth(240);
    ImGui::BeginDisabled(overlay_job.valid() || candidates.size() == 1);
    ImGui::SliderInt("Candidate", &draft, 1, static_cast<int>(candidates.size()));
    if (ImGui::IsItemDeactivatedAfterEdit() && selected != draft) {
      selected = draft;
      StartOverlay();
    }
    ImGui::EndDisabled();
    const auto& row = candidates.at(static_cast<std::size_t>(selected - 1));
    ImGui::Text("Anchor %s    Query %s    Score %.3f", row.anchor.label.c_str(), row.query.label.c_str(), row.score);
    if (row.reference_status == LoopReference::Unavailable) {
      ImGui::TextDisabled("Reference pose unavailable");
    } else {
      const bool consistent = row.reference_status == LoopReference::Consistent;
      ImGui::TextColored(consistent ? ImVec4{.40f,.83f,.60f,1} : ImVec4{1,.57f,.40f,1},
                         "%s   |   Distance %.2f m   |   Error %.2f m / %.2f deg",
                         consistent ? "Reference agrees" : "Reference mismatch",
                         *row.reference_distance_m, *row.translation_error_m, *row.rotation_error_deg);
    }
    if (overlay_job.valid()) ImGui::TextUnformatted("Opening scans…");
    if (overlay) {
      ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(90, 222, 244, 255));
      ImGui::Checkbox("Anchor", &show_anchor);
      ImGui::PopStyleColor();
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255, 184, 103, 255));
      ImGui::Checkbox("Query", &show_query);
      ImGui::PopStyleColor();
      ImGui::SameLine();
      if (ImGui::SmallButton("Fit")) FitOverlay();
      DrawOverlay();
    }
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::BeginDisabled(report_job.valid() || overlay_job.valid());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}

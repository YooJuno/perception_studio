#include "perception/loop_review.hpp"
#include "perception/workspace.hpp"
#include "loop_optimizer_ui.hpp"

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
constexpr const char* kTitle = "Loop closure review###LoopClosureReview";
constexpr const char* kAlignmentTitle = "Scan alignment result###LoopClosureReview";
constexpr const char* kRevisitTitle = "Recording revisits###LoopClosureReview";

std::future<LoopReviewDocument> report_job;
std::future<LoopOverlay> overlay_job;
std::optional<LoopReviewDocument> review;
std::optional<LoopOverlay> overlay;
std::string error;
std::filesystem::path exported;
bool open_popup{};
bool changed{};
int selected = 1;
int draft = 1;
bool show_anchor = true, show_query = true;
ImVec2 center, pan, review_viewport_size;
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
  const auto& candidate = review->candidates.at(static_cast<std::size_t>(selected - 1));
  overlay.reset();
  error.clear();
  overlay_job = std::async(std::launch::async, BuildLoopOverlay, candidate);
}

void PollJobs()
{
  try {
    if (report_job.valid() && report_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      review = report_job.get();
      if (review->candidates.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        review.reset();
        throw std::runtime_error("The loop report has too many candidates to browse");
      }
      exported = review->revision;
      if (!review->candidates.empty()) StartOverlay();
    }
    if (overlay_job.valid() && overlay_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      overlay = overlay_job.get();
      FitOverlay();
    }
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void DrawOverlay(const char* orientation)
{
  const auto available = ImGui::GetContentRegionAvail();
  const ImVec2 size{available.x, std::max(220.f, available.y - ImGui::GetFrameHeightWithSpacing() * 5)};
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
  draw->AddText(ImVec2{origin.x + 10, origin.y + 8}, IM_COL32(177, 189, 203, 255), orientation);
  draw->PopClipRect();
}
}

void OpenLoopReview(const std::filesystem::path& path)
{
  ResetLoopOptimizer();
  review.reset();
  overlay.reset();
  error.clear();
  exported.clear();
  changed = false;
  selected = draft = 1;
  show_anchor = show_query = true;
  open_popup = true;
  report_job = std::async(std::launch::async, ReadLoopDecisions, path);
}

void ShowLoopReviewError(std::string message)
{
  ResetLoopOptimizer();
  review.reset();
  overlay.reset();
  error = std::move(message);
  exported.clear();
  changed = false;
  open_popup = true;
}

void DrawLoopReview()
{
  PollJobs();
  const bool alignment = review && review->kiss_matcher.has_value();
  const bool revisits = review && review->map_closures.has_value();
  const bool research = alignment || revisits;
  const char* title = alignment ? kAlignmentTitle : revisits ? kRevisitTitle : kTitle;
  const bool opening = std::exchange(open_popup, false);
  if (opening) ImGui::OpenPopup(title);
  if (!ImGui::IsPopupOpen(title)) return;
  const auto* viewport = ImGui::GetMainViewport();
  const ImVec2 available{std::max(1.f, viewport->WorkSize.x - 24.f), std::max(1.f, viewport->WorkSize.y - 24.f)};
  if (opening || review_viewport_size.x != viewport->WorkSize.x || review_viewport_size.y != viewport->WorkSize.y) {
    ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
    ImGui::SetNextWindowSize({std::min(860.f, available.x), std::min(680.f, available.y)}, ImGuiCond_Always);
    review_viewport_size = viewport->WorkSize;
  }
  ImGui::SetNextWindowSizeConstraints({0.f, 0.f}, available);
  const bool busy = report_job.valid() || overlay_job.valid() || LoopOptimizerBusy();
  bool keep_open = true;
  if (!ImGui::BeginPopupModal(title, research && !busy ? &keep_open : nullptr)) return;
  if (alignment) {
    const auto& stats = *review->kiss_matcher;
    ImGui::Text("KISS-Matcher %s · %zu final inliers · %.1f ms", stats.version.c_str(), stats.final_inliers, stats.elapsed_ms);
    ImGui::TextDisabled("Upstream returned %s · %zu rotation inliers", stats.upstream_valid ? "valid" : "invalid", stats.rotation_inliers);
  } else if (revisits) {
    const auto& stats = *review->map_closures;
    ImGui::Text("MapClosures %s · %zu scans · %zu local map%s", stats.version.c_str(), stats.scans,
                stats.local_maps, stats.local_maps == 1 ? "" : "s");
  }
  if (!review || review->candidates.empty()) {
    if (report_job.valid()) ImGui::TextUnformatted("Reading loop review…");
    else if (error.empty() && alignment) ImGui::TextUnformatted("The method could not align these scans.");
    else if (error.empty() && revisits) {
      ImGui::TextWrapped("%s", review->map_closures->local_maps < 2 ?
        "No revisits found. This recording produced fewer than two local maps to compare." :
        "The search found no revisit candidates in this recording.");
    } else if (error.empty()) ImGui::TextUnformatted("No loop candidates in this report.");
  } else {
    const auto& candidates = review->candidates;
    if (!research || candidates.size() > 1) {
      ImGui::SetNextItemWidth(240);
      ImGui::BeginDisabled(overlay_job.valid() || candidates.size() == 1);
      ImGui::SliderInt("Candidate", &draft, 1, static_cast<int>(candidates.size()));
      if (ImGui::IsItemDeactivatedAfterEdit() && selected != draft) {
        selected = draft;
        StartOverlay();
      }
      ImGui::EndDisabled();
    }
    const auto& row = candidates.at(static_cast<std::size_t>(selected - 1));
    if (alignment) {
      ImGui::TextWrapped("Reference scan %s", row.anchor.label.c_str());
      ImGui::TextWrapped("Aligned scan %s", row.query.label.c_str());
    } else if (revisits) {
      ImGui::Text("%s (first) and %s (revisit)", row.anchor.label.c_str(), row.query.label.c_str());
    } else {
      ImGui::Text("Anchor %s    Query %s", row.anchor.label.c_str(), row.query.label.c_str());
    }
    if (row.score) {
      ImGui::SameLine();
      ImGui::Text("Score %.3f", *row.score);
    }
    if (row.inliers) {
      ImGui::SameLine();
      ImGui::Text("%zu inliers", *row.inliers);
    }
    if (row.reference_status == LoopReference::Unavailable) {
      ImGui::TextDisabled("Reference pose unavailable");
    } else if (row.reference_status == LoopReference::Measured) {
      ImGui::TextWrapped("Reference distance %.2f m · Alignment error %.2f m / %.2f deg",
                  *row.reference_distance_m, *row.translation_error_m, *row.rotation_error_deg);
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
      ImGui::Checkbox(alignment ? "Reference scan" : revisits ? "First map" : "Anchor", &show_anchor);
      ImGui::PopStyleColor();
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255, 184, 103, 255));
      ImGui::Checkbox(alignment ? "Aligned scan" : revisits ? "Revisit map" : "Query", &show_query);
      ImGui::PopStyleColor();
      ImGui::SameLine();
      if (ImGui::SmallButton("Fit")) FitOverlay();
      DrawOverlay(alignment ? "Reference scan | forward up" : revisits ? "First map | forward up" :
        "Anchor frame | forward up");
    }
  }
  if (review && !review->candidates.empty() && !research) {
    auto& decision = review->decisions.at(static_cast<std::size_t>(selected - 1));
    ImGui::BeginDisabled(overlay_job.valid());
    if (ImGui::RadioButton("Unreviewed", decision == LoopDecision::Unreviewed)) {
      decision = LoopDecision::Unreviewed;
      changed = true;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Approve", decision == LoopDecision::Approved)) {
      decision = LoopDecision::Approved;
      changed = true;
    }
    ImGui::SameLine();
    if (ImGui::RadioButton("Reject", decision == LoopDecision::Rejected)) {
      decision = LoopDecision::Rejected;
      changed = true;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const auto approved = std::count(review->decisions.begin(), review->decisions.end(), LoopDecision::Approved);
    ImGui::TextDisabled("%td approved", approved);
    ImGui::BeginDisabled(!changed);
    if (PrimaryAction("Export revision")) {
      try {
        exported = ExportLoopDecisions(*review);
        changed = false;
        error.clear();
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    }
    ImGui::EndDisabled();
    SameLineIfFits(changed ? "Discard draft" : "Close");
  }
  if (!research) {
    ImGui::BeginDisabled(busy);
    if (ImGui::Button(changed ? "Discard draft" : "Close")) ImGui::CloseCurrentPopup();
    ImGui::EndDisabled();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!exported.empty()) ImGui::TextWrapped("%s", exported.u8string().c_str());
  if (review && !review->candidates.empty() && !research) {
    const auto approved = std::count(review->decisions.begin(), review->decisions.end(), LoopDecision::Approved);
    const int selected_approved = review->decisions.at(static_cast<std::size_t>(selected - 1)) == LoopDecision::Approved
      ? selected : 0;
    const auto inspect = DrawLoopOptimizer(exported, changed, static_cast<std::size_t>(approved), selected_approved);
    if (inspect && *inspect > 0 && *inspect != selected && !overlay_job.valid() &&
        static_cast<std::size_t>(*inspect) <= review->candidates.size()) {
      selected = draft = *inspect;
      StartOverlay();
      ImGui::SetScrollY(0.f);
    }
  }
  ImGui::EndPopup();
}
}

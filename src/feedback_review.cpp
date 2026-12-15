#include "feedback_review.hpp"
#include <imgui.h>
#include <algorithm>

namespace perception::feedback {
namespace {
constexpr const char* Labels[] = {"Motion only", "Fixed sensors", "Reprojected fusion", "Fusion + low-speed prior"};
void Value(std::optional<double> value, const char* format, double scale = 1.)
{
  ImGui::TableNextColumn();
  if (value) ImGui::Text(format, *value * scale);
  else ImGui::TextDisabled("-");
}
}

void Draw(Review& review)
{
  ImGui::SameLine();
  if (ImGui::Button(review.totals ? "Segment details" : "All segments")) review.totals = !review.totals;
  if (ImGui::GetContentRegionAvail().x > 840.f) ImGui::SameLine();
  ImGui::TextDisabled("%s  ·  Recorded traffic  ·  %s", review.dataset.c_str(),
                      review.annotations ? "2D box checks" : "No contact labels");
  ImGui::SetNextItemWidth(std::min(330.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::BeginCombo("##FeedbackSegment", review.segments[review.selected].label.c_str())) {
    for (int i = 0; i < int(review.segments.size()); ++i) {
      if (ImGui::Selectable(review.segments[i].label.c_str(), i == review.selected)) {
        review.selected = i;
        review.step = 0;
        review.playing = false;
      }
      if (i == review.selected) ImGui::SetItemDefaultFocus();
    }
    ImGui::EndCombo();
  }
  const auto& clip = review.segments[review.selected];
  if (ImGui::GetContentRegionAvail().x > 680.f) ImGui::SameLine();
  ImGui::TextDisabled("%zu segments  ·  %.2f s  ·  Shared ADE over %.2f s", review.segments.size(), clip.duration, clip.common);
  if (!review.skipped.empty() && ImGui::IsItemHovered()) {
    ImGui::BeginTooltip();
    ImGui::TextUnformatted("No contiguous 2 s sensor window");
    for (const auto& id : review.skipped) ImGui::TextUnformatted(id.c_str());
    ImGui::EndTooltip();
  }
  const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_SizingStretchProp |
                     ImGuiTableFlags_ScrollX;
  const float width = std::max(845.f, ImGui::GetContentRegionAvail().x);
  if (review.totals && ImGui::BeginTable("##FeedbackSummary", 6, flags,
                         {0.f, ImGui::GetTextLineHeightWithSpacing()*5.f + 32.f}, width)) {
    for (const auto label : {"Policy", "Completed", "Pose limit", "View limit", "Box overlap", "Mean ADE"})
      ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (int i = 0; i < 4; ++i) {
      int complete = 0, pose = 0, view = 0, overlap = 0, count = 0;
      double sum = 0.;
      for (const auto& segment : review.segments) {
        const auto& result = segment.policies[i];
        complete += result.outcome == "complete";
        pose += result.outcome == "pose limit";
        view += result.outcome == "view limit";
        overlap += result.outcome == "overlap";
        if (result.ade) { sum += *result.ade; ++count; }
      }
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      if (ImGui::Selectable(Labels[i], review.policy == i, ImGuiSelectableFlags_SpanAllColumns)) {
        review.policy = i;
        review.step = 0;
        review.playing = false;
      }
      ImGui::TableNextColumn(); ImGui::Text("%d / %zu", complete, review.segments.size());
      ImGui::TableNextColumn(); ImGui::Text("%d", pose);
      ImGui::TableNextColumn(); ImGui::Text("%d", view);
      ImGui::TableNextColumn();
      if (review.annotations) ImGui::Text("%d", overlap);
      else ImGui::TextDisabled("-");
      Value(count ? std::optional<double>(sum / count) : std::nullopt, "%.3f m");
    }
    ImGui::EndTable();
  }
  if (!review.totals && ImGui::BeginTable("##FeedbackPolicies", 7, flags, {0.f, ImGui::GetTextLineHeightWithSpacing()*5.f + 32.f}, width)) {
    for (const auto label : {"Policy", "Outcome", "Time", "ADE", "Progress", "Jerk RMS", "Policy p95"})
      ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    if (ImGui::TableGetHoveredColumn() == 4)
      ImGui::SetTooltip("Travel along the recorded direction divided by recorded distance. May exceed 100%%.");
    if (ImGui::TableGetHoveredColumn() == 6)
      ImGui::SetTooltip("Input preparation and policy inference. Excludes simulator and rendering time.");
    for (int i = 0; i < 4; ++i) {
      const auto& result = clip.policies[i];
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      if (ImGui::Selectable(Labels[i], review.policy == i, ImGuiSelectableFlags_SpanAllColumns)) {
        review.policy = i;
        review.playing = false;
        review.step = std::min(review.step, int(result.frames.size())-1);
      }
      if (ImGui::IsItemHovered()) {
        if (i == 1) ImGui::SetTooltip("Simulated motion history with unmodified recorded sensor inputs.");
        else if (i >= 2) ImGui::SetTooltip("Reproject recorded sensors to the simulated pose. Stop at 3 m, 15 deg or below 70%% coverage.");
      }
      ImGui::TableNextColumn(); ImGui::TextUnformatted(result.outcome.c_str());
      Value(clip.times[result.frames.size()-1], "%.2f s");
      Value(result.ade, "%.2f m");
      Value(result.progress, "%.0f%%", 100.);
      Value(result.jerk, "%.2f m/s³");
      Value(result.latency, "%.1f ms");
    }
    ImGui::EndTable();
  }
  const auto& frames = clip.policies[review.policy].frames;
  const int last = int(frames.size()) - 1;
  const auto now = ImGui::GetTime();
  if (review.playing) {
    while (review.step < last && now - review.start >= clip.times[review.step+1]) ++review.step;
    if (review.step == last) review.playing = false;
  }
  ImGui::BeginDisabled(last == 0);
  if (ImGui::Button(review.playing ? "Pause" : "Play", {68.f, 0.f})) {
    if (review.step >= last) review.step = 0;
    review.playing = !review.playing;
    review.start = now - clip.times[review.step];
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(std::max(90.f, ImGui::GetContentRegionAvail().x - 345.f));
  if (ImGui::SliderInt("##FeedbackTime", &review.step, 0, last, "Step %d", ImGuiSliderFlags_AlwaysClamp))
    review.playing = false;
  ImGui::EndDisabled();
  ImGui::SameLine();
  const auto& frame = frames[review.step];
  ImGui::Text("%.2f / %.2f s   ·   %.2f m error", clip.times[review.step], clip.times[last], frame.error);
  if (review.policy >= 2 && frames.front().camera_delta) {
    if (frame.camera_delta)
      ImGui::TextDisabled("Plan shift   ·   Camera %.1f cm   ·   LiDAR %.1f cm   (?)",
                          *frame.camera_delta * 100., *frame.lidar_delta * 100.);
    else ImGui::TextDisabled("End of segment   ·   No next plan");
    if (frame.camera_delta && ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Mean change across six waypoints when one input is restored to its recorded view.\n"
                        "The other input and simulated motion stay fixed. This measures sensitivity, not accuracy.");
    }
  }
}
}  // namespace perception::feedback

#include "perception/loop_review.hpp"
#include "perception/workspace.hpp"
#include "loop_optimizer_ui.hpp"
#include "revisit_diagnostics_ui.hpp"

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
bool best_only{};
RevisitBrowser browser;
int list_position = 1;
bool show_anchor = true, show_query = true, aligned = true;
ImVec2 center, pan, review_viewport_size;
float extent = 10.f, zoom = 1.f;

const auto& Query()
{
  return aligned ? overlay->query : overlay->unaligned;
}

void FitOverlay(bool full = false)
{
  if (!overlay) return;
  ImVec2 low{}, high{};
  for (const auto* scan : {&std::as_const(overlay->anchor), &Query()}) {
    for (const auto& point : scan->points) {
      low.x = std::min(low.x, -point.y);
      low.y = std::min(low.y, -point.x);
      high.x = std::max(high.x, -point.y);
      high.y = std::max(high.y, -point.x);
    }
  }
  center = {(low.x + high.x) / 2, (low.y + high.y) / 2};
  extent = std::max({high.x - low.x, high.y - low.y, 5.f});
  if (!full && review->search) {
    const auto& origin = Query().origin;
    center = {-origin.y / 2, -origin.x / 2};
    extent = std::min(extent, 42.f + std::hypot(origin.x, origin.y));
  }
  pan = {};
  zoom = 1.f;
}

void StartOverlay()
{
  overlay.reset();
  if (!browser.active && review->candidates.empty()) return;
  const auto& candidate = browser.active ? browser.Current(*review->search).pair :
                          review->candidates.at(static_cast<std::size_t>(selected - 1));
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
      best_only = review->search && review->search->best_pairs.size() < review->candidates.size();
      list_position = draft = 1;
      if (best_only) selected = review->search->best_pairs.front()+1;
      if (review->search && !review->search->gaps)
        UseSearchTrajectory(review->source.parent_path() / "trajectory.csv");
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

void DrawMissedRevisits(const RevisitSearch& info)
{
  if (!info.misses || !info.positives) return;
  const auto& m = *info.misses;
  const auto& single = info.single_misses;
  if (!ImGui::BeginTable("##RevisitMisses", single ? 3 : 2, ImGuiTableFlags_RowBg)) return;
  ImGui::TableSetupColumn("Missed revisits");
  ImGui::TableSetupColumn("Single scan", ImGuiTableColumnFlags_WidthFixed);
  if (single) ImGui::TableSetupColumn("Accumulated", ImGuiTableColumnFlags_WidthFixed);
  ImGui::TableHeadersRow();
  const auto row = [&](const char* label, const char* hint, std::size_t MissedRevisits::*field) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextWrapped("%s", label);
    ImGui::SetItemTooltip("%s", hint);
    if (single) {
      ImGui::TableNextColumn();
      ImGui::Text("%zu", (*single).*field);
    }
    ImGui::TableNextColumn();
    ImGui::Text("%zu", m.*field);
  };
  row("No nearby scan checked", "No eligible earlier scan reached geometric verification.", &MissedRevisits::not_verified);
  row("Verification failed", "No eligible pair passed the geometric check.", &MissedRevisits::failed);
  row("Below minimum score", "Verification succeeded but the score was too low.", &MissedRevisits::below_threshold);
  row("Pose mismatch", "Accepted transforms disagreed with the measured poses.", &MissedRevisits::disagreement);
  ImGui::EndTable();
}

void DrawOverlay(const char* orientation)
{
  const auto available = ImGui::GetContentRegionAvail();
  const float rows = (review->kiss_matcher || review->map_closures) ? .5f : 3.6f;
  const ImVec2 size{std::max(1.f, available.x), std::max(163.f, available.y - ImGui::GetFrameHeightWithSpacing() * rows)};
  const auto origin = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("Loop clouds", size);
  const auto& io = ImGui::GetIO();
  if (ImGui::IsItemActive()) {
    pan.x += io.MouseDelta.x;
    pan.y += io.MouseDelta.y;
  }
  if (ImGui::IsItemHovered() && io.MouseWheel != 0) {
    const auto before = zoom;
    zoom = std::clamp(zoom * std::exp(.17f * io.MouseWheel), .2f, 32.f);
    pan.x += (1.f - zoom/before) * (io.MousePos.x - origin.x - size.x/2 - pan.x);
    pan.y += (1.f - zoom/before) * (io.MousePos.y - origin.y - size.y/2 - pan.y);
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
  if (show_query) points(Query(), kQuery);
  draw->AddText(ImVec2{origin.x + 10, origin.y + 8}, IM_COL32(177, 189, 203, 255), orientation);
  draw->PopClipRect();
}

void OverlayControls(bool alignment, bool revisits)
{
  if (overlay_job.valid()) ImGui::TextUnformatted("Opening scans…");
  if (overlay) {
    ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(90, 222, 244, 255));
    ImGui::Checkbox(alignment ? "Reference scan" : revisits ? "First map" : "Anchor", &show_anchor);
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255, 184, 103, 255));
    ImGui::Checkbox(alignment ? "Aligned scan" : revisits ? "Revisit map" : "Query", &show_query);
    ImGui::PopStyleColor();
    if (!show_anchor && !show_query) {
      if (ImGui::IsItemEdited()) show_anchor = true;
      else show_query = true;
    }
    const auto* label = browser.active ? "Use reference pose" : "Aligned";
    SameLineIfFits(label);
    ImGui::Checkbox(label, &aligned);
    ImGui::SetItemTooltip("Turn off to see both scans at their own sensor origins.");
    SameLineIfFits("Fit");
    if (ImGui::SmallButton("Fit")) FitOverlay(true);
    if (review->search) {
      SameLineIfFits("Nearby");
      if (ImGui::SmallButton("Nearby")) FitOverlay();
    }
    DrawOverlay(browser.active ? (aligned ? "Reference poses  |  Keyframes only" : "Sensor origins  |  Keyframes only") :
                alignment ? "Reference scan | forward up" : revisits ? "First map | forward up" :
      "Anchor frame | forward up");
  }
}
}

void OpenLoopReview(const std::filesystem::path& path)
{
  ResetLoopOptimizer();
  browser = {};
  review.reset();
  overlay.reset();
  error.clear();
  exported.clear();
  changed = false;
  selected = draft = 1;
  show_anchor = show_query = aligned = true;
  open_popup = true;
  report_job = std::async(std::launch::async, ReadLoopDecisions, path);
}

void ShowLoopReviewError(std::string message)
{
  ResetLoopOptimizer();
  browser = {};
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
  const bool examples = review && review->search && !review->search->examples.empty();
  const bool compact = !report_job.valid() && !examples && (!review || review->candidates.empty());
  if (compact) {
    ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
    ImGui::SetNextWindowSize({std::min(520.f, available.x), 0.f}, ImGuiCond_Always);
  } else if (opening || review_viewport_size.x != viewport->WorkSize.x || review_viewport_size.y != viewport->WorkSize.y) {
    ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_Always, {.5f, .5f});
    ImGui::SetNextWindowSize({std::min(960.f, available.x), std::min(780.f, available.y)}, ImGuiCond_Always);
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
  if (examples) {
    const auto& info = *review->search;
    ImGui::BeginDisabled(busy);
    if (ImGui::Button(browser.active ? "Back to candidates" : "Inspect revisits")) {
      if (browser.active) browser = {};
      else browser.Select(info, info.positives == info.matches ? 8 : 0);
      aligned = show_anchor = show_query = true;
      StartOverlay();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Inspect measured scan pairs separately from loop decisions.");
    SameLineIfFits("100 missed   100 matched");
    ImGui::TextDisabled("%zu missed   %zu matched", info.positives - info.matches, info.matches);
    if (browser.active) {
      if (browser.Draw(info, overlay_job.valid())) StartOverlay();
      OverlayControls(false, false);
      if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
      ImGui::EndPopup();
      return;
    }
  }
  if (review && review->search) {
    const auto& info = *review->search;
    ImGui::Text("InLiER   ·   %zu scans   ·   %zu pairs", info.scans, review->candidates.size());
    if (info.queries < review->candidates.size()) {
      SameLineIfFits("Best per scan");
      ImGui::BeginDisabled(overlay_job.valid());
      if (ImGui::Checkbox("Best per scan", &best_only)) {
        if (best_only) {
          const auto& rows = review->original.at("candidates");
          const auto& query = rows.at(selected-1).at("query").at("session_frame");
          const auto it = std::find_if(info.best_pairs.begin(), info.best_pairs.end(), [&](int i) {
            return rows.at(i).at("query").at("session_frame") == query;
          });
          list_position = draft = int(it-info.best_pairs.begin())+1;
          if (it != info.best_pairs.end() && selected != *it + 1) {
            selected = *it + 1;
            StartOverlay();
          }
        } else list_position = draft = selected;
      }
      ImGui::EndDisabled();
      ImGui::SetItemTooltip("Highest InLiER score for each of %zu query scans. Decisions stay with the original pairs.", info.queries);
    }
    if (info.window > 1) {
      if (info.positives)
        ImGui::TextWrapped("Matched revisits   %zu / %zu single   ·   %zu / %zu accumulated",
                           info.single_matches, info.positives, info.matches, info.positives);
      else
        ImGui::TextWrapped("Scans with candidates   %zu single   ·   %zu accumulated   ·   No confirmed returns",
                           info.single_queries, info.queries);
      ImGui::TextDisabled("1 scan   %.1f s   ·   Up to %zu scans   %.1f s", info.single_seconds, info.window, info.seconds);
      ImGui::SetItemTooltip("Search time without GICP odometry. Reviewing the accumulated results below.");
    }
    if (info.gaps) {
      ImGui::TextColored({1,.72f,.40f,1}, "%zu recording gaps   ·   longest %.1f s", info.gaps, info.longest_interval_s);
      ImGui::SetItemTooltip("Over five times the median scan interval. Inspect the trajectory before adding it to the pose graph.");
    }
    if (ImGui::TreeNode("Search details")) {
      ImGui::Text("Matching   %s", info.profile == "neighbor" ? "Sparse + nearby bins" :
                                   info.profile == "sparse" ? "Sparse heights" : "InLiER default");
      ImGui::TextWrapped("GICP   %zu / %zu registered   ·   Minimum score %.2f   ·   Excluded %.1f s",
                         info.accepted, info.scans, info.score, info.exclusion_s);
      if (info.window > 1)
        ImGui::TextWrapped("%zu / %zu full windows   ·   Current scan and up to %zu earlier scans",
                           info.full_windows, info.accepted, info.window - 1);
      if (info.positives && info.window == 1) {
        ImGui::TextWrapped("Reference revisits   %zu / %zu with a matching pose", info.matches, info.positives);
        ImGui::SetItemTooltip("Returned within %.1f m after leaving a %.1f m radius.", info.radius_m, info.departure_m);
      }
      if (info.negatives && info.window > 1)
        ImGui::TextWrapped("No nearby reference   %zu / %zu single   ·   %zu / %zu accumulated with a candidate",
                           info.single_alerts, info.negatives, info.alerts, info.negatives);
      else if (info.negatives)
        ImGui::TextWrapped("No nearby reference   %zu / %zu with a candidate", info.alerts, info.negatives);
      if (info.nearby || info.missing)
        ImGui::TextWrapped("No recorded departure   %zu   ·   Missing reference   %zu", info.nearby, info.missing);
      DrawMissedRevisits(info);
      if (ImGui::SmallButton("Copy report path")) ImGui::SetClipboardText(review->source.u8string().c_str());
      ImGui::TreePop();
    }
  }
  if (!review || review->candidates.empty()) {
    if (report_job.valid()) ImGui::TextUnformatted("Reading loop review…");
    else if (error.empty() && alignment) ImGui::TextUnformatted("The method could not align these scans.");
    else if (error.empty() && revisits) {
      ImGui::TextWrapped("%s", review->map_closures->local_maps < 2 ?
        "No revisits found. This recording produced fewer than two local maps to compare." :
        "The search found no revisit candidates in this recording.");
    } else if (error.empty() && review && review->search) {
      const auto& info = *review->search;
      if (info.positives) {
        ImGui::TextWrapped("No matches for %zu reference revisits.", info.positives);
        if (info.misses && info.misses->below_threshold)
          ImGui::TextWrapped("%zu fell below the minimum score. Review Search settings.", info.misses->below_threshold);
        else if (info.misses) ImGui::TextWrapped("See Search details for missed revisits.");
      }
      else if (info.negatives) ImGui::TextWrapped("The recorded poses show no returns in %zu comparable scans.", info.negatives);
      else ImGui::TextWrapped("No matches. The reference data cannot confirm a departure and return.");
    } else if (error.empty()) ImGui::TextUnformatted("No loop candidates in this report.");
  } else {
    const auto& candidates = review->candidates;
    if (!research || candidates.size() > 1) {
      const int total = static_cast<int>(best_only ? review->search->best_pairs.size() : candidates.size());
      const auto index = [&](int position) {
        return best_only ? review->search->best_pairs.at(position-1) : position-1;
      };
      ImGui::BeginDisabled(overlay_job.valid() || total == 1);
      bool go = false;
      if (ImGui::ArrowButton("##Previous pair", ImGuiDir_Left)) {
        draft = list_position == 1 ? total : list_position - 1;
        go = true;
      }
      ImGui::SameLine();
      ImGui::SetNextItemWidth(200);
      const auto format = "Pair %d of " + std::to_string(total);
      ImGui::SliderInt("##Candidate", &draft, 1, total, format.c_str(), ImGuiSliderFlags_AlwaysClamp);
      go |= ImGui::IsItemDeactivatedAfterEdit();
      ImGui::SameLine();
      if (ImGui::ArrowButton("##Next pair", ImGuiDir_Right)) {
        draft = list_position == total ? 1 : list_position + 1;
        go = true;
      }
      if (!research) {
        const auto jump = [&](const char* label, auto matches) {
          for (int offset = 1; offset < total; ++offset) {
            const int position = int((std::size_t(list_position-1) + offset) % total) + 1;
            if (!matches(index(position))) continue;
            SameLineIfFits(label);
            if (ImGui::SmallButton(label)) { draft = position; go = true; }
            break;
          }
        };
        jump("Next pending", [&](auto i) { return review->decisions[i] == LoopDecision::Unreviewed; });
        jump("Next mismatch", [&](auto i) { return candidates[i].reference_status == LoopReference::Inconsistent; });
      }
      if (go && list_position != draft) {
        list_position = draft;
        selected = index(draft)+1;
        StartOverlay();
      }
      ImGui::EndDisabled();
    }
    const auto& row = candidates.at(static_cast<std::size_t>(selected - 1));
    if (review->search) {
      const auto& pair = review->original.at("candidates").at(selected-1);
      ImGui::Text("Scans %s and %s", pair.at("anchor").at("session_frame").dump().c_str(),
                  pair.at("query").at("session_frame").dump().c_str());
      ImGui::SetItemTooltip("%s / %s", row.anchor.label.c_str(), row.query.label.c_str());
      const auto& check = pair.at("reference_check");
      if (check.contains("visit") && check.at("visit") == "nearby_only") {
        SameLineIfFits("No departure recorded");
        ImGui::TextColored({1,.72f,.40f,1}, "No departure recorded");
        ImGui::SetItemTooltip("Both scans are nearby, but no intermediate reference pose exceeds %.1f m.", review->search->departure_m);
      }
    } else if (alignment) {
      ImGui::TextWrapped("Reference scan %s", row.anchor.label.c_str());
      ImGui::TextWrapped("Aligned scan %s", row.query.label.c_str());
    } else if (revisits) {
      ImGui::Text("%s (first) and %s (revisit)", row.anchor.label.c_str(), row.query.label.c_str());
    } else {
      ImGui::Text("Anchor %s    Query %s", row.anchor.label.c_str(), row.query.label.c_str());
    }
    if (row.score) {
      SameLineIfFits("Score 0.000");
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
    OverlayControls(alignment, revisits);
  }
  if (review && !review->candidates.empty() && !research) {
    auto& decision = review->decisions.at(static_cast<std::size_t>(selected - 1));
    ImGui::BeginDisabled(overlay_job.valid() || !overlay);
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
  if (!exported.empty()) {
    SameLineIfFits("Saved revision");
    if (ImGui::SmallButton("Copy revision path")) ImGui::SetClipboardText(exported.u8string().c_str());
    ImGui::SetItemTooltip("%s", exported.u8string().c_str());
  }
  if (review && !review->candidates.empty() && !research) {
    const auto approved = std::count(review->decisions.begin(), review->decisions.end(), LoopDecision::Approved);
    const int selected_approved = review->decisions.at(static_cast<std::size_t>(selected - 1)) == LoopDecision::Approved
      ? selected : 0;
    const auto inspect = DrawLoopOptimizer(exported, changed, static_cast<std::size_t>(approved), selected_approved);
    if (inspect && *inspect > 0 && *inspect != selected && !overlay_job.valid() &&
        static_cast<std::size_t>(*inspect) <= review->candidates.size()) {
      best_only = false;
      selected = draft = list_position = *inspect;
      StartOverlay();
      ImGui::SetScrollY(0.f);
    }
  }
  ImGui::EndPopup();
}
}

#include "failure_review.hpp"
#include "camera_lidar_preview.hpp"
#include "session_labels.hpp"
#include "session_review_bundle_ui.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <future>
#include <set>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
constexpr char Title[] = "Failure review";
constexpr const char* status_names[] = {"Pending", "Needs correction", "Reviewed"};

struct ReviewList {
  FailureQueue queue;
  std::vector<std::optional<FailureStatus>> statuses;
  std::set<std::string> scenes;
};

ReviewList list;
std::future<ReviewList> loading;
bool show{}, refresh{}, pending_only{};
bool read_link{};
int filter{}, input_filter{};
std::string scene, selected, error;
std::size_t selected_track{};
fs::path report_filter;
bool sensor_cases_only{};
std::optional<std::size_t> linked_revision;

fs::path Reviews(const fs::path& cache) { return cache.parent_path() / "failure-reviews"; }

void Load(const fs::path& cache)
{
  if (loading.valid()) return;
  error.clear();
  loading = std::async(std::launch::async, [cache] {
    ReviewList result{ReadFailureQueue(cache), {}, {}};
    for (const auto& item : result.queue.cases) {
      result.scenes.insert(item.session->frames.at(item.frame).scene);
      try { result.statuses.push_back(ReadFailureStatus(Reviews(cache), item)); }
      catch (const std::exception&) { result.statuses.push_back(std::nullopt); }
    }
    return result;
  });
}

void ResumeCase(const std::string& id)
{
  selected = id;
  show = read_link = true;
}

void EditLabels(const FailureCase& item)
{
  OpenCaseLabelReview(item.session, item.frame, item.run / "labels", item.id,
                      [id = item.id] { ResumeCase(id); });
}

const TrackTransition* SelectedTransition(const FailureCase& item)
{
  if (!item.sensor_fault || item.sensor_fault->transitions.empty()) return nullptr;
  const auto& transitions = item.sensor_fault->transitions;
  if (selected_track >= transitions.size()) selected_track = 0;
  return &transitions[selected_track];
}

void OpenFrame(const FailureCase& item, std::size_t frame)
{
  const auto& capture = item.session->frames.at(frame);
  if (!CanPreviewCameraLidar(capture))
    throw std::runtime_error("This frame needs its camera image, calibration and LiDAR scan.");
  std::function<void()> edit;
  std::string_view camera, notice;
  fs::path predictions = item.run / "labels", baseline;
  if (item.sensor_fault) {
    if (item.sensor_fault->camera != "all" && CanPreviewCameraLidar(capture, item.sensor_fault->camera))
      camera = item.sensor_fault->camera;
    predictions.clear();
    notice = "Recorded camera and LiDAR with original calibration.";
    if (item.sensor_fault->tracked) {
      const auto& mode = item.sensor_fault->mode;
      predictions = item.run / mode;
      baseline = item.run / (mode == "normal" ? "lidar" : "normal");
      if (mode == "normal") notice = "A: LiDAR only    B: Fusion";
      else if (mode == "dropout") notice = "A: Fusion    B: Camera dropout";
      else if (mode == "yaw") notice = "A: Fusion    B: Calibration yaw";
      else notice = "A: Fusion    B: Camera delay";
    }
  } else if (frame == item.frame) {
    edit = [item] { EditLabels(item); };
  }
  std::string_view focus;
  if (const auto* track = SelectedTransition(item))
    focus = frame == item.frame ? track->current_id : track->previous_id;
  OpenFailureCameraLidar(item.session, frame, predictions,
                         item.sensor_fault || item.kind == FailureKind::Missed,
                         std::move(edit), camera, notice, baseline, focus);
  error.clear();
}

const char* VariantName(const std::string& mode)
{
  if (mode == "normal") return "Fusion";
  if (mode == "dropout") return "Dropout";
  if (mode == "delay") return "Delay";
  return "Yaw";
}

std::size_t FrameNumber(const FailureCase& item, std::size_t index)
{
  if (!item.sensor_fault || !item.sensor_fault->tracked) return index + 1;
  const auto& frames = item.session->frames;
  return std::count_if(frames.begin(), frames.begin() + index + 1,
                       [&](const auto& frame) { return frame.scene == frames[item.frame].scene; });
}

void DrawCases()
{
  const auto& cases = list.queue.cases;
  std::vector<std::size_t> visible;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto& item = cases[i];
    constexpr const char* modes[] = {"", "normal", "dropout", "yaw", "delay"};
    if ((scene.empty() || item.session->frames[item.frame].scene == scene) &&
        (!input_filter || (item.sensor_fault && item.sensor_fault->mode == modes[input_filter])) &&
        (filter == 0 || filter == static_cast<int>(item.kind) + 1) &&
        (!sensor_cases_only || item.sensor_fault) &&
        (report_filter.empty() || item.run / "summary.json" == report_filter) &&
        (!pending_only || list.statuses[i] == FailureStatus::Pending))
      visible.push_back(i);
  }
  if (std::none_of(visible.begin(), visible.end(), [&](auto i){ return cases[i].id == selected; })) {
    selected_track = 0;
    selected = visible.empty() ? "" : cases[visible.front()].id;
    read_link = true;
  }
  if (visible.empty()) {
    ImGui::TextDisabled("No cases match the current filters.");
    return;
  }
  ImGui::TextDisabled("%zu of %zu cases", visible.size(), cases.size());
  const auto height = std::max(90.f, ImGui::GetContentRegionAvail().y - 235.f);
  if (!ImGui::BeginTable("Failure cases", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                         ImGuiTableFlags_SizingStretchProp, {0.f, height})) return;
  ImGui::TableSetupColumn("Scene");
  ImGui::TableSetupColumn("Frame");
  ImGui::TableSetupColumn("Issue", ImGuiTableColumnFlags_WidthStretch, 1.6f);
  ImGui::TableSetupColumn("Count / A to B");
  ImGui::TableSetupColumn("Status", ImGuiTableColumnFlags_WidthStretch, 1.4f);
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  ImGuiListClipper clipper;
  clipper.Begin(static_cast<int>(visible.size()));
  while (clipper.Step()) {
    for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
      const auto i = visible[row];
      const auto& item = cases[i];
      const auto& frame = item.session->frames[item.frame];
      ImGui::PushID(item.id.c_str());
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      if (ImGui::Selectable(frame.scene.c_str(), selected == item.id, ImGuiSelectableFlags_SpanAllColumns)) {
        if (selected != item.id) selected_track = 0;
        selected = item.id;
        read_link = true;
        try { OpenFrame(item, item.frame); }
        catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::TableNextColumn();
      ImGui::Text("%zu", FrameNumber(item, item.frame));
      ImGui::SetItemTooltip("%s", frame.token.c_str());
      ImGui::TableNextColumn();
      if (item.sensor_fault) {
        const char* metric = item.kind == FailureKind::Missed ? "Missed" : FailureKindLabel(item.kind);
        ImGui::Text("%s · %s", metric, VariantName(item.sensor_fault->mode));
      } else ImGui::TextUnformatted(FailureKindLabel(item.kind));
      ImGui::TableNextColumn();
      if (item.sensor_fault)
        ImGui::Text("%zu to %zu", item.sensor_fault->normal, item.sensor_fault->fault);
      else ImGui::Text("%zu", item.count);
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(list.statuses[i] ? status_names[static_cast<int>(*list.statuses[i])] : "Unavailable");
      ImGui::PopID();
    }
  }
  ImGui::EndTable();
}

std::string TransitionLabel(const FailureCase& item, const TrackTransition& track)
{
  const auto label = [](const std::string& id) { return id.rfind("track-", 0) == 0 ? "#" + id.substr(6) : id; };
  return track.category + "  " + label(track.previous_id) + " to " + label(track.current_id) +
         "    from frame " + std::to_string(FrameNumber(item, track.previous_frame));
}

void DrawSelection(const fs::path& cache)
{
  const auto& cases = list.queue.cases;
  const auto found = std::find_if(cases.begin(), cases.end(), [&](const auto& item) { return item.id == selected; });
  if (found == cases.end()) return;
  const auto& item = *found;
  const auto& frame = item.session->frames[item.frame];
  const auto labels = item.run / "labels";
  if (std::exchange(read_link, false)) {
    linked_revision.reset();
    try {
      if (!item.sensor_fault) linked_revision = FindCaseLabelRevision(frame, labels, item.id);
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  auto& status = list.statuses[static_cast<std::size_t>(found - cases.begin())];
  ImGui::SeparatorText("Selected case");
  ImGui::TextWrapped("%s · Frame %zu · %s · %s", frame.scene.c_str(), FrameNumber(item, item.frame),
                     FailureKindLabel(item.kind), item.model.c_str());
  if (item.sensor_fault) {
    const auto& fault = *item.sensor_fault;
    const auto* camera = fault.camera == "all" ? "All cameras" : fault.camera.c_str();
    const auto last = fault.first + fault.length - 1;
    if (fault.mode == "yaw") ImGui::TextWrapped("Calibration yaw %+.1f° · %s · Scene frames %zu-%zu",
                                               fault.yaw_deg, camera, fault.first, last);
    else if (fault.mode == "delay") ImGui::TextWrapped("Delay %zu ms · %s · Scene frames %zu-%zu",
                                                      fault.delay_ms, camera, fault.first, last);
    else if (fault.mode == "dropout") ImGui::TextWrapped("Camera dropout · %s · Scene frames %zu-%zu", camera, fault.first, last);
    if (fault.mode == "normal") ImGui::Text("LiDAR %zu · Fusion %zu (+%zu)", fault.normal, fault.fault, item.count);
    else ImGui::Text("Normal %zu · With fault %zu (+%zu)", fault.normal, fault.fault, item.count);
  } else if (item.previous) ImGui::TextWrapped("%s · ID %s to %s", item.category.c_str(),
                                        item.previous_id.c_str(), item.current_id.c_str());
  auto prior = item.previous;
  if (const auto* transition = SelectedTransition(item)) {
    const auto& changes = item.sensor_fault->transitions;
    const auto title = TransitionLabel(item, *transition);
    if (changes.size() > 1) {
      ImGui::SetNextItemWidth(std::min(385.f, ImGui::GetContentRegionAvail().x));
      if (ImGui::BeginCombo("##TrackTransition", title.c_str())) {
        for (std::size_t i = 0; i < changes.size(); ++i) {
          ImGui::PushID(static_cast<int>(i));
          if (ImGui::Selectable(TransitionLabel(item, changes[i]).c_str(), selected_track == i))
            selected_track = i;
          ImGui::PopID();
        }
        ImGui::EndCombo();
      }
    } else ImGui::TextUnformatted(title.c_str());
    const auto& active = changes[selected_track];
    prior = active.previous_frame;
    if (active.previous_still_visible && active.previous_id != active.current_id) {
      SameLineIfFits("Previous ID still present");
      ImGui::TextDisabled("Previous ID still present");
    }
  }
  if (linked_revision) ImGui::Text("Saved label revision v%zu", *linked_revision);
  ImGui::SetNextItemWidth(155.f);
  int next = static_cast<int>(status.value_or(FailureStatus::Pending));
  ImGui::BeginDisabled(!status);
  if (ImGui::Combo("Review status", &next, status_names, IM_ARRAYSIZE(status_names))) {
    try {
      const auto choice = static_cast<FailureStatus>(next);
      SaveFailureStatus(Reviews(cache), item, choice);
      status = choice;
      error.clear();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  ImGui::EndDisabled();
  if (!status) ImGui::TextDisabled("The saved review could not be read.");
  bool edit = false;
  if (!item.sensor_fault) {
    SameLineIfFits("Edit 3D labels…");
    edit = ImGui::Button("Edit 3D labels…");
  }
  SameLineIfFits("Open frame");
  const bool current = ImGui::Button("Open frame");
  bool export_labels = false;
  if (linked_revision) {
    SameLineIfFits("Export reviewed frames…");
    export_labels = ImGui::Button("Export reviewed frames…");
  }
  bool previous = false;
  if (prior) {
    SameLineIfFits("Previous observation");
    previous = ImGui::Button("Previous observation");
  }
  try {
    if (current || previous) OpenFrame(item, previous ? *prior : item.frame);
    if (edit) {
      EditLabels(item);
      error.clear();
    }
    if (export_labels) {
      OpenReviewedSceneExport(item.session, labels, frame.scene, {}, item.frame,
                              [id = item.id] { ResumeCase(id); });
      error.clear();
    }
  } catch (const std::exception& problem) { error = problem.what(); }
}
}

void OpenFailureReview(const fs::path& fault_report)
{
  report_filter = fault_report;
  sensor_cases_only = !fault_report.empty();
  if (sensor_cases_only) {
    selected.clear();
    scene.clear();
    filter = input_filter = 0;
    pending_only = false;
  }
  show = refresh = read_link = true;
}

void DrawFailureReview(const fs::path& cache)
{
  if (cache.empty()) return;
  if (std::exchange(show, false)) OpenWorkspacePage(Title);
  if (loading.valid() && loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      list = loading.get();
      read_link = true;
      if (!list.scenes.count(scene)) scene.clear();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  if (refresh && !loading.valid()) {
    refresh = false;
    Load(cache);
  }
  if (!BeginWorkspacePage(Title)) return;
  ImGui::BeginDisabled(loading.valid());
  if (ImGui::Button("Refresh results")) Load(cache);
  ImGui::EndDisabled();
  if (loading.valid()) {
    ImGui::TextDisabled("Reading saved detector results…");
  } else if (list.queue.scenes == 0) {
    ImGui::TextWrapped("Run scene detection or a sensor fault A/B comparison on an imported nuScenes recording.");
  } else if (list.queue.cases.empty()) {
    ImGui::TextDisabled("No failures in the saved results for %zu recording scenes.", list.queue.scenes);
  } else {
    SameLineIfFits("All scenes     ");
    ImGui::SetNextItemWidth(140.f);
    if (ImGui::BeginCombo("##FailureScene", scene.empty() ? "All scenes" : scene.c_str())) {
      if (ImGui::Selectable("All scenes", scene.empty())) scene.clear();
      for (const auto& name : list.scenes)
        if (ImGui::Selectable(name.c_str(), scene == name)) scene = name;
      ImGui::EndCombo();
    }
    SameLineIfFits("Missed detections");
    ImGui::SetNextItemWidth(150.f);
    constexpr const char* kinds[] = {"All issues", "Missed detections", "False positives", "ID switch", "Track gap"};
    ImGui::Combo("##FailureKind", &filter, kinds, IM_ARRAYSIZE(kinds));
    SameLineIfFits("All inputs          ");
    ImGui::SetNextItemWidth(145.f);
    ImGui::Combo("##InputMode", &input_filter, "All inputs\0Fusion\0Dropout\0Yaw\0Delay\0");
    SameLineIfFits("Pending only");
    ImGui::Checkbox("Pending only", &pending_only);
    if (!report_filter.empty()) {
      SameLineIfFits("This comparison");
      ImGui::TextDisabled("This comparison");
      SameLineIfFits("Show all results");
      if (ImGui::SmallButton("Show all results")) {
        report_filter.clear();
        sensor_cases_only = false;
      }
    } else {
      SameLineIfFits("Sensor fault cases only");
      ImGui::Checkbox("Sensor fault cases only", &sensor_cases_only);
    }
    DrawCases();
    DrawSelection(cache);
  }
  if (list.queue.skipped_reports)
    ImGui::TextDisabled("%zu unreadable or incompatible reports skipped.", list.queue.skipped_reports);
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  EndWorkspacePage();
}
}

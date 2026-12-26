#include "failure_review.hpp"
#include "camera_lidar_preview.hpp"
#include "sensor_fault_ab_ui.hpp"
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
enum class ResultSource { Latest, All, Sensor, Single };
ResultSource source = ResultSource::Latest;
std::optional<std::size_t> linked_revision;

fs::path Reviews(const fs::path& cache) { return cache.parent_path() / "failure-reviews"; }

void Load(const fs::path& cache)
{
  if (loading.valid()) return;
  error.clear();
  loading = std::async(std::launch::async, [cache] {
    ReviewList result{ReadFailureQueue(cache), {}, {}};
    for (const auto& report : result.queue.comparisons) result.scenes.insert(report.scene);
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

const std::vector<std::string>* ReviewObjects(const FailureCase& item)
{
  if (!item.sensor_fault) return nullptr;
  const auto& fault = *item.sensor_fault;
  const auto& objects = item.kind != FailureKind::FalsePositive ? fault.missed_objects
    : fault.added_false_detections.empty() ? fault.false_detections : fault.added_false_detections;
  if (objects.empty()) return nullptr;
  if (selected_track >= objects.size()) selected_track = 0;
  return &objects;
}

void OpenFrame(const FailureCase& item, std::size_t frame, std::string_view focus = {})
{
  const auto& capture = item.session->frames.at(frame);
  if (!CanPreviewCameraLidar(capture))
    throw std::runtime_error("This frame needs its camera image, calibration and LiDAR scan.");
  std::function<void()> edit;
  std::string_view camera, notice;
  fs::path predictions = item.run / "labels", baseline;
  std::optional<CameraYawFault> yaw;
  std::optional<LidarDropoutWindow> lidar_dropout;
  bool compare_detections = false;
  if (item.sensor_fault) {
    const auto& fault = *item.sensor_fault;
    if (fault.mode == "yaw")
      yaw = CameraYawFault{fault.camera, fault.first, fault.length, fault.yaw_deg, fault.yaw_excluded};
    if (fault.mode == "lidar_dropout")
      lidar_dropout = LidarDropoutWindow{fault.first, fault.length};
    if (fault.mode != "lidar_dropout" && fault.mode != "ground_recovery" && fault.camera != "all" &&
        CanPreviewCameraLidar(capture, fault.camera))
      camera = item.sensor_fault->camera;
    predictions.clear();
    notice = "Recorded camera and LiDAR with original calibration.";
    if (item.sensor_fault->tracked) {
      const auto& mode = item.sensor_fault->mode;
      predictions = item.run / mode;
      baseline = item.run / (mode == "normal" ? "lidar" : "normal");
      if (mode == "normal") notice = "A: LiDAR only    B: Fusion";
      else if (mode == "dropout") notice = "A: Fusion    B: Camera dropout";
      else if (mode == "lidar_dropout") notice = "A: Fusion    B: LiDAR dropout";
      else if (mode == "ground_recovery") notice = "A: Fusion    B: Ground recovery";
      else if (mode == "yaw") notice = "A: Fusion    B: Calibration yaw";
      else notice = "A: Fusion    B: Camera delay";
      const bool review_detections = item.kind == FailureKind::FalsePositive ||
                                     (mode == "ground_recovery" && item.kind == FailureKind::Missed);
      if (review_detections) {
        std::error_code error;
        const auto a = baseline.parent_path() / (baseline.filename().u8string() + "-detections");
        const auto b = predictions.parent_path() / (predictions.filename().u8string() + "-detections");
        if (fs::is_directory(a, error) && fs::is_directory(b, error)) {
          predictions = b;
          baseline = a;
          compare_detections = true;
        }
      }
    }
  } else if (frame == item.frame) {
    edit = [item] { EditLabels(item); };
  }
  auto focus_layer = FailurePreviewFocus::Prediction;
  if (focus.empty()) {
    if (const auto* track = SelectedTransition(item))
      focus = frame == item.frame ? track->current_id : track->previous_id;
    else if (const auto* objects = ReviewObjects(item); objects && frame == item.frame) {
      if (item.kind == FailureKind::Missed) {
        focus = objects->at(selected_track);
        focus_layer = FailurePreviewFocus::Reference;
      } else if (compare_detections) focus = objects->at(selected_track);
    }
  }
  OpenFailureCameraLidar(item.session, frame, predictions,
                         item.sensor_fault || item.kind == FailureKind::Missed,
                         std::move(edit), camera, notice, baseline, focus, yaw, focus_layer,
                         lidar_dropout, compare_detections);
  error.clear();
}

const char* VariantName(const std::string& mode)
{
  if (mode == "normal") return "Fusion";
  if (mode == "dropout") return "Camera dropout";
  if (mode == "lidar_dropout") return "LiDAR dropout";
  if (mode == "ground_recovery") return "Ground recovery";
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

std::string RunName(const SavedComparison& report)
{
  return report.report.parent_path().parent_path().filename().u8string();
}

std::string RunLabel(const SavedComparison& report)
{
  std::string tracker = report.pipeline.empty() ? "Depth KF" : "3D";
  if (report.pipeline == "paired") tracker = "Paired 3D";
  else if (report.tracker == "motion") tracker = "Motion-aware";
  else if (report.tracker == "appearance") tracker = "Motion + OSNet";
  else if (report.tracker == "mini") tracker = "Mini tuned";
  else if (report.tracker == "mini-offline") tracker = "Mini offline";
  else if (report.tracker == "mini-vehicle") tracker = "Mini + vehicle re-ID";
  else if (report.tracker == "baseline") tracker = "Baseline";
  else if (report.tracker == "custom") tracker = "Custom";
  if (report.previous_sweep) tracker += " + prior scan";
  else if (report.sparse) tracker += " + sparse";
  else if (report.recovery) tracker += " + camera";
  return RunName(report) + " · " + report.scene + " · " + tracker;
}

void DrawSource()
{
  const auto& comparisons = list.queue.comparisons;
  if (comparisons.empty() && source != ResultSource::Single) return;
  const auto active = std::find_if(comparisons.begin(), comparisons.end(),
                                   [](const auto& c) { return c.report == report_filter; });
  constexpr const char* labels[]{"Latest per scene", "All results", "All sensor comparisons"};
  const auto single = source == ResultSource::Single;
  const std::string title = single ? (active == comparisons.end() ? "Comparison unavailable" : RunLabel(*active))
                                   : labels[static_cast<int>(source)];
  SameLineIfFits("Run selection                           ");
  ImGui::SetNextItemWidth(std::min(single ? 360.f : 230.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::BeginCombo("##FailureSource", title.c_str(), ImGuiComboFlags_HeightLarge)) {
    for (int i = 0; i < IM_ARRAYSIZE(labels); ++i) {
      if (ImGui::Selectable(labels[i], source == static_cast<ResultSource>(i))) {
        source = static_cast<ResultSource>(i);
        report_filter.clear();
      }
    }
    ImGui::SeparatorText("Saved comparisons");
    for (const auto& c : comparisons) {
      const auto label = RunLabel(c) + " · " + std::to_string(c.cases) + " cases";
      ImGui::PushID(c.report.u8string().c_str());
      if (ImGui::Selectable(label.c_str(), c.report == report_filter)) {
        source = ResultSource::Single;
        report_filter = c.report;
        scene.clear();
      }
      ImGui::SetItemTooltip("%s · Frames %zu–%zu", c.camera.c_str(), c.first, c.first + c.length - 1);
      ImGui::PopID();
    }
    ImGui::EndCombo();
  } else if (source == ResultSource::Latest) {
    ImGui::SetItemTooltip("Latest comparison per recording and scene, plus current detector results.");
  } else if (single && active != comparisons.end()) {
    ImGui::SetItemTooltip("%s · Frames %zu–%zu", active->camera.c_str(), active->first,
                          active->first + active->length - 1);
    if (active->has_alignment) {
      SameLineIfFits("Open A/B summary");
      if (ImGui::SmallButton("Open A/B summary")) {
        try {
          OpenSavedSensorFaultAB(*active);
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
    }
  }
}

bool InSource(const FailureCase& item)
{
  if (source == ResultSource::All) return true;
  if (!item.sensor_fault) return source == ResultSource::Latest;
  const auto& comparison = list.queue.comparisons[item.sensor_fault->comparison_index];
  if (source == ResultSource::Single) return comparison.report == report_filter;
  return source == ResultSource::Sensor || comparison.latest;
}

void DrawCases()
{
  const auto& cases = list.queue.cases;
  std::vector<std::size_t> visible;
  std::size_t available = 0;
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const auto& item = cases[i];
    if (!InSource(item)) continue;
    ++available;
    constexpr const char* modes[] = {"", "normal", "dropout", "yaw", "delay", "lidar_dropout", "ground_recovery"};
    if ((scene.empty() || item.session->frames[item.frame].scene == scene) &&
        (!input_filter || (item.sensor_fault && item.sensor_fault->mode == modes[input_filter])) &&
        (filter == 0 || filter == static_cast<int>(item.kind) + 1) &&
        (!pending_only || list.statuses[i] == FailureStatus::Pending))
      visible.push_back(i);
  }
  if (std::none_of(visible.begin(), visible.end(), [&](auto i){ return cases[i].id == selected; })) {
    selected_track = 0;
    selected = visible.empty() ? "" : cases[visible.front()].id;
    read_link = true;
  }
  if (visible.empty()) {
    ImGui::TextDisabled(available ? "No cases match the current filters." : "No cases in the selected results.");
    return;
  }
  if (visible.size() == available) ImGui::TextDisabled("%zu cases", available);
  else ImGui::TextDisabled("%zu of %zu cases", visible.size(), available);
  const bool show_run = !list.queue.comparisons.empty() && source != ResultSource::Single;
  const auto line = ImGui::GetTextLineHeight() + 2.f * ImGui::GetStyle().CellPadding.y;
  const auto height = std::min((float(visible.size()) + 1.5f) * line,
                               std::max(90.f, ImGui::GetContentRegionAvail().y - 235.f));
  if (!ImGui::BeginTable(show_run ? "Failure history" : "Failure cases", show_run ? 6 : 5,
                         ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                         {0.f, height})) return;
  ImGui::TableSetupColumn("Scene");
  if (show_run) ImGui::TableSetupColumn("Run");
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
      if (show_run) {
        ImGui::TableNextColumn();
        if (item.sensor_fault) {
          const auto& report = list.queue.comparisons[item.sensor_fault->comparison_index];
          ImGui::TextUnformatted(RunName(report).c_str());
          ImGui::SetItemTooltip("%s", RunLabel(report).c_str());
        } else ImGui::TextDisabled("Detector");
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
      if (item.sensor_fault && item.sensor_fault->resolved) {
        ImGui::Text("%zu new", item.count);
        ImGui::SetItemTooltip("A %zu to B %zu · %zu resolved", item.sensor_fault->normal,
                              item.sensor_fault->fault, *item.sensor_fault->resolved);
      } else if (item.sensor_fault)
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
  DrawFailureDetails(item);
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
    if (!active.previous_other_target.empty()) {
      SameLineIfFits("Show reused ID");
      if (ImGui::SmallButton("Show reused ID")) {
        try { OpenFrame(item, item.frame, active.previous_id); }
        catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::SetItemTooltip("The previous ID matches reference object %s in this frame.",
                            active.previous_other_target.c_str());
    } else if (active.previous_still_visible && active.previous_id != active.current_id) {
      SameLineIfFits("Previous ID still present");
      ImGui::TextDisabled("Previous ID still present");
    }
  } else if (const auto* objects = ReviewObjects(item)) {
    const bool missed = item.kind == FailureKind::Missed;
    const bool added = !item.sensor_fault->added_false_detections.empty();
    if (objects->size() == 1)
      ImGui::TextUnformatted(missed ? "Missed reference object" : added ? "Added false detection" : "False detection in B");
    else {
      const auto name = (missed ? "Missed object " : "False detection ") + std::to_string(selected_track + 1) +
                        " / " + std::to_string(objects->size());
      ImGui::SetNextItemWidth(std::min(250.f, ImGui::GetContentRegionAvail().x));
      if (ImGui::BeginCombo("##FailureObject", name.c_str())) {
        for (std::size_t i = 0; i < objects->size(); ++i) {
          const auto label = "Object " + std::to_string(i + 1);
          if (ImGui::Selectable(label.c_str(), i == selected_track)) selected_track = i;
        }
        ImGui::EndCombo();
      }
    }
  }
  if (linked_revision) ImGui::Text("Saved label revision v%zu", *linked_revision);
  DrawFailureReviewStatus(Reviews(cache), item, status, error);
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
  source = fault_report.empty() ? ResultSource::Latest : ResultSource::Single;
  if (source == ResultSource::Single) {
    selected.clear();
    scene.clear();
    filter = input_filter = 0;
    pending_only = false;
  }
  show = refresh = read_link = true;
}

void DrawFailureDetails(const FailureCase& item)
{
  if (item.sensor_fault) {
    const auto& fault = *item.sensor_fault;
    const auto* camera = fault.camera == "all" ? "All cameras" : fault.camera.c_str();
    const auto last = fault.first + fault.length - 1;
    if (fault.mode == "yaw") ImGui::TextWrapped("Calibration yaw %+.1f° · %s · Scene frames %zu-%zu",
                                               fault.yaw_deg, camera, fault.first, last);
    else if (fault.mode == "delay") ImGui::TextWrapped("Delay %zu ms · %s · Scene frames %zu-%zu",
                                                      fault.delay_ms, camera, fault.first, last);
    else if (fault.mode == "dropout") ImGui::TextWrapped("Camera dropout · %s · Scene frames %zu-%zu", camera, fault.first, last);
    else if (fault.mode == "lidar_dropout") ImGui::TextWrapped("LiDAR dropout · Scene frames %zu-%zu", fault.first, last);
    else if (fault.mode == "ground_recovery") ImGui::TextUnformatted("Pedestrian ground recovery");
    const char* before = fault.mode == "normal" ? "LiDAR" : "Normal";
    const char* after = fault.mode == "normal" ? "Fusion" :
                        fault.mode == "ground_recovery" ? "Ground recovery" : "With fault";
    if (fault.resolved)
      ImGui::TextWrapped("%s %zu · %s %zu · %zu new, %zu resolved", before, fault.normal, after, fault.fault, item.count, *fault.resolved);
    else ImGui::TextWrapped("%s %zu · %s %zu (+%zu)", before, fault.normal, after, fault.fault, item.count);
  } else if (item.previous) ImGui::TextWrapped("%s · ID %s to %s", item.category.c_str(),
                                        item.previous_id.c_str(), item.current_id.c_str());
}

void DrawFailureReviewStatus(const fs::path& directory, const FailureCase& item,
                             std::optional<FailureStatus>& status, std::string& error)
{
  ImGui::SetNextItemWidth(155.f);
  int next = static_cast<int>(status.value_or(FailureStatus::Pending));
  ImGui::BeginDisabled(!status);
  if (ImGui::Combo("Review status", &next, status_names, IM_ARRAYSIZE(status_names))) {
    try {
      const auto choice = static_cast<FailureStatus>(next);
      SaveFailureStatus(directory, item, choice);
      status = choice;
      error.clear();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  ImGui::EndDisabled();
  if (!status) ImGui::TextDisabled("The saved review could not be read.");
}

void DrawFailureReview(const fs::path& cache)
{
  if (cache.empty()) return;
  if (std::exchange(show, false)) OpenWorkspacePage(Title);
  if (loading.valid() && loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      list = loading.get();
      read_link = true;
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
    ImGui::TextWrapped("Open a labeled nuScenes recording and run Sensor fault A/B from Scene → Labels & checks. "
                       "Open the failed frames from the comparison summary.");
    if (ImGui::Button("Choose recording")) OpenDrivingLibrary();
  } else if (list.queue.cases.empty() && list.queue.comparisons.empty()) {
    ImGui::TextDisabled("No failures in the saved results for %zu recording scenes.", list.queue.scenes);
  } else {
    if (source != ResultSource::Single) {
      SameLineIfFits("All scenes     ");
      ImGui::SetNextItemWidth(140.f);
      if (ImGui::BeginCombo("##FailureScene", scene.empty() ? "All scenes" : scene.c_str())) {
        if (ImGui::Selectable("All scenes", scene.empty())) scene.clear();
        for (const auto& name : list.scenes)
          if (ImGui::Selectable(name.c_str(), scene == name)) scene = name;
        ImGui::EndCombo();
      }
    }
    SameLineIfFits("Missed detections");
    ImGui::SetNextItemWidth(150.f);
    constexpr const char* kinds[] = {"All issues", "Missed detections", "False positives", "ID switch", "Track gap"};
    ImGui::Combo("##FailureKind", &filter, kinds, IM_ARRAYSIZE(kinds));
    SameLineIfFits("All inputs          ");
    ImGui::SetNextItemWidth(165.f);
    ImGui::Combo("##InputMode", &input_filter,
                 "All inputs\0Fusion\0Camera dropout\0Yaw\0Delay\0LiDAR dropout\0Ground recovery\0");
    SameLineIfFits("Pending only");
    ImGui::Checkbox("Pending only", &pending_only);
    DrawSource();
    DrawCases();
    DrawSelection(cache);
  }
  if (list.queue.skipped_reports)
    ImGui::TextDisabled("%zu unreadable or incompatible reports skipped.", list.queue.skipped_reports);
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  EndWorkspacePage();
}
}

#include "perception/workspace.hpp"

#include "track_review.hpp"
#include "session_review_bundle_ui.hpp"
#include "track_world_path_ui.hpp"
#include "perception/lidar_session.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <optional>
#include <utility>

namespace perception {
namespace {
constexpr const char* kTitle = "Track review";
constexpr ImU32 kDetected = IM_COL32(90, 218, 158, 255);
constexpr ImU32 kPredicted = IM_COL32(128, 176, 238, 255);
constexpr ImU32 kInterpolated = IM_COL32(251, 189, 90, 255);
constexpr ImU32 kCameraAssisted = IM_COL32(100, 205, 230, 255);
std::future<TrackReview> loading;
std::optional<TrackReview> review;
std::size_t track_index{};
std::size_t point_index{};
std::optional<std::size_t> fragment;
std::optional<std::size_t> requested_frame;
std::optional<std::string> requested_dataset_track;
std::optional<TrackDraftFocus> requested_draft;
std::optional<std::size_t> clip_preview;
std::optional<std::size_t> displayed_scan;
std::optional<WorldTrackPath> world_path;
std::vector<ImVec2> scan_points;
int frame_slider = 1;
bool scroll_to_observation{};
bool show_world_path{};
double max_gap_s = 1.;
float zoom = 1.f;
std::string error;
std::string status;
std::filesystem::path exported;
std::filesystem::path exported_world_csv;
bool show{};
bool draft{};
std::optional<TrackSwitchFocus> switch_focus;
std::filesystem::path run_revisions;
void (*return_to_report)(){};
const char* return_label = "Return to evaluation";

const char* EvidenceLabel(TrackEvidence evidence, const ReviewTrack& track)
{
  return evidence == TrackEvidence::Observed ? (track.dataset_annotations ? "Dataset annotation" : "Detection") :
         evidence == TrackEvidence::Predicted ? "Tracker prediction" :
         evidence == TrackEvidence::CameraAssisted ? "Camera + LiDAR proposal" : "Interpolation";
}

const char* DecisionLabel(ReviewBox::State state)
{
  return state == ReviewBox::State::Accepted ? "Accepted" :
         state == ReviewBox::State::Rejected ? "Rejected" : "Unreviewed";
}

ImU32 EvidenceColor(TrackEvidence evidence)
{
  return evidence == TrackEvidence::Observed ? kDetected :
         evidence == TrackEvidence::Predicted ? kPredicted :
         evidence == TrackEvidence::CameraAssisted ? kCameraAssisted : kInterpolated;
}

void SelectTrack(std::size_t index)
{
  clip_preview.reset();
  track_index = index;
  point_index = 0;
  frame_slider = 1;
  scroll_to_observation = true;
  world_path.reset();
  exported_world_csv.clear();
  fragment.reset();
  zoom = 1.f;
}

void SelectObservation(const TrackReviewLocation& location)
{
  SelectTrack(location.track);
  point_index = location.observation;
  frame_slider = static_cast<int>(point_index + 1);
}

void SelectFrameInTrack(std::size_t track, std::size_t frame)
{
  const auto& observations = review->tracks[track].observations;
  const auto at = std::lower_bound(observations.begin(), observations.end(), frame,
    [](const auto& row, auto value) { return row.frame < value; });
  if (at != observations.end() && at->frame == frame) {
    SelectObservation({track, static_cast<std::size_t>(at - observations.begin())});
  }
}

std::string TrackSummary(const ReviewTrack& track)
{
  return "#" + (track.dataset_annotations ? track.id.substr(0, 8) : track.id) + "  " + track.label + "  |  " +
         std::to_string(track.observations.front().frame + 1) + "-" +
         std::to_string(track.observations.back().frame + 1);
}

void DrawFragmentContext(const ReviewTrack& primary, const ReviewTrack& other)
{
  const auto& frames = review->session->frames;
  auto a = primary.observations.begin(), b = other.observations.begin();
  const auto next_detection = [](auto current, auto end) {
    return std::find_if(current, end, [](const auto& point) {
      return point.evidence == TrackEvidence::Observed && point.box.state != ReviewBox::State::Rejected;
    });
  };
  auto shortest = std::numeric_limits<std::int64_t>::max();
  const TrackObservation* start = nullptr;
  const TrackObservation* end = nullptr;
  while (true) {
    a = next_detection(a, primary.observations.end());
    b = next_detection(b, other.observations.end());
    if (a == primary.observations.end() || b == other.observations.end()) break;
    const auto dt = *frames[b->frame].timestamp_ns - *frames[a->frame].timestamp_ns;
    if (std::abs(dt) < shortest) {
      shortest = std::abs(dt);
      start = &*a;
      end = &*b;
    }
    if (dt > 0) ++a;
    else ++b;
  }
  if (!start) return;
  ImGui::TextDisabled("Closest observations %.2f s apart", shortest / 1e9);
  const auto& first_pose = review->scan_poses[start->frame];
  const auto& second_pose = review->scan_poses[end->frame];
  if (!first_pose || !second_pose) return;
  const Eigen::Vector3d first = *first_pose * Eigen::Map<const Eigen::Vector3d>(start->box.center.data());
  const Eigen::Vector3d second = *second_pose * Eigen::Map<const Eigen::Vector3d>(end->box.center.data());
  ImGui::SameLine();
  ImGui::TextDisabled("· %.2f m apart in world coordinates", (second - first).norm());
}

void DrawTrackSelector()
{
  ImGui::SetNextItemWidth(std::min(525.f, ImGui::GetContentRegionAvail().x));
  const auto current = TrackSummary(review->tracks[track_index]);
  if (!ImGui::BeginCombo("##track", current.c_str())) return;
  for (std::size_t index = 0; index < review->tracks.size(); ++index) {
    const auto& track = review->tracks[index];
    const auto name = TrackSummary(track) + "  |  " + track.scene + " · " + track.profile;
    ImGui::PushID(static_cast<int>(index));
    if (ImGui::Selectable(name.c_str(), index == track_index)) SelectTrack(index);
    ImGui::PopID();
  }
  ImGui::EndCombo();
}

void DrawJoin()
{
  ImGui::SetNextItemWidth(290.f);
  const auto name = fragment ? TrackSummary(review->tracks[*fragment]) : "Choose track fragment";
  if (ImGui::BeginCombo("##fragment", name.c_str())) {
    bool found = false;
    for (std::size_t index = 0; index < review->tracks.size(); ++index) {
      if (!CanJoinTracks(review->tracks[track_index], review->tracks[index])) continue;
      found = true;
      ImGui::PushID(static_cast<int>(index));
      if (ImGui::Selectable(TrackSummary(review->tracks[index]).c_str(), fragment == index)) fragment = index;
      ImGui::PopID();
    }
    if (!found) ImGui::TextDisabled("No compatible track fragments.");
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::BeginDisabled(!fragment);
  if (ImGui::Button("Join to selected ID")) {
    const auto other = *fragment;
    const auto from = TrackSummary(review->tracks[other]);
    const auto to = review->tracks[track_index].id;
    try {
      JoinTracks(*review, track_index, other);
      SelectTrack(track_index - (other < track_index ? 1 : 0));
      draft = true;
      error.clear();
      status = "Joined " + from + " to #" + to + ".";
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  if (fragment) DrawFragmentContext(review->tracks[track_index], review->tracks[*fragment]);
}

void DrawSwitchReview()
{
  try {
    const auto [before, after] = LocateTrackSwitch(*review, *switch_focus);
    const auto& first = review->tracks[before.track];
    const auto& second = review->tracks[after.track];
    const auto& focus = *switch_focus;
    const auto previous = "Previous ID #" + focus.previous_id + "##before";
    const auto changed = (focus.previous_id == focus.current_id ? "Reacquired ID #" : "Changed ID #") + focus.current_id + "##after";
    if (ImGui::Button(previous.c_str())) SelectObservation(before);
    ImGui::SameLine();
    if (ImGui::Button(changed.c_str())) SelectObservation(after);
    if (before.track == after.track) {
      ImGui::TextDisabled("Both observations use track #%s", first.id.c_str());
      return;
    }
    const bool allowed = CanJoinTracks(first, second);
    const auto conflict = allowed ? std::nullopt : ConflictingTrackFrame(first, second);
    if (allowed || conflict) {
      ImGui::SameLine();
      ImGui::BeginDisabled(!allowed);
      const auto keep = "Keep ID #" + first.id;
      const bool join = ImGui::Button(keep.c_str());
      ImGui::EndDisabled();
      if (join) {
        const auto prior_id = first.id;
        JoinTracks(*review, before.track, after.track);
        draft = true;
        const auto locations = LocateTrackSwitch(*review, focus);
        SelectObservation(locations[1]);
        error.clear();
        status = "Joined track fragments under #" + prior_id + ".";
        return;
      }
      if (conflict) {
        ImGui::Text("Overlap at scan %zu. Reject the incorrect observation before joining.", *conflict + 1);
        if (ImGui::SmallButton("Previous ID at overlap")) SelectFrameInTrack(before.track, *conflict);
        ImGui::SameLine();
        if (ImGui::SmallButton("Changed ID at overlap")) SelectFrameInTrack(after.track, *conflict);
      }
    } else {
      ImGui::TextDisabled("Joining requires the same object class and capture clock.");
    }
    DrawFragmentContext(first, second);
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void LoadSelectedScan(std::size_t index)
{
  scan_points.clear();
  displayed_scan = index;
  const auto& frame = review->session->frames[index];
  const auto handles = MakeLidarFrames({&frame}, 0, 1);
  const auto cloud = LoadFramePoints(handles.front());
  const auto step = std::max<std::size_t>(1, (cloud.points.size() + 27'999) / 28'000);
  scan_points.reserve(cloud.points.size() / step + 1);
  for (std::size_t point = 0; point < cloud.points.size(); point += step) {
    const auto& p = cloud.points[point];
    scan_points.emplace_back(p.x, p.y);
  }
}

void DrawScan(const TrackObservation& point, std::optional<std::size_t> preview = {})
{
  const auto frame = preview.value_or(point.frame);
  if (displayed_scan != frame) {
    try {
      LoadSelectedScan(frame);
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  const auto origin = ImGui::GetCursorScreenPos();
  const ImVec2 size{ImGui::GetContentRegionAvail().x, 300.f};
  if (size.x < 1.f) return;
  ImGui::InvisibleButton("##TrackScan", size);
  if (ImGui::IsItemHovered() && ImGui::GetIO().MouseWheel != 0.) {
    zoom = std::clamp(zoom * std::exp(.18f * ImGui::GetIO().MouseWheel), .25f, 12.f);
  }
  const ImVec2 end{origin.x + size.x, origin.y + size.y};
  const auto& box = point.box;
  Eigen::Vector3d center = Eigen::Map<const Eigen::Vector3d>(box.center.data());
  if (preview && review->scan_poses.at(frame) && review->scan_poses.at(point.frame))
    center = review->scan_poses[frame]->inverse() * (*review->scan_poses[point.frame] * center);
  const float scale = std::min(size.x, size.y) * zoom / 26.f;
  const auto screen = [&](double x, double y) {
    return ImVec2{origin.x + size.x / 2.f - float(y - center.y()) * scale,
                  origin.y + size.y / 2.f - float(x - center.x()) * scale};
  };
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin, end, IM_COL32(12, 19, 27, 255), 6);
  draw->PushClipRect(origin, end, true);
  for (const auto& sample : scan_points) {
    const auto pixel = screen(sample.x, sample.y);
    if (pixel.x < origin.x || pixel.x >= end.x || pixel.y < origin.y || pixel.y >= end.y) continue;
    draw->AddRectFilled(pixel, {pixel.x + 1.4f, pixel.y + 1.4f}, IM_COL32(158, 174, 190, 140));
  }
  const auto color = preview ? kInterpolated : EvidenceColor(point.evidence);
  if (!preview) {
    const auto q = ReviewBoxOrientation(box);
    const Eigen::Quaterniond orientation(q[3], q[0], q[1], q[2]);
    const auto to_screen = [&](double x, double y) {
      const Eigen::Vector3d p = center + orientation * Eigen::Vector3d(x, y, 0.);
      return screen(p.x(), p.y());
    };
    const double x = box.size[0] / 2., y = box.size[1] / 2.;
    const ImVec2 corners[]{to_screen(-x,-y), to_screen(-x,y), to_screen(x,y), to_screen(x,-y)};
    draw->AddPolyline(corners, 4, color, ImDrawFlags_Closed, 2.0f);
    draw->AddLine(to_screen(0., 0.), to_screen(x, 0.), color, 2.0f);
  }
  draw->AddText({origin.x + 9, origin.y + 7}, color, "LiDAR top view");
  draw->PopClipRect();
}

void DrawObservationTable(const ReviewTrack& track)
{
  const auto& points = track.observations;
  ImGui::SetNextItemWidth(-58.f);
  ImGui::SliderInt("Scan", &frame_slider, 1, static_cast<int>(points.size()), "%d", ImGuiSliderFlags_AlwaysClamp);
  if (ImGui::IsItemDeactivatedAfterEdit()) {
    clip_preview.reset();
    point_index = static_cast<std::size_t>(frame_slider - 1);
    scroll_to_observation = true;
  }
  if (!ImGui::BeginTable("##observations", 3, ImGuiTableFlags_ScrollY | ImGuiTableFlags_RowBg, {0.f, 152.f})) return;
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableSetupColumn("Frame");
  ImGui::TableSetupColumn("Source");
  ImGui::TableSetupColumn("Decision");
  ImGui::TableHeadersRow();
  ImGuiListClipper clipper;
  clipper.Begin(static_cast<int>(points.size()));
  if (scroll_to_observation) clipper.IncludeItemByIndex(static_cast<int>(point_index));
  while (clipper.Step()) {
    for (int index = clipper.DisplayStart; index < clipper.DisplayEnd; ++index) {
      const auto& row = points[static_cast<std::size_t>(index)];
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      const auto frame = std::to_string(row.frame + 1);
      if (ImGui::Selectable(frame.c_str(), point_index == static_cast<std::size_t>(index),
                            ImGuiSelectableFlags_SpanAllColumns)) {
        clip_preview.reset();
        point_index = static_cast<std::size_t>(index);
        frame_slider = index + 1;
      }
      if (scroll_to_observation && point_index == static_cast<std::size_t>(index)) {
        ImGui::SetScrollHereY(.5f);
        scroll_to_observation = false;
      }
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(EvidenceLabel(row.evidence, track));
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(DecisionLabel(row.box.state));
    }
  }
  ImGui::EndTable();
}

void DrawTrackView(const ReviewTrack& track, const std::filesystem::path& trajectory_exports)
{
  if (!world_path) world_path = BuildWorldTrackPath(*review,track);
  const bool has_path = !world_path->points.empty();
  if (has_path) {
    ImGui::Checkbox("World path",&show_world_path);
    ImGui::SetItemTooltip("Use recorded LiDAR poses to show the object's movement in a fixed frame.");
    if (show_world_path && !trajectory_exports.empty()) {
      ImGui::SameLine();
      if (ImGui::SmallButton("Export track CSV")) {
        try {
          exported_world_csv = SaveWorldTrackCsv(trajectory_exports,*review,track,*world_path);
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      if (!exported_world_csv.empty()) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Copy CSV path")) ImGui::SetClipboardText(exported_world_csv.u8string().c_str());
        ImGui::SetItemTooltip("Copy the saved trajectory file path.");
      }
    }
  }
  if (!has_path || !show_world_path) {
    DrawScan(track.observations[point_index]);
    return;
  }
  if (const auto selected = DrawWorldTrackPath(*world_path,point_index)) {
    point_index = *selected;
    frame_slider = static_cast<int>(point_index + 1);
    scroll_to_observation = true;
  }
  if (world_path->connected_seconds > 0.) {
    ImGui::Text("%.1f m over %.1f s of connected observations",world_path->traveled_m,world_path->connected_seconds);
    if (const auto speed = WorldTrackSpeedAt(*world_path,point_index)) {
      ImGui::Text("Local speed %.2f m/s",*speed);
      ImGui::SetItemTooltip("Estimate from adjacent observed positions and their scan timestamps.");
    }
  } else ImGui::TextDisabled("No consecutive observations with recorded poses.");
}

void DrawDecision(ReviewTrack& track)
{
  auto& sample = track.observations[point_index];
  auto& box = sample.box;
  if (sample.anchors) ImGui::TextDisabled("Between frames %zu and %zu", (*sample.anchors)[0]+1, (*sample.anchors)[1]+1);
  else ImGui::TextDisabled("Source ID #%s", sample.source_id.c_str());
  if (sample.model_score) {
    ImGui::TextDisabled("Source score %.2f  ·  %zu supporting cameras", *sample.model_score, sample.camera_support.size());
    if (!sample.camera_support.empty() && ImGui::BeginItemTooltip()) {
      for (const auto& channel : sample.camera_support) ImGui::TextUnformatted(channel.c_str());
      ImGui::EndTooltip();
    }
  }
  if (sample.lidar_support) ImGui::TextDisabled("%zu supporting LiDAR returns", sample.lidar_support);
  if (!sample.recovery.is_null()) {
    ImGui::TextDisabled("%zu supporting scans  ·  Reprojection IoU %.2f",
                        sample.recovery.at("sweeps").get<std::size_t>(), sample.recovery.at("reprojection_iou").get<double>());
  }
  const double minimum = .01, maximum = 1e6;
  ImGui::SetNextItemWidth(-68.f);
  bool edited = ImGui::DragScalarN("Center", ImGuiDataType_Double, box.center.data(), 3, .025f, nullptr, nullptr, "%.2f");
  ImGui::SetNextItemWidth(-68.f);
  edited |= ImGui::DragScalarN("Size", ImGuiDataType_Double, box.size.data(), 3, .02f, &minimum, &maximum, "%.2f",
                               ImGuiSliderFlags_AlwaysClamp);
  ImGui::SetNextItemWidth(-68.f);
  edited |= ImGui::DragScalar("Yaw °", ImGuiDataType_Double, &box.yaw_deg, .3f, nullptr, nullptr, "%.1f");
  if (edited) {
    box.state = ReviewBox::State::Pending;
    draft = true;
    world_path.reset();
  }
  if (ImGui::Button("Accept box")) {
    if (ValidReviewBox(box)) {
      box.state = ReviewBox::State::Accepted;
      draft = true;
      world_path.reset();
      error.clear();
    } else error = "The box needs finite coordinates and positive size.";
  }
  ImGui::SameLine();
  if (ImGui::Button("Reject box")) {
    box.state = ReviewBox::State::Rejected;
    draft = true;
    world_path.reset();
  }
  if (ImGui::SmallButton(track.dataset_annotations ? "Accept annotations in track" : "Accept detections in track")) {
    for (auto& row : track.observations) {
      if (row.evidence == TrackEvidence::Observed && row.box.state == ReviewBox::State::Pending &&
          ValidReviewBox(row.box)) row.box.state = ReviewBox::State::Accepted;
    }
    draft = true;
  }
}

const char* ClipFlagLabel(const TrackClipFlag& flag)
{
  if (flag.reason == "ambiguous_identity") return "Competing pedestrian matches";
  if (flag.reason == "conflicting_track_ids") return "Different existing track IDs";
  if (flag.reason == "existing_weak_box") return "Limited LiDAR support";
  return "No linked observation";
}

void DrawClipControls(ReviewTrack& track, const TrackDraftFocus& focus)
{
  const auto& clip = *focus.clip;
  ImGui::TextDisabled("Clip · %zu proposed · %zu detected · %s", clip.proposed_frames.size(),
                      clip.measured_frames.size(), clip.appearance ? "Motion + appearance" : "Motion");
  if (!clip.flags.empty()) {
    ImGui::SameLine();
    const auto label = clip_preview ? "Frame " + std::to_string(clip.flags[*clip_preview].frame + 1) :
        std::to_string(clip.flags.size()) + (clip.flags.size() == 1 ? " flagged frame" : " flagged frames");
    ImGui::SetNextItemWidth(172.f);
    if (ImGui::BeginCombo("##ClipFlags", label.c_str())) {
      if (ImGui::Selectable("Show selected box", !clip_preview)) clip_preview.reset();
      for (std::size_t index = 0; index < clip.flags.size(); ++index) {
        const auto& flag = clip.flags[index];
        const auto text = std::to_string(flag.frame + 1) + " · " + ClipFlagLabel(flag);
        if (ImGui::Selectable(text.c_str(), index == clip_preview)) clip_preview = index;
      }
      ImGui::EndCombo();
    }
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("Accept clip boxes")) {
    const auto accepted = AcceptPedestrianClip(track, focus.id, clip);
    if (accepted) {
      draft = true;
      world_path.reset();
    }
    status = accepted ? std::to_string(accepted) + " clip boxes accepted." : "No pending clip boxes.";
  }
  ImGui::SetItemTooltip("Accept pending boxes in this clip. Flagged captures have no editable clip box.");
}
}

void OpenTrackReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& path,
                     std::optional<std::size_t> initial_frame)
{
  if (loading.valid()) return;
  review.reset();
  exported.clear();
  error.clear();
  status.clear();
  scan_points.clear();
  displayed_scan.reset();
  world_path.reset();
  show_world_path = false;
  requested_frame = initial_frame;
  requested_dataset_track.reset();
  requested_draft.reset();
  clip_preview.reset();
  switch_focus.reset();
  run_revisions.clear();
  return_to_report = nullptr;
  return_label = "Return to evaluation";
  draft = false;
  show = true;
  loading = std::async(std::launch::async, ReadTrackReview, std::move(session), path);
}

void OpenDatasetTrackObservation(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& path,
                                 std::string id, std::size_t frame, void (*back)())
{
  if (loading.valid()) throw std::runtime_error("Track review is still opening.");
  OpenTrackReview(std::move(session),path,frame);
  requested_dataset_track = std::move(id);
  return_to_report = back;
  return_label = "Return to camera";
}

void OpenRunTrackReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& tracklets,
                        const std::filesystem::path& revisions, std::optional<std::size_t> initial_frame,
                        void (*back)(), const char* back_label, std::optional<TrackDraftFocus> draft_focus)
{
  if (loading.valid()) throw std::runtime_error("Track review is still opening");
  const auto latest = LatestTrackReviewFile(revisions);
  OpenTrackReview(std::move(session), latest.empty() ? tracklets : latest, initial_frame);
  run_revisions = revisions;
  return_to_report = back;
  return_label = back_label;
  requested_draft = std::move(draft_focus);
}

void OpenTrackSwitchReview(std::shared_ptr<const PreparedSession> session, const std::filesystem::path& tracklets,
                           const std::filesystem::path& revisions, TrackSwitchFocus focus, void (*back)())
{
  OpenRunTrackReview(std::move(session), tracklets, revisions, std::nullopt, back);
  switch_focus = std::move(focus);
}

void ShowTrackReviewError(std::string message)
{
  review.reset();
  switch_focus.reset();
  requested_dataset_track.reset();
  requested_draft.reset();
  clip_preview.reset();
  run_revisions.clear();
  return_to_report = nullptr;
  exported.clear();
  status.clear();
  error = std::move(message);
  show = true;
}

bool TrackReviewBusy()
{
  return loading.valid();
}

void DrawTrackReview(const std::filesystem::path& trajectory_exports)
{
  if (loading.valid() && loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      review = loading.get();
      SelectTrack(0);
      if (!run_revisions.empty()) review->revision_root = run_revisions;
      if (requested_draft && requested_frame) {
        draft = AddCameraAssistedTracks(*review, requested_draft->tracklets) > 0;
        if (const auto& clip = requested_draft->clip; clip && !clip->linked_id.empty()) {
          const auto attached = AttachPedestrianClip(*review, requested_draft->id, *clip);
          draft |= attached == TrackClipAttachment::Attached;
          if (attached == TrackClipAttachment::Unlinked) status = "Check the existing track before joining this clip.";
        }
        const auto track = std::find_if(review->tracks.begin(), review->tracks.end(), [&](const auto& row) {
          return row.id == requested_draft->id || std::find(row.source_ids.begin(), row.source_ids.end(),
                                                          requested_draft->id) != row.source_ids.end();
        });
        if (track == review->tracks.end()) throw std::runtime_error("The 3D proposal is unavailable in this review.");
        SelectFrameInTrack(static_cast<std::size_t>(track - review->tracks.begin()), *requested_frame);
      } else if (switch_focus) {
        SelectObservation(LocateTrackSwitch(*review, *switch_focus)[0]);
      } else if (requested_dataset_track && requested_frame) {
        SelectObservation(LocateDatasetTrackObservation(*review,*requested_dataset_track,*requested_frame));
      } else if (requested_frame) {
        auto nearest = std::numeric_limits<double>::infinity();
        for (std::size_t index = 0; index < review->tracks.size(); ++index) {
          const auto& observations = review->tracks[index].observations;
          const auto at = std::lower_bound(observations.begin(), observations.end(), *requested_frame,
                                           [](const auto& row, auto frame) {return row.frame < frame;});
          if (at == observations.end() || at->frame != *requested_frame) continue;
          const auto distance = std::hypot(at->box.center[0], at->box.center[1]);
          if (distance >= nearest) continue;
          nearest = distance;
          SelectObservation({index, static_cast<std::size_t>(at - observations.begin())});
        }
      }
    } catch (const std::exception& problem) {
      if (requested_dataset_track) review.reset();
      error = problem.what();
    }
  }
  if (std::exchange(show, false)) OpenWorkspacePage(kTitle);
  if (!BeginWorkspacePage(kTitle)) return;

  if (loading.valid()) ImGui::TextUnformatted("Opening tracks…");
  if (review) {
    const auto assisted = review->source.parent_path() / kCameraAssistedTracklets;
    std::error_code assisted_error;
    if (review->source.parent_path().filename() == "auto-labels" &&
        std::filesystem::file_size(assisted, assisted_error) > 0 && !assisted_error) {
      if (ImGui::SmallButton("Add camera-assisted pedestrians")) {
        try {
          const auto frame = review->tracks[track_index].observations[point_index].frame;
          const auto count = AddCameraAssistedTracks(*review, assisted);
          if (count) {
            SelectFrameInTrack(track_index, frame);
            draft = true;
          }
          status = count ? std::to_string(count) + " pedestrian proposals added for review." : "No new pedestrian proposals.";
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::SetItemTooltip("Add pedestrian boxes supported by camera detections and LiDAR returns. Review them individually.");
    }
    if (switch_focus) {
      DrawSwitchReview();
    } else {
      DrawTrackSelector();
      DrawJoin();
    }
    auto& track = review->tracks[track_index];
    const auto* clip = requested_draft && requested_draft->clip &&
        (track.id == requested_draft->id || std::find(track.source_ids.begin(), track.source_ids.end(),
                                                    requested_draft->id) != track.source_ids.end()) ? &*requested_draft : nullptr;
    if (clip) DrawClipControls(track, *clip);
    ImGui::SetNextItemWidth(108.f);
    ImGui::InputDouble("Max gap (s)", &max_gap_s, .1, 0., "%.2f");
    ImGui::SameLine();
    if (ImGui::Button("Propose gaps")) {
      const auto selected = track.observations[point_index].frame;
      try {
        const auto added = ProposeTrackGaps(*review, track, max_gap_s);
        if (added) {
          const auto old = std::lower_bound(track.observations.begin(), track.observations.end(), selected,
              [](const auto& p, auto index){return p.frame < index;});
          point_index = static_cast<std::size_t>(old - track.observations.begin());
          frame_slider = static_cast<int>(point_index + 1);
          world_path.reset();
          draft = true;
        }
        status = added ? std::to_string(added) + " boxes proposed for review." :
          "No eligible gaps between detections with scan-time poses.";
        error.clear();
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    }
    if (ImGui::BeginTable("##TrackPanels", 2, ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Scan", ImGuiTableColumnFlags_WidthStretch, 2.f);
      ImGui::TableSetupColumn("Observations", ImGuiTableColumnFlags_WidthStretch, 1.2f);
      ImGui::TableNextColumn();
      const auto& point = track.observations[point_index];
      if (clip && clip_preview) {
        const auto& flag = clip->clip->flags.at(*clip_preview);
        DrawScan(point, flag.frame);
        ImGui::Text("Session frame %zu · %s", flag.frame + 1, ClipFlagLabel(flag));
      } else {
        DrawTrackView(track,trajectory_exports);
        const auto& current = track.observations[point_index];
        ImGui::Text("Session frame %zu · %s · %s", current.frame + 1,
                    EvidenceLabel(current.evidence, track), DecisionLabel(current.box.state));
      }
      ImGui::TableNextColumn();
      DrawObservationTable(track);
      if (!clip || !clip_preview) DrawDecision(track);
      ImGui::EndTable();
    }
    if (review->missing_boxes) ImGui::TextDisabled("%zu source rows have no 3D box geometry.", review->missing_boxes);
    ImGui::BeginDisabled(!draft);
    if (ImGui::Button("Export revision")) {
      try {
        exported = ExportTrackReview(*review);
        error.clear();
        draft = false;
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const auto frame = track.observations[point_index].frame;
    if (review->source.parent_path().filename() == "auto-labels" && review->session->frames[frame].dataset == "nuscenes") {
      ImGui::BeginDisabled(draft);
      if (ImGui::Button("Export training bundle")) {
        try {
          const auto revision = exported.empty() ? LatestTrackReviewFile(review->revision_root) : exported;
          if (revision.empty()) throw std::runtime_error("Save a revision with approved boxes before exporting.");
          OpenReviewedSceneExport(review->session, review->source.parent_path(), track.scene, revision,
                                  frame, [] { show = true; });
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::EndDisabled();
      ImGui::SameLine();
    }
  }
  const auto close = return_to_report ? (draft ? "Discard and return" : return_label) :
                                      (draft ? "Discard draft" : "Close");
  if (ImGui::Button(close)) {
    const auto back = std::exchange(return_to_report, nullptr);
    review.reset();
    scan_points.clear();
    displayed_scan.reset();
    world_path.reset();
    switch_focus.reset();
    CloseWorkspacePage();
    if (back) back();
  }
  if (!status.empty()) ImGui::TextWrapped("%s", status.c_str());
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!exported.empty()) {
    ImGui::TextWrapped("%s", exported.u8string().c_str());
    if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(exported.u8string().c_str());
  }
  EndWorkspacePage();
}
}

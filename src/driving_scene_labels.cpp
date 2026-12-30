#include "driving_scene_labels.hpp"
#include "session_review_bundle.hpp"
#include "driving_models.hpp"

#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Decision = ReviewBox::State;

const char* DecisionName(Decision value)
{
  return value == Decision::Accepted ? "Approved" : value == Decision::Rejected ? "Rejected" : "Pending";
}

fs::path ExportBundle(const TrackReview& review, const fs::path& revision)
{
  const auto& scene = review.tracks.front().scene;
  const auto labels = review.source.parent_path();
  const auto selection = FindReviewedFrames(*review.session, labels, scene, revision);
  if (selection.empty()) throw std::runtime_error("Approve a box before exporting.");
  auto output = revision.parent_path() / "training";
  if (!fs::exists(output))
    ExportReviewedScene(*review.session, labels, scene, selection, output, revision);
  return output;
}
}

SceneTrackLabels SceneTrackLabels::Load(std::shared_ptr<const PreparedSession> session, const fs::path& tracklets,
                                         std::string preferred, std::optional<TrackDraftFocus> proposal)
{
  SceneTrackLabels labels;
  const auto revisions = tracklets.parent_path() / "reviews";
  labels.revision = LatestTrackReviewFile(revisions);
  labels.review = ReadTrackReview(std::move(session), labels.revision.empty() ? tracklets : labels.revision);
  auto& review = labels.review;
  if (!fs::equivalent(review.source, tracklets)) throw std::runtime_error("The saved tracks belong to another run.");
  review.revision_root = revisions;
  if (proposal) {
    labels.dirty = AddCameraAssistedTracks(review, proposal->tracklets) > 0;
    if (const auto& clip = proposal->clip; clip && !clip->linked_id.empty()) {
      const auto link = AttachPedestrianClip(review, proposal->id, *clip);
      labels.dirty |= link == TrackClipAttachment::Attached;
      if (link == TrackClipAttachment::Unlinked) labels.status = "The existing track could not be linked.";
    }
    preferred = proposal->id;
    labels.draft = std::move(proposal);
  }
  for (const auto& track : review.tracks) {
    if (track.id == preferred) { labels.selected = track.id; break; }
    if (std::find(track.source_ids.begin(), track.source_ids.end(), preferred) != track.source_ids.end())
      labels.selected = track.id;
  }
  labels.Reindex();
  return labels;
}

void SceneTrackLabels::Reindex()
{
  frames.clear();
  accepted = 0;
  join_id.clear();
  for (std::size_t i = 0; i < review.tracks.size(); ++i) {
    const auto& track = review.tracks[i];
    if (track.dataset_annotations || track.scene != review.tracks.front().scene)
      throw std::runtime_error("Choose model candidates from a single scene.");
    for (std::size_t j = 0; j < track.observations.size(); ++j) {
      auto& point = review.tracks[i].observations[j];
      point.box.id = track.id;
      frames[point.frame].push_back({i, j});
      if (point.box.state == Decision::Accepted) ++accepted;
    }
  }
}

bool SceneTrackLabels::Matches(const PreparedSession& source, std::string_view scene) const
{
  return review.session->manifest == source.manifest && review.tracks.front().scene == scene;
}

void SceneTrackLabels::Boxes(std::size_t frame, std::vector<ReviewBox>& boxes) const
{
  const auto found = frames.find(frame);
  if (found == frames.end()) return;
  for (const auto& [i,j] : found->second) {
    const auto& box = review.tracks[i].observations[j].box;
    if (box.state != Decision::Rejected && (!selected_only || box.id == selected)) boxes.push_back(box);
  }
}

SceneLabelAction SceneTrackLabels::Draw(std::optional<std::size_t> frame)
{
  SceneLabelAction action;
  if (writing.valid() && writing.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try { output = writing.get(); status.clear(); }
    catch (const std::exception& e) { status = e.what(); }
  }
  ImGui::SeparatorText("Auto-labeling");
  const auto& profile = review.tracks.front().profile;
  const auto model = std::find_if(DrivingModels.begin(), DrivingModels.end(), [&](auto m) { return DrivingCameraModelID(m) == profile; });
  ImGui::TextWrapped("%s", model == DrivingModels.end() ? profile.c_str() : DrivingCameraModelLabel(*model));
  if (!frame) ImGui::TextWrapped("Paused on another recording · %s", review.tracks.front().scene.c_str());
  const auto found = frame ? frames.find(*frame) : frames.end();
  if (frame && found == frames.end()) {
    ImGui::TextWrapped("No candidates on this frame.");
    auto next = frames.lower_bound(*frame);
    if (next == frames.end()) next = frames.begin();
    if (ImGui::Button("Go to candidates")) action.frame = next->first;
  }
  ImGui::BeginDisabled(writing.valid());
  if (found != frames.end()) {
    const auto& rows = found->second;
    auto current = std::find_if(rows.begin(), rows.end(), [&](auto row) { return review.tracks[row.track].id == selected; });
    if (current == rows.end()) {
      current = std::min_element(rows.begin(), rows.end(), [&](auto a, auto b) {
        const auto distance = [&](auto row) {
          const auto& xyz = review.tracks[row.track].observations[row.observation].box.center;
          return std::hypot(xyz[0], xyz[1]);
        };
        return distance(a) < distance(b);
      });
      focus = true;
    }
    const auto caption = [&](const TrackReviewLocation& row) {
      const auto& box = review.tracks[row.track].observations[row.observation].box;
      return box.label + "  #" + box.id + "  ·  " + DecisionName(box.state);
    };
    ImGui::TextDisabled("%zu boxes  ·  %zu approved in total", rows.size(), accepted);
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##Candidate", caption(*current).c_str(), ImGuiComboFlags_HeightLarge)) {
      for (auto it = rows.begin(); it != rows.end(); ++it) {
        if (ImGui::Selectable(caption(*it).c_str(), it == current)) { current = it; focus = true; }
        if (it == current) ImGui::SetItemDefaultFocus();
      }
      ImGui::EndCombo();
    }
    auto& track = review.tracks[current->track];
    const auto index = current->observation;
    auto& point = track.observations[index];
    auto& box = point.box;
    if (selected != box.id) join_id.clear();
    selected = box.id;
    action.focus = std::exchange(focus, false);
    const auto pending = [&](const auto& row) {
      return review.tracks[row.track].observations[row.observation].box.state == Decision::Pending;
    };
    ImGui::BeginDisabled(std::none_of(rows.begin(), rows.end(), [&](const auto& row) {
      return row.track != current->track && pending(row);
    }));
    if (ImGui::SmallButton("Next pending")) {
      auto candidate = current;
      do {
        if (++candidate == rows.end()) candidate = rows.begin();
        const auto& target = review.tracks[candidate->track].observations[candidate->observation].box;
        if (target.state == Decision::Pending) { selected = target.id; focus = true; break; }
      } while (candidate != current);
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("Isolate", &selected_only);
    if (point.model_score) ImGui::TextDisabled("Score %.2f  ·  %s", *point.model_score, TrackEvidenceName(point.evidence));
    if (point.lidar_support) ImGui::TextDisabled("%zu LiDAR returns", point.lidar_support);
    if (track.observations.size() > 1) {
      ImGui::SeparatorText("Track");
      const auto jump = [&](std::size_t to) {
        action.frame = track.observations.at(to).frame;
        action.focus = true;
      };
      ImGui::BeginDisabled(!index);
      if (ImGui::SmallButton("Previous")) jump(index - 1);
      ImGui::EndDisabled();
      ImGui::SameLine();
      ImGui::Text("%zu / %zu", index + 1, track.observations.size());
      ImGui::SameLine();
      ImGui::BeginDisabled(index + 1 == track.observations.size());
      if (ImGui::SmallButton("Next")) jump(index + 1);
      ImGui::EndDisabled();
      const auto change = NextCameraHandoff(track, index);
      if (change && ImGui::SmallButton("Next camera change")) jump(*change);
      if (change) ImGui::SetItemTooltip("Next observation of this ID supported by a different set of cameras.");
      if (draft && draft->clip && (draft->id == track.id ||
          std::find(track.source_ids.begin(), track.source_ids.end(), draft->id) != track.source_ids.end())) {
        if (ImGui::Button("Approve clip boxes")) {
          const auto count = AcceptPedestrianClip(track, draft->id, *draft->clip);
          accepted += count;
          dirty |= count > 0;
          status = std::to_string(count) + " pending boxes approved.";
        }
        for (const auto& flag : draft->clip->flags)
          if (flag.frame == point.frame) ImGui::TextWrapped("%s", flag.reason.c_str());
      }
    }
    for (const auto& camera : point.camera_support) {
      if (ImGui::SmallButton(camera.c_str())) { action.camera = camera; action.focus = false; }
      ImGui::SetItemTooltip("Inspect this supporting camera on the current frame.");
    }
    const auto decide = [&](Decision value) {
      if (box.state == Decision::Accepted) --accepted;
      box.state = value;
      if (value == Decision::Accepted) ++accepted;
      dirty = true;
      output.clear();
      discard = false;
    };
    if (ImGui::TreeNode("Adjust 3D box")) {
      ImGui::PushItemWidth(-55.f);
      const double low = .01, high = 100.;
      bool edited = ImGui::DragScalarN("Center", ImGuiDataType_Double, box.center.data(), 3, .025f, nullptr, nullptr, "%.2f");
      edited |= ImGui::DragScalarN("Size", ImGuiDataType_Double, box.size.data(), 3, .02f, &low, &high, "%.2f", ImGuiSliderFlags_AlwaysClamp);
      edited |= ImGui::DragScalar("Yaw °", ImGuiDataType_Double, &box.yaw_deg, .3f, nullptr, nullptr, "%.1f");
      ImGui::PopItemWidth();
      if (edited) decide(Decision::Pending);
      ImGui::TreePop();
    }
    ImGui::BeginDisabled(!ValidReviewBox(box) || box.state == Decision::Accepted);
    if (ImGui::Button("Approve")) decide(Decision::Accepted);
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button(box.state == Decision::Rejected ? "Restore" : "Reject"))
      decide(box.state == Decision::Rejected ? Decision::Pending : Decision::Rejected);
    if (review.source.parent_path().filename() == "auto-labels" && ImGui::TreeNode("Track tools")) {
      const auto assisted = review.source.parent_path() / kCameraAssistedTracklets;
      std::error_code error;
      const bool has_assisted = fs::file_size(assisted, error) > 0 && !error;
      const bool add = has_assisted && ImGui::Button("Add pedestrian proposals");
      if (has_assisted) ImGui::SetItemTooltip("Include camera-backed proposals with at least three LiDAR returns.");
      ImGui::SetNextItemWidth(-1.f);
      ImGui::InputDouble("##MaxGap", &max_gap_s, .1, 0., "Max gap %.1f s");
      ImGui::BeginDisabled(!std::isfinite(max_gap_s) || max_gap_s <= 0. || max_gap_s > 10.);
      const bool propose = ImGui::Button("Propose gaps");
      ImGui::EndDisabled();
      ImGui::SetItemTooltip("Offline labels only. Interpolate between two measured poses. Proposals require approval.");
      ImGui::SetNextItemWidth(-1.f);
      if (ImGui::BeginCombo("##Join", join_id.empty() ? "Join another ID…" : join_id.c_str())) {
        for (const auto& other : review.tracks)
          if (CanJoinTracks(track, other) && ImGui::Selectable(other.id.c_str(), join_id == other.id)) join_id = other.id;
        ImGui::EndCombo();
      }
      const bool join = !join_id.empty() && ImGui::Button(("Merge into #" + selected).c_str());
      ImGui::TreePop();
      if (add || propose || join) {
        try {
          std::size_t count{};
          if (add) count = AddCameraAssistedTracks(review, assisted);
          else if (propose) count = ProposeTrackGaps(review, track, max_gap_s);
          else {
            const auto other = std::find_if(review.tracks.begin(), review.tracks.end(), [&](const auto& t) { return t.id == join_id; });
            if (other == review.tracks.end()) throw std::runtime_error("Select a valid track.");
            JoinTracks(review, current->track, static_cast<std::size_t>(other - review.tracks.begin()));
            count = 1;
          }
          status = join ? "Tracks joined." : std::to_string(count) + " candidates added.";
          if (count) { dirty = true; output.clear(); Reindex(); }
        } catch (const std::exception& e) { status = e.what(); }
      }
    }
  }
  ImGui::Separator();
  ImGui::BeginDisabled(!dirty);
  if (ImGui::Button("Save revision")) {
    try {
      revision = ExportTrackReview(review);
      dirty = discard = false;
      status.clear();
    } catch (const std::exception& e) { status = e.what(); }
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("Close")) {
    if (dirty) discard = true;
    else action.close = true;
  }
  if (discard) {
    if (ImGui::SmallButton("Discard unsaved edits")) action.close = true;
    ImGui::SameLine();
    if (ImGui::SmallButton("Keep")) discard = false;
  }
  if (!dirty && !revision.empty()) {
    ImGui::TextDisabled("Saved %s", revision.parent_path().filename().u8string().c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy path")) ImGui::SetClipboardText(revision.u8string().c_str());
    if (accepted && ImGui::Button("Export approved")) {
      writing = std::async(std::launch::async, ExportApprovedTrackLabels, revision);
    }
    if (accepted && !writing.valid() && review.source.parent_path().filename() == "auto-labels" &&
        review.session->frames.at(frames.begin()->first).dataset == "nuscenes") {
      if (ImGui::Button("Export training bundle"))
        writing = std::async(std::launch::async, ExportBundle, std::cref(review), revision);
    }
  }
  ImGui::EndDisabled();
  if (writing.valid()) ImGui::TextDisabled("Exporting…");
  if (!output.empty()) {
    ImGui::TextDisabled("Exported");
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(output.u8string().c_str());
  }
  if (!status.empty()) ImGui::TextWrapped("%s", status.c_str());
  return action;
}
}

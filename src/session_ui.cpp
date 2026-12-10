#include "perception/lidar_session.hpp"
#include "perception/loop_review.hpp"
#include "perception/mapping_review.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

#include <algorithm>
#include <chrono>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
std::optional<PreparedSession> active_session;
std::size_t active_frame{};
std::filesystem::path active_review_root;
bool active_lidar_scene{};
std::vector<std::size_t> active_scene_indices;
std::optional<LidarSessionSource> next_lidar_scene;
lidar_viewer::FileDialog picker;
enum class PickInput {Session, Labels, MappingReport, LoopReport};
PickInput pick_input{};
std::future<PreparedSession> loading;
std::optional<PreparedSession> pending_session;
std::filesystem::path pending_review_root;
int selected_frame = 1;
bool show_dialog{};
std::string error;
std::optional<MappingReview> mapping_review;
std::string mapping_error;
bool show_mapping_review{};

void CheckFrame(const PreparedSession& session, std::size_t index, const std::filesystem::path& review_root)
{
  if (index >= session.frames.size() || session.frames.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Session frame is outside the frame list");
  }
  if (!review_root.empty() && !std::filesystem::is_directory(review_root)) {
    throw std::runtime_error("The candidate labels folder could not be opened");
  }
  SessionInput(session.frames[index], Workspace::Vision, review_root);
  SessionInput(session.frames[index], Workspace::Lidar);
}

LidarSessionSource PrepareScene(const PreparedSession& session, std::size_t index,
                               std::vector<std::size_t>& indices)
{
  const auto& scene = session.frames.at(index).scene;
  std::vector<const SessionFrame*> frames;
  std::vector<std::size_t> scene_indices;
  LidarSessionSource source;
  for (std::size_t item = 0; item < session.frames.size(); ++item) {
    if (session.frames[item].scene != scene) continue;
    if (item == index) source.selected = frames.size();
    frames.push_back(&session.frames[item]);
    scene_indices.push_back(item);
  }
  if (frames.size() < 2) throw std::runtime_error("The selected scene needs at least two LiDAR scans");
  source.frames = MakeLidarFrames(frames, 0, frames.size());
  source.manifest = session.manifest;
  source.name = scene;
  std::vector<std::int64_t> intervals;
  intervals.reserve(frames.size() - 1);
  for (std::size_t item = 1; item < frames.size(); ++item) {
    intervals.push_back(*frames[item]->timestamp_ns - *frames[item - 1]->timestamp_ns);
  }
  const auto median = intervals.begin() + intervals.size() / 2;
  std::nth_element(intervals.begin(), median, intervals.end());
  source.frames_per_second = 1e9 / static_cast<double>(*median);
  indices = std::move(scene_indices);
  return source;
}

void PollFilePicker()
{
  try {
    if (auto picked = picker.Poll()) {
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (!picked->path.empty()) {
        if (pick_input == PickInput::LoopReport) {
          OpenLoopReview(picked->path);
          return;
        }
        if (pick_input == PickInput::MappingReport) {
          mapping_review = ReadMappingReview(picked->path, *active_session);
          show_mapping_review = true;
          return;
        }
        if (pick_input == PickInput::Labels) {
          pending_review_root = std::filesystem::absolute(picked->path);
          selected_frame = static_cast<int>(active_frame + 1);
        } else {
          pending_review_root.clear();
          loading = std::async(std::launch::async, ReadPreparedSession, std::move(picked->path));
        }
        show_dialog = true;
      }
    }
    if (loading.valid() && loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      auto new_session = loading.get();
      if (new_session.frames.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("The frame list is too large");
      }
      pending_session = std::move(new_session);
      selected_frame = 1;
    }
  } catch (const std::exception& problem) {
    if (pick_input == PickInput::LoopReport) {
      ShowLoopReviewError(problem.what());
      return;
    }
    if (pick_input == PickInput::MappingReport) {
      mapping_error = problem.what();
      show_mapping_review = true;
      return;
    }
    error = problem.what();
    selected_frame = active_session ? static_cast<int>(active_frame + 1) : 1;
    show_dialog = true;
  }
}

std::optional<Workspace> DrawMappingReview(bool busy)
{
  if (std::exchange(show_mapping_review, false)) ImGui::OpenPopup("Odometry results");
  if (!ImGui::BeginPopupModal("Odometry results", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return std::nullopt;
  std::optional<Workspace> target;
  if (mapping_review && active_session) {
    ImGui::Text("%s  |  %zu matched scans", mapping_review->scene.c_str(), mapping_review->common_frames);
    if (ImGui::BeginTabBar("Odometry methods")) {
      for (const auto& method : mapping_review->methods) {
        if (!ImGui::BeginTabItem(method.name.c_str())) continue;
        ImGui::Text("Position RMSE  %.3f m", method.rmse_m);
        if (ImGui::BeginTable("Frames", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH, {520, 0})) {
          ImGui::TableSetupColumn("Session frame");
          ImGui::TableSetupColumn("Position error");
          ImGui::TableSetupColumn("Overlap");
          ImGui::TableSetupColumn("Open");
          ImGui::TableHeadersRow();
          for (const auto& row : method.frames) {
            ImGui::PushID(static_cast<int>(row.index));
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Text("%zu", row.index + 1);
            ImGui::TableNextColumn();
            ImGui::Text("%.3f m", row.position_error_m);
            ImGui::TableNextColumn();
            if (row.overlap) ImGui::Text("%.1f%%", 100 * *row.overlap);
            else ImGui::TextDisabled("—");
            ImGui::TableNextColumn();
            ImGui::BeginDisabled(busy);
            const bool scan = ImGui::SmallButton("LiDAR");
            ImGui::SameLine();
            const bool camera = ImGui::SmallButton("Camera");
            ImGui::EndDisabled();
            if (scan || camera) {
              try {
                CheckFrame(*active_session, row.index, active_review_root);
                if (scan && active_lidar_scene) {
                  next_lidar_scene = PrepareScene(*active_session, row.index, active_scene_indices);
                }
                active_frame = row.index;
                target = scan ? Workspace::Lidar : Workspace::Vision;
                ImGui::CloseCurrentPopup();
              } catch (const std::exception& problem) {
                mapping_error = problem.what();
              }
            }
            ImGui::PopID();
          }
          ImGui::EndTable();
        }
        ImGui::EndTabItem();
      }
      ImGui::EndTabBar();
    }
  }
  if (!mapping_error.empty()) ImGui::TextWrapped("%s", mapping_error.c_str());
  if (ImGui::Button("Close")) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
  return target;
}
}

void SetPreparedSession(PreparedSession session, std::size_t frame, std::filesystem::path review_root, bool open_scene)
{
  CheckFrame(session, frame, review_root);
  if (open_scene) next_lidar_scene = PrepareScene(session, frame, active_scene_indices);
  active_session = std::move(session);
  active_frame = frame;
  active_review_root = std::move(review_root);
  active_lidar_scene = open_scene;
}

std::optional<LidarSessionSource> PreparedLidarScene()
{
  if (!active_session || !active_lidar_scene) return std::nullopt;
  if (next_lidar_scene) return std::exchange(next_lidar_scene, std::nullopt);
  return PrepareScene(*active_session, active_frame, active_scene_indices);
}

std::optional<std::string> PreparedLidarProfile()
{
  if (active_session && active_session->frames[active_frame].dataset == "kitti-raw") return "kitti";
  return std::nullopt;
}

void SyncPreparedLidarFrame(const FrameHandle& frame, std::size_t index)
{
  if (!active_session || !active_lidar_scene || index >= active_scene_indices.size()) return;
  const auto session_index = active_scene_indices[index];
  const auto& selected = active_session->frames[session_index];
  if (frame.scan_timestamp_ns == selected.timestamp_ns && frame.path == selected.scan && frame.label == selected.token) {
    active_frame = session_index;
  }
}

std::vector<std::string> WorkspaceSessionInput(Workspace workspace)
{
  if (!active_session) return {};
  return SessionInput(active_session->frames.at(active_frame), workspace, active_review_root);
}

void DrawSessionMenu(bool busy)
{
  const bool available = !busy && !picker.Active() && !loading.valid();
  if (ImGui::MenuItem("Open prepared session…", nullptr, false, available)) {
    try {
      error.clear();
      pending_session.reset();
      pending_review_root = active_review_root;
      pick_input = PickInput::Session;
      picker.OpenFile(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
    } catch (const std::exception& problem) {
      error = problem.what();
      selected_frame = active_session ? static_cast<int>(active_frame + 1) : 1;
      show_dialog = true;
    }
  }
  if (ImGui::MenuItem("Open loop review…", nullptr, false, available)) {
    pick_input = PickInput::LoopReport;
    try {
      picker.OpenFile(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
    } catch (const std::exception& problem) {
      ShowLoopReviewError(problem.what());
    }
  }
  if (!active_session) return;
  if (ImGui::MenuItem("Choose session frame…", nullptr, false, available)) {
    pending_session.reset();
    pending_review_root = active_review_root;
    selected_frame = static_cast<int>(active_frame + 1);
    error.clear();
    show_dialog = true;
  }
  if (ImGui::MenuItem("Open candidate labels folder…", nullptr, false, available)) {
    try {
      error.clear();
      pending_session.reset();
      pending_review_root = active_review_root;
      pick_input = PickInput::Labels;
      picker.OpenDirectory(active_review_root.empty() ? active_session->manifest.parent_path() : active_review_root);
    } catch (const std::exception& problem) {
      error = problem.what();
      selected_frame = static_cast<int>(active_frame + 1);
      show_dialog = true;
    }
  }
  if (!active_review_root.empty() && ImGui::MenuItem("Close candidate labels", nullptr, false, available)) {
    pending_review_root.clear();
    pending_session.reset();
    selected_frame = static_cast<int>(active_frame + 1);
    error.clear();
    show_dialog = true;
  }
  if (ImGui::MenuItem("Open odometry report…", nullptr, false, available)) {
    mapping_error.clear();
    mapping_review.reset();
    pick_input = PickInput::MappingReport;
    try {
      picker.OpenFile(active_session->manifest.parent_path());
    } catch (const std::exception& problem) {
      mapping_error = problem.what();
      show_mapping_review = true;
    }
  }
  if (ImGui::MenuItem("Detach session", nullptr, false, available)) {
    active_session.reset();
    active_review_root.clear();
    active_lidar_scene = false;
    active_scene_indices.clear();
    next_lidar_scene.reset();
  }
}

std::optional<Workspace> DrawSessionDialog(Workspace current, bool busy)
{
  PollFilePicker();
  DrawLoopReview();
  if (const auto target = DrawMappingReview(busy)) return target;
  if (std::exchange(show_dialog, false)) ImGui::OpenPopup("Prepared session");
  if (!ImGui::BeginPopupModal("Prepared session", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return std::nullopt;

  std::optional<Workspace> open_workspace;
  if (loading.valid()) ImGui::TextUnformatted("Opening frame list…");
  const auto* session = pending_session ? &*pending_session : active_session ? &*active_session : nullptr;
  if (session && !loading.valid()) {
    ImGui::SetNextItemWidth(300.f);
    if (ImGui::SliderInt("Frame", &selected_frame, 1, static_cast<int>(session->frames.size()))) error.clear();
    const auto index = static_cast<std::size_t>(selected_frame - 1);
    ImGui::TextUnformatted(session->frames.at(index).scene.c_str());
    if (!pending_review_root.empty()) ImGui::Text("Candidate labels: %s", pending_review_root.filename().u8string().c_str());
    ImGui::TextDisabled("Save any edits before opening a different frame.");
    ImGui::BeginDisabled(busy);
    const bool open_frame = ImGui::Button("Open frame");
    ImGui::SameLine();
    const bool open_scene = ImGui::Button("Open LiDAR scene");
    if (open_frame || open_scene) {
      try {
        CheckFrame(*session, index, pending_review_root);
        if (open_scene) next_lidar_scene = PrepareScene(*session, index, active_scene_indices);
        else next_lidar_scene.reset();
        if (pending_session) active_session = std::move(pending_session);
        pending_session.reset();
        active_frame = index;
        active_review_root = pending_review_root;
        active_lidar_scene = open_scene;
        open_workspace = open_scene ? Workspace::Lidar : current;
        ImGui::CloseCurrentPopup();
      } catch (const std::exception& problem) {
        error = problem.what();
      }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
  }
  ImGui::BeginDisabled(loading.valid());
  if (ImGui::Button("Close")) {
    error.clear();
    pending_session.reset();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::EndPopup();
  return open_workspace;
}
}

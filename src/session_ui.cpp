#include "perception/session.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>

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
lidar_viewer::FileDialog picker;
bool picking_labels{};
std::future<PreparedSession> loading;
std::optional<PreparedSession> pending_session;
std::filesystem::path pending_review_root;
int selected_frame = 1;
bool show_dialog{};
std::string error;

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

void PollFilePicker()
{
  try {
    if (auto picked = picker.Poll()) {
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (!picked->path.empty()) {
        if (picking_labels) {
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
    error = problem.what();
    selected_frame = active_session ? static_cast<int>(active_frame + 1) : 1;
    show_dialog = true;
  }
}
}

void SetPreparedSession(PreparedSession session, std::size_t frame, std::filesystem::path review_root)
{
  CheckFrame(session, frame, review_root);
  active_session = std::move(session);
  active_frame = frame;
  active_review_root = std::move(review_root);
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
      picking_labels = false;
      picker.OpenFile(active_session ? active_session->manifest.parent_path() : std::filesystem::current_path());
    } catch (const std::exception& problem) {
      error = problem.what();
      selected_frame = active_session ? static_cast<int>(active_frame + 1) : 1;
      show_dialog = true;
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
      picking_labels = true;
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
  if (ImGui::MenuItem("Detach session", nullptr, false, available)) {
    active_session.reset();
    active_review_root.clear();
  }
}

bool DrawSessionDialog(bool busy)
{
  PollFilePicker();
  if (std::exchange(show_dialog, false)) ImGui::OpenPopup("Prepared session");
  if (!ImGui::BeginPopupModal("Prepared session", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return false;

  bool open_frame = false;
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
    if (ImGui::Button("Open frame")) {
      try {
        CheckFrame(*session, index, pending_review_root);
        if (pending_session) active_session = std::move(pending_session);
        pending_session.reset();
        active_frame = index;
        active_review_root = pending_review_root;
        open_frame = true;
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
  return open_frame;
}
}

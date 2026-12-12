#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct GLFWwindow;
struct ImGuiStyle;

namespace perception {
enum class Workspace { Vision, Lidar };
enum class SessionReview { Labels, DatasetTracks, SceneDetection };
struct PreparedSession;
struct PreparedVisionScene {
  std::string token;
  std::int64_t timestamp_ns;
  std::string timestamp_domain;
  std::string coordinates;
};
GLFWwindow* CreateWindow(int width, int height);
void ReleaseGraphics();
void ReleaseWorkspaceImages();
void ApplyWorkspaceControlStyle(ImGuiStyle& style, Workspace workspace);
bool PrimaryAction(const char* label, float width = 0.f, float height = 0.f);
void SameLineIfFits(const char* next_label);
bool CanOpenPreparedRecording();
bool OpenPreparedRecordingPicker();
bool DrawPreparedSessionOpenButton(bool busy);
void DrawWorkspaceSwitch(Workspace current, bool busy);
bool WorkspaceSwitchPending(Workspace workspace);
std::optional<Workspace> TakeNextWorkspace();
void OpenLidarExamples();
bool TakeLidarExamplesRequest();
void OpenIndustrialWorkspace();
void SetPreparedSession(PreparedSession session, std::size_t frame, Workspace workspace,
                        std::filesystem::path review_root = {}, bool open_scene = false);
void OpenPreparedSessionReview(SessionReview review);
std::vector<std::string> WorkspaceSessionInput(Workspace workspace);
std::string PreparedVisionRecording(const std::filesystem::path& input);
void DrawPreparedVisionRecordingReview(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene, bool busy, float height);
std::vector<std::array<float, 3>> PreparedVisionLidarPoints(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene);
}

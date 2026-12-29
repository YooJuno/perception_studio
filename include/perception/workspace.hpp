#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct GLFWwindow;
struct ImGuiStyle;

namespace perception {
enum class Workspace { Vision, Lidar };
enum class StudioView { Camera, CameraMapping, Models, Examples, PointClouds, Mapping, Samples, Training };
enum class SessionReview { Labels, DatasetTracks, SceneDetection, CameraLidar, Revisits };
struct PreparedSession;
struct PreparedVisionInput {
  std::string name;
  std::size_t frame_number, frame_count;
};
struct PreparedVisionScene {
  std::string token;
  std::int64_t timestamp_ns;
  std::string timestamp_domain;
  std::string coordinates;
};
struct PreparedVisionFrameRequest {
  std::uint64_t id;
  std::filesystem::path image;
  std::filesystem::path scene;
  std::optional<PreparedVisionScene> label_identity;
};
GLFWwindow* CreateWindow(int width, int height);
void FinishStudioWindow();
void RunWorkspaceFrames(Workspace workspace, const std::function<void()>& bind_input,
                        const std::function<void()>& draw_frame);
void OpenStudioView(StudioView view);
std::optional<StudioView> TakeStudioViewRequest(Workspace workspace);
bool TakeStudioSessionRequest(Workspace workspace);
void DrawStudioNavigation(StudioView view);
void ApplyWorkspaceControlStyle(ImGuiStyle& style, Workspace workspace);
bool PrimaryAction(const char* label, float width = 0.f, float height = 0.f);
void SameLineIfFits(const char* next_label);
bool CanOpenPreparedRecording();
bool OpenPreparedRecordingPicker();
bool DrawPreparedSessionOpenButton(bool busy);
bool TryOpenStaticResult(const std::filesystem::path& source);
void OpenWorkspacePage(std::string_view name);
void OpenWorkspacePage(std::string_view name, Workspace owner);
void CloseWorkspacePage();
void ReturnToNativeWorkspace();
bool WorkspacePageActive();
bool WorkspacePageActive(std::string_view name);
bool BeginWorkspacePage(std::string_view name);
void EndWorkspacePage();
bool DrawWorkspacePage(Workspace current, bool busy);
void DrawWorkspacePageFallback();
bool DrawLidarWorkspacePage(float header_bottom, bool busy, const std::function<void()>& draw_native_page);
void OpenDrivingLibrary();
void OpenLidarExamples();
bool TakeLidarExamplesRequest();
void OpenIndustrialWorkspace();
void SetPreparedSession(PreparedSession session, std::size_t frame, Workspace workspace,
                        std::filesystem::path review_root = {}, bool open_scene = false);
void SelectSessionToolContext(std::shared_ptr<const PreparedSession> session, std::size_t frame, std::string_view camera);
void OpenPreparedSessionReview(SessionReview review);
void OpenPreparedRoadLabels(const std::filesystem::path& report);
void OpenPreparedTrackCoverage(const std::filesystem::path& run);
std::vector<std::string> WorkspaceSessionInput(Workspace workspace);
bool PreparedVisionFrameRequestPending();
std::optional<PreparedVisionFrameRequest> TakePreparedVisionFrameRequest();
bool CompletePreparedVisionFrameRequest(std::uint64_t id, bool accepted);
void CancelPreparedVisionFrameRequest();
std::optional<PreparedVisionInput> PreparedVisionRecording(const std::filesystem::path& input);
bool IsPreparedVisionSceneInput(const std::filesystem::path& input, const std::filesystem::path& scene);
bool DrawPreparedVisionRecordingReview(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene, bool busy, float height);
std::vector<std::array<float, 3>> PreparedVisionLidarPoints(const std::filesystem::path& input,
    const std::optional<PreparedVisionScene>& scene);
}

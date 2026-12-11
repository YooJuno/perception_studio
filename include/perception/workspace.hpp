#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

struct GLFWwindow;

namespace perception {
enum class Workspace { Vision, Lidar };
enum class SessionReview { Labels, DatasetTracks, SceneDetection };
struct PreparedSession;
GLFWwindow* CreateWindow(int width, int height);
void ReleaseGraphics();
void ReleaseWorkspaceImages();
void DrawWorkspaceSwitch(Workspace current, bool busy);
std::optional<Workspace> TakeNextWorkspace();
void SetPreparedSession(PreparedSession session, std::size_t frame, Workspace workspace,
                        std::filesystem::path review_root = {}, bool open_scene = false);
void OpenPreparedSessionReview(SessionReview review);
std::vector<std::string> WorkspaceSessionInput(Workspace workspace);
}

#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

struct GLFWwindow;
struct ImGuiStyle;

namespace perception {
enum class Workspace { Vision, Lidar };
enum class SessionReview { Labels, DatasetTracks, SceneDetection };
struct PreparedSession;
GLFWwindow* CreateWindow(int width, int height);
void ReleaseGraphics();
void ReleaseWorkspaceImages();
void ApplyWorkspaceControlStyle(ImGuiStyle& style, Workspace workspace);
bool PrimaryAction(const char* label, float width = 0.f, float height = 0.f);
void SameLineIfFits(const char* next_label);
bool DrawPreparedSessionOpenButton(bool busy);
void DrawWorkspaceSwitch(Workspace current, bool busy);
bool WorkspaceSwitchPending(Workspace workspace);
std::optional<Workspace> TakeNextWorkspace();
void SetPreparedSession(PreparedSession session, std::size_t frame, Workspace workspace,
                        std::filesystem::path review_root = {}, bool open_scene = false);
void OpenPreparedSessionReview(SessionReview review);
std::vector<std::string> WorkspaceSessionInput(Workspace workspace);
}

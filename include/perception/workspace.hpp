#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

struct GLFWwindow;

namespace perception {
enum class Workspace { Vision, Lidar };
struct PreparedSession;
GLFWwindow* CreateWindow(int width, int height);
void ReleaseGraphics();
void DrawWorkspaceSwitch(Workspace current, bool busy);
std::optional<Workspace> TakeNextWorkspace();
void SetPreparedSession(PreparedSession session, std::size_t frame, std::filesystem::path review_root = {},
                        bool open_scene = false);
std::vector<std::string> WorkspaceSessionInput(Workspace workspace);
}

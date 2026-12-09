#pragma once

#include <optional>

struct GLFWwindow;

namespace perception {
enum class Workspace { Vision, Lidar };
GLFWwindow* CreateWindow(int width, int height);
void ReleaseGraphics();
void DrawWorkspaceSwitch(Workspace current, bool busy);
std::optional<Workspace> TakeNextWorkspace();
}

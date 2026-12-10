#include "perception/workspace.hpp"
#include "perception/session.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <utility>

namespace perception {
namespace {
struct WindowPosition { int x, y, width, height; bool maximized; };

std::optional<WindowPosition> last_window;
std::optional<Workspace> next_workspace;

void SwitchTo(Workspace workspace)
{
  auto* window = glfwGetCurrentContext();
  WindowPosition position{};
  glfwGetWindowPos(window, &position.x, &position.y);
  glfwGetWindowSize(window, &position.width, &position.height);
  position.maximized = glfwGetWindowAttrib(window, GLFW_MAXIMIZED) == GLFW_TRUE;
  last_window = position;
  next_workspace = workspace;
  glfwSetWindowShouldClose(window, GLFW_TRUE);
}
}

GLFWwindow* CreateWindow(int width, int height)
{
  if (last_window) {
    width = last_window->width;
    height = last_window->height;
  }
  auto* window = glfwCreateWindow(width, height, "Perception Studio", nullptr, nullptr);
  if (window && last_window) {
    glfwSetWindowPos(window, last_window->x, last_window->y);
    if (last_window->maximized) glfwMaximizeWindow(window);
    glfwFocusWindow(window);
  }
  return window;
}

void ReleaseGraphics()
{
  if (next_workspace) glfwDefaultWindowHints();
  else glfwTerminate();
}

void DrawWorkspaceSwitch(Workspace current, bool busy)
{
  const bool vision = current == Workspace::Vision;
  const auto next = vision ? Workspace::Lidar : Workspace::Vision;
  const char* next_name = vision ? "LiDAR" : "Vision";
  ImGui::BeginDisabled(busy);
  if (ImGui::Button(vision ? "Vision##Workspace" : "LiDAR##Workspace"))
    ImGui::OpenPopup("##PerceptionWorkspaceMenu");
  ImGui::EndDisabled();
  if (busy && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip("Finish the active operation before switching workspaces.");
  if (!busy && ImGui::IsItemHovered())
    ImGui::SetTooltip("Switch workspace (Ctrl+Shift+K)");

  const auto& io = ImGui::GetIO();
  bool confirm = !busy && !io.WantTextInput && io.KeyCtrl && io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_K, false);
  if (ImGui::BeginPopup("##PerceptionWorkspaceMenu")) {
    ImGui::MenuItem(vision ? "Vision" : "LiDAR", nullptr, true, false);
    confirm |= ImGui::MenuItem(next_name, nullptr, false, !busy);
    ImGui::Separator();
    DrawSessionMenu(busy);
    ImGui::EndPopup();
  }
  if (const auto session_workspace = DrawSessionDialog(current, busy)) SwitchTo(*session_workspace);
  if (confirm) ImGui::OpenPopup("Switch workspace");
  if (ImGui::BeginPopupModal("Switch workspace", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::Text("Open the %s workspace?", next_name);
    ImGui::TextDisabled("Save results you want to keep before switching.");
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Open")) {
      SwitchTo(next);
      ImGui::CloseCurrentPopup();
    }
    ImGui::SetItemDefaultFocus();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
  }
}

std::optional<Workspace> TakeNextWorkspace()
{
  return std::exchange(next_workspace, std::nullopt);
}
}

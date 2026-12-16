#include "perception/workspace.hpp"
#include "perception/industrial.hpp"
#include "perception/session.hpp"
#include "camera_lidar_preview.hpp"
#include "navsim_review_ui.hpp"
#include "surround_tracking_ui.hpp"
#include "occtrack360_ui.hpp"
#include "waymax_review_ui.hpp"
#include "stride_review_ui.hpp"
#include "drivema_review_ui.hpp"
#include "grasp_review_ui.hpp"
#include "gap_review_ui.hpp"
#include "vehicle_camera_ui.hpp"
#include "occupancy_review_ui.hpp"
#include "occupancy_forecast_ui.hpp"
#include "vector_map_review_ui.hpp"
#include "session_labels.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <exception>
#include <utility>

namespace perception {
namespace {
struct WindowPosition { int x, y, width, height; bool maximized; };

std::optional<WindowPosition> last_window;
std::optional<Workspace> next_workspace;
bool open_lidar_examples{};
std::string switch_error;

ImVec4 Color(std::uint32_t rgb)
{
  return {static_cast<float>((rgb >> 16) & 255) / 255.f, static_cast<float>((rgb >> 8) & 255) / 255.f,
          static_cast<float>(rgb & 255) / 255.f, 1.f};
}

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

void ApplyWorkspaceControlStyle(ImGuiStyle& style, Workspace workspace)
{
  const auto& background = style.Colors[ImGuiCol_WindowBg];
  const bool light = .2126f * background.x + .7152f * background.y + .0722f * background.z > .55f;
  if (workspace == Workspace::Vision) {
    style.FramePadding.x = std::max(11.f, style.FramePadding.x);
    style.FramePadding.y = std::max(8.f, style.FramePadding.y);
    style.ItemInnerSpacing.x = std::max(6.f, style.ItemInnerSpacing.x);
  }
  style.FrameBorderSize = 1.f;
  style.DisabledAlpha = .62f;
  auto* colors = style.Colors;
  colors[ImGuiCol_Text] = Color(light ? 0x172635 : 0xEFF5FB);
  colors[ImGuiCol_TextDisabled] = Color(light ? 0x546779 : 0xA7B8CA);
  colors[ImGuiCol_PopupBg] = Color(light ? 0xF2F6F9 : 0x192633);
  colors[ImGuiCol_Border] = Color(light ? 0x8298AA : 0x56718A);
  colors[ImGuiCol_Button] = Color(light ? 0xDCE8F1 : 0x2B3F52);
  colors[ImGuiCol_ButtonHovered] = Color(light ? 0xC6DDEA : 0x3B5870);
  colors[ImGuiCol_ButtonActive] = Color(light ? 0xA9CCDE : 0x225B78);
  colors[ImGuiCol_FrameBg] = Color(light ? 0xEDF3F7 : 0x1D2F40);
  colors[ImGuiCol_FrameBgHovered] = Color(light ? 0xDDEBF2 : 0x304B62);
  colors[ImGuiCol_FrameBgActive] = Color(light ? 0xCFDFEB : 0x35536C);
  colors[ImGuiCol_Header] = Color(light ? 0xCFDFEB : 0x2F4B61);
  colors[ImGuiCol_HeaderHovered] = Color(light ? 0xBBD8E8 : 0x3B5D77);
  colors[ImGuiCol_HeaderActive] = Color(light ? 0xA7CFDF : 0x275B76);
  colors[ImGuiCol_CheckMark] = Color(light ? 0x146281 : 0x65CCE8);
  colors[ImGuiCol_SliderGrab] = colors[ImGuiCol_CheckMark];
  colors[ImGuiCol_SliderGrabActive] = Color(light ? 0x0C4A65 : 0x9DE9FB);
  colors[ImGuiCol_NavHighlight] = Color(light ? 0x135876 : 0x8DE5FA);
  colors[ImGuiCol_PlotHistogram] = Color(light ? 0x91CEDD : 0x176A86);
}

bool PrimaryAction(const char* label, float width, float height)
{
  ImGui::PushStyleColor(ImGuiCol_Button, Color(0x0B607D));
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, Color(0x156E8D));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, Color(0x084B65));
  ImGui::PushStyleColor(ImGuiCol_Text, Color(0xFFFFFF));
  const bool pressed = ImGui::Button(label, {width, std::max({ImGui::GetFrameHeight(), height, 28.f})});
  ImGui::PopStyleColor(4);
  return pressed;
}

void SameLineIfFits(const char* next_label)
{
  const auto& style = ImGui::GetStyle();
  const auto width = ImGui::CalcTextSize(next_label, nullptr, true).x + 2.f * style.FramePadding.x;
  const auto right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + width <= right) ImGui::SameLine();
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

void ReleaseWorkspaceImages()
{
  industrial::WaitForIndustrialTasks();
  industrial::ReleaseStudyPreview();
  industrial::ReleaseMaskPreview();
  ReleaseLabelReviewImages();
  ReleaseCameraLidarPreviewImages();
  CancelPreparedVisionFrameRequest();
  ReleaseNavsimReviewImages();
  ReleaseSurroundTracking();
  ReleaseOccTrack360();
  ReleaseStrideReviewImages();
  ReleaseOccupancyReviewImages();
  ReleaseOccupancyForecastImages();
  ReleaseGraspReview();
  ReleaseGapImages();
  ReleaseVehicleCamera();
  ReleaseVectorMapReview();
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
  const auto& io = ImGui::GetIO();
  bool confirm = !busy && !io.WantTextInput && io.KeyCtrl && io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_K, false);
  const bool inline_analysis = vision || ImGui::GetContentRegionAvail().x >= ImGui::GetFontSize() * 65.f;
  const auto draw_tools = [&] {
    if (!inline_analysis && ImGui::MenuItem("Trajectory analysis")) OpenTrajectoryAnalysis();
    DrawSessionMenu(busy);
    if (vision && ImGui::BeginMenu("Driving models")) {
      DrawNavsimReviewMenu(busy);
      DrawWaymaxReviewMenu(busy);
      DrawStrideReviewMenu(!busy);
      DrawDriveMaReviewMenu(!busy);
      ImGui::EndMenu();
    }
    if (vision && ImGui::BeginMenu("Occupancy and vector maps")) {
      DrawOccupancyReviewMenu(busy);
      DrawOccupancyForecastMenu(!busy);
      DrawVectorMapReviewMenu(busy);
      ImGui::EndMenu();
    }
  };

  // Leave room for the viewer tabs on small windows and at large UI scales.
  const bool compact = ImGui::GetContentRegionAvail().x < ImGui::GetFontSize() * 56.f;
  const char* current_name = vision ? "Vision" : "LiDAR";
  ImGui::BeginDisabled(busy);
  ImGui::SetNextWindowSizeConstraints({compact ? 215.f : 150.f, 0.f}, {FLT_MAX, FLT_MAX});
  const char* label = compact ? (vision ? "Vision tools" : "LiDAR tools") : current_name;
  if (ImGui::BeginCombo("##Workspace", label, ImGuiComboFlags_WidthFitPreview)) {
    ImGui::MenuItem(current_name, nullptr, true, false);
    confirm |= ImGui::MenuItem(next_name, "Ctrl+Shift+K");
    if (compact) {
      ImGui::Separator();
      draw_tools();
    }
    ImGui::EndCombo();
  }
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
    ImGui::SetTooltip("%s", busy ? "Finish the active operation before switching workspaces." :
                      compact ? "Switch workspace or open tools" : "Switch workspace (Ctrl+Shift+K)");
  if (!compact) {
    ImGui::SameLine();
    ImGui::SetNextWindowSizeConstraints({215.f, 0.f}, {FLT_MAX, FLT_MAX});
    if (ImGui::BeginCombo("##SessionTools", "Tools", ImGuiComboFlags_WidthFitPreview)) {
      draw_tools();
      ImGui::EndCombo();
    }
  }
  if (inline_analysis) {
    SameLineIfFits("Trajectory analysis");
    if (ImGui::Button("Trajectory analysis")) OpenTrajectoryAnalysis();
    ImGui::SetItemTooltip("Compare predicted and recorded vehicle paths or inspect a simulation.");
  }
  ImGui::EndDisabled();
  if (const auto session_workspace = DrawSessionDialog(current, busy)) SwitchTo(*session_workspace);
  industrial::DrawWindow();
  if (confirm) {
    switch_error.clear();
    ImGui::OpenPopup("Switch workspace");
  }
  if (ImGui::BeginPopupModal("Switch workspace", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::Text("Open the %s workspace?", next_name);
    ImGui::TextDisabled("Save results you want to keep before switching.");
    ImGui::BeginDisabled(busy);
    if (PrimaryAction("Open")) {
      try {
        WorkspaceSessionInput(next);
        SwitchTo(next);
        ImGui::CloseCurrentPopup();
      } catch (const std::exception& problem) {
        switch_error = problem.what();
      }
    }
    ImGui::SetItemDefaultFocus();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) ImGui::CloseCurrentPopup();
    if (!switch_error.empty()) {
      ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + 420.f);
      ImGui::TextUnformatted(switch_error.c_str());
      ImGui::PopTextWrapPos();
    }
    ImGui::EndPopup();
  }
}

std::optional<Workspace> TakeNextWorkspace()
{
  return std::exchange(next_workspace, std::nullopt);
}

bool WorkspaceSwitchPending(Workspace workspace)
{
  return next_workspace == workspace;
}

void OpenLidarExamples()
{
  open_lidar_examples = true;
  SwitchTo(Workspace::Lidar);
}

bool TakeLidarExamplesRequest()
{
  return std::exchange(open_lidar_examples, false);
}

void OpenIndustrialWorkspace()
{
  industrial::OpenWindow();
}
}

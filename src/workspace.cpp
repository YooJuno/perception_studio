#include "product_name.hpp"
#include "perception/workspace.hpp"
#include "perception/industrial.hpp"
#include "perception/session.hpp"
#include "camera_lidar_preview.hpp"
#include "driving_studio_ui.hpp"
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
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <utility>

int RunVisionWorkspace(int argc, char** argv);
int RunLidarWorkspace(int argc, char** argv);

namespace perception {
namespace {
struct WorkspacePage { std::string name; Workspace owner; };
struct ViewCallbacks {
  const std::function<void()>& bind_input;
  const std::function<void()>& draw_frame;
};
GLFWwindow* studio_window{};
std::array<const ViewCallbacks*, 2> views{};
std::optional<Workspace> bound_input;
Workspace active_backend = Workspace::Vision;
Workspace native_backend = Workspace::Vision;
std::optional<StudioView> requested_view;
std::optional<Workspace> requested_session;
bool open_lidar_examples{};
bool open_elevator_examples{};
std::string view_error;
std::optional<WorkspacePage> current_page;
std::vector<WorkspacePage> page_history;
std::optional<WorkspacePage> requested_page;
bool page_drawn{}, drawing_page{};

ImVec4 Color(std::uint32_t rgb)
{
  return {static_cast<float>((rgb >> 16) & 255) / 255.f, static_cast<float>((rgb >> 8) & 255) / 255.f,
          static_cast<float>(rgb & 255) / 255.f, 1.f};
}

Workspace Owner(StudioView view)
{
  return view == StudioView::PointClouds || view == StudioView::Mapping ||
         view == StudioView::Samples || view == StudioView::Training
    ? Workspace::Lidar : Workspace::Vision;
}

const ViewCallbacks*& Callbacks(Workspace workspace)
{
  return views[workspace == Workspace::Vision ? 0 : 1];
}

void BindInput(Workspace workspace, const ViewCallbacks& callbacks)
{
  if (bound_input == workspace) return;
  if (bound_input) ImGui_ImplGlfw_RestoreCallbacks(studio_window);
  glfwSetWindowUserPointer(studio_window, nullptr);
  glfwSetKeyCallback(studio_window, nullptr);
  glfwSetMouseButtonCallback(studio_window, nullptr);
  glfwSetCursorPosCallback(studio_window, nullptr);
  glfwSetScrollCallback(studio_window, nullptr);
  glfwSetDropCallback(studio_window, nullptr);
  callbacks.bind_input();
  ImGui_ImplGlfw_InstallCallbacks(studio_window);
  ImGui::GetIO().ClearInputKeys();
  bound_input = workspace;
}

void WaitForSceneEvent()
{
  const auto activity = DrivingSceneActivity();
  if (activity == SceneActivity::Paused) glfwWaitEventsTimeout(.2);
  if (activity != SceneActivity::WaitingForResult) return;

  // Check for a published result without redrawing both sensor views on
  // each poll. Input wakes GLFW. Bound the wait to refresh worker errors.
  constexpr double poll = .008;
  const double refresh = glfwGetTime() + .5;
  do {
    const double until = glfwGetTime() + poll;
    glfwWaitEventsTimeout(poll);
    const double now = glfwGetTime();
    if (now < until || now >= refresh || glfwWindowShouldClose(studio_window) || requested_page) return;
  } while (DrivingSceneActivity() == SceneActivity::WaitingForResult);
}
}

void OpenWorkspacePage(std::string_view name)
{
  OpenWorkspacePage(name, active_backend);
}

void OpenWorkspacePage(std::string_view name, Workspace owner)
{
  if (name.empty() || (WorkspacePageActive(name) && current_page->owner == owner)) return;
  if (drawing_page) {
    requested_page = WorkspacePage{std::string(name), owner};
    return;
  }
  if (current_page) page_history.push_back(std::move(*current_page));
  current_page = WorkspacePage{std::string(name), owner};
}

void CloseWorkspacePage()
{
  if (drawing_page) {
    if (!requested_page) requested_page = WorkspacePage{{}, active_backend};
    return;
  }
  if (page_history.empty()) current_page.reset();
  else {
    current_page = std::move(page_history.back());
    page_history.pop_back();
  }
}

void ReturnToNativeWorkspace()
{
  current_page.reset();
  page_history.clear();
  requested_page.reset();
}

bool WorkspacePageActive()
{
  return current_page.has_value();
}

bool WorkspacePageActive(std::string_view name)
{
  return current_page && current_page->name == name;
}

bool BeginWorkspacePage(std::string_view name)
{
  if (page_drawn || !WorkspacePageActive(name)) return false;
  page_drawn = drawing_page = true;
  ImGui::PushID(name.data(), name.data() + name.size());
  const bool escape = ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !ImGui::GetIO().WantTextInput &&
                      !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
  if (name != "Driving perception") {
    if (ImGui::SmallButton("Back") || escape) CloseWorkspacePage();
    ImGui::SetItemTooltip("Previous workspace page (Esc)");
    ImGui::SameLine();
    if (!page_history.empty() && ImGui::GetContentRegionAvail().x > 490.f) {
      ImGui::TextDisabled("%s   /", page_history.back().name.c_str());
      ImGui::SameLine();
    }
    ImGui::TextUnformatted(name.data(), name.data() + name.size());
    ImGui::Separator();
  }
  ImGui::BeginChild("##Workspace page", {0.f, 0.f}, ImGuiChildFlags_None);
  return true;
}

void EndWorkspacePage()
{
  ImGui::EndChild();
  ImGui::PopID();
  drawing_page = false;
}

bool DrawWorkspacePage(Workspace current, bool busy)
{
  page_drawn = false;
  if (const auto session_workspace = DrawSessionDialog(current, busy)) {
    if (*session_workspace == Workspace::Lidar) OpenDrivingStudio(true);
    else {
      OpenStudioView(StudioView::Camera);
      requested_session = session_workspace;
    }
  }
  industrial::DrawWindow();
  return page_drawn || WorkspacePageActive();
}

void DrawWorkspacePageFallback()
{
  if (!current_page || !BeginWorkspacePage(current_page->name)) return;
  ImGui::TextDisabled("Open this tool from its recording or results to show its controls.");
  EndWorkspacePage();
}

bool DrawLidarWorkspacePage(float header_bottom, bool busy, const std::function<void()>& draw_native_page)
{
  const auto size = ImGui::GetIO().DisplaySize;
  ImGui::SetNextWindowPos({0.f, header_bottom}, ImGuiCond_Always);
  ImGui::SetNextWindowSize({size.x, std::max(1.f, size.y - header_bottom)}, ImGuiCond_Always);
  auto flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings;
  if (!WorkspacePageActive() && !requested_page) flags |= ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoInputs;
  ImGui::Begin("##LiDAR workspace content", nullptr, flags);
  const bool drawn = DrawWorkspacePage(Workspace::Lidar, busy);
  draw_native_page();
  DrawWorkspacePageFallback();
  ImGui::End();
  return drawn || page_drawn || WorkspacePageActive();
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
  style.FrameBorderSize = 0.f;
  style.FrameRounding = 3.f;
  style.ChildRounding = 3.f;
  style.TabRounding = 2.f;
  style.DisabledAlpha = .62f;
  auto* colors = style.Colors;
  colors[ImGuiCol_Text] = Color(light ? 0x172635 : 0xEFF5FB);
  colors[ImGuiCol_TextDisabled] = Color(light ? 0x546779 : 0xA7B8CA);
  colors[ImGuiCol_PopupBg] = Color(light ? 0xF2F6F9 : 0x192633);
  colors[ImGuiCol_Border] = Color(light ? 0x8298AA : 0x37414D);
  colors[ImGuiCol_Button] = Color(light ? 0xDCE8F1 : 0x29323D);
  colors[ImGuiCol_ButtonHovered] = Color(light ? 0xC6DDEA : 0x364655);
  colors[ImGuiCol_ButtonActive] = Color(light ? 0xA9CCDE : 0x225B78);
  colors[ImGuiCol_FrameBg] = Color(light ? 0xEDF3F7 : 0x202A34);
  colors[ImGuiCol_FrameBgHovered] = Color(light ? 0xDDEBF2 : 0x304B62);
  colors[ImGuiCol_FrameBgActive] = Color(light ? 0xCFDFEB : 0x35536C);
  colors[ImGuiCol_Header] = Color(light ? 0xCFDFEB : 0x2F4B61);
  colors[ImGuiCol_HeaderHovered] = Color(light ? 0xBBD8E8 : 0x3B5D77);
  colors[ImGuiCol_HeaderActive] = Color(light ? 0xA7CFDF : 0x275B76);
  colors[ImGuiCol_CheckMark] = Color(light ? 0x146281 : 0x65CCE8);
  colors[ImGuiCol_SliderGrab] = colors[ImGuiCol_CheckMark];
  colors[ImGuiCol_SliderGrabActive] = Color(light ? 0x0C4A65 : 0x9DE9FB);
  colors[ImGuiCol_Tab] = colors[ImGuiCol_WindowBg];
  colors[ImGuiCol_TabHovered] = colors[ImGuiCol_ButtonHovered];
  colors[ImGuiCol_TabSelected] = colors[ImGuiCol_Button];
  colors[ImGuiCol_TabSelectedOverline] = colors[ImGuiCol_CheckMark];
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
  if (!studio_window) studio_window = glfwCreateWindow(width, height, ProductName, nullptr, nullptr);
  return studio_window;
}

void ReleaseWorkspaceImages()
{
  industrial::WaitForIndustrialTasks();
  industrial::ReleaseStudyPreview();
  industrial::ReleaseMaskPreview();
  ReleaseLabelReviewImages();
  ReleaseCameraLidarPreviewImages();
  ReleaseDrivingStudio();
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

void FinishStudioWindow()
{
  if (!studio_window) return;
  ReleaseWorkspaceImages();
  if (ImGui::GetCurrentContext()) {
    if (ImGui::GetIO().BackendRendererUserData) ImGui_ImplOpenGL3_Shutdown();
    if (ImGui::GetIO().BackendPlatformUserData) ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
  }
  glfwDestroyWindow(std::exchange(studio_window, nullptr));
  glfwTerminate();
}

void RunWorkspaceFrames(Workspace workspace, const std::function<void()>& bind_input,
                        const std::function<void()>& draw_frame)
{
  const bool first_view = !views[0] && !views[1];
  if (first_view) {
    native_backend = workspace;
    if (current_page) current_page->owner = workspace;
  }
  const ViewCallbacks callbacks{bind_input, draw_frame};
  auto& slot = Callbacks(workspace);
  slot = &callbacks;
  struct Registration {
    const ViewCallbacks*& slot;
    ~Registration() { slot = nullptr; }
  } registration{slot};

  while (!glfwWindowShouldClose(studio_window)) {
    if (auto target = std::exchange(requested_page, std::nullopt)) {
      if (target->name.empty()) CloseWorkspacePage();
      else OpenWorkspacePage(target->name, target->owner);
    }
    active_backend = current_page ? current_page->owner : native_backend;
    if (const auto* view = Callbacks(active_backend)) {
      BindInput(active_backend, *view);
      view->draw_frame();
      if (!requested_page && WorkspacePageActive("Driving perception") && !glfwWindowShouldClose(studio_window) &&
          !ImGui::IsAnyItemActive() && !ImGui::IsAnyMouseDown()) {
        WaitForSceneEvent();
      }
      continue;
    }
    // The second viewer registers its callbacks with the same window and runs
    // the shared loop while both viewers' recording and renderer state is live.
    char app[] = "perception_studio";
    char* args[]{app, nullptr};
    const auto entry = active_backend == Workspace::Vision ? RunVisionWorkspace : RunLidarWorkspace;
    if (entry(1, args) == 0) return;
    view_error = "The selected viewer could not be initialized. See the application log for details.";
    requested_view.reset();
    requested_session.reset();
    native_backend = workspace;
    ReturnToNativeWorkspace();
  }
}

void OpenStudioView(StudioView view)
{
  requested_view = view;
  native_backend = Owner(view);
  ReturnToNativeWorkspace();
}

std::optional<StudioView> TakeStudioViewRequest(Workspace workspace)
{
  if (requested_view && Owner(*requested_view) == workspace) return std::exchange(requested_view, std::nullopt);
  return {};
}

bool TakeStudioSessionRequest(Workspace workspace)
{
  if (requested_session != workspace) return false;
  requested_session.reset();
  return true;
}

void DrawStudioNavigation(StudioView)
{
  // The two rendering backends share one navigation bar and one history.
  const float width = ImGui::GetContentRegionAvail().x;
  const float unit = ImGui::GetFontSize();
  const auto navigation_button = [](const char* label, bool selected) {
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4{0.f, 0.f, 0.f, 0.f});
    if (!selected) ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    const bool clicked = ImGui::Button(label);
    ImGui::PopStyleColor(selected ? 1 : 2);
    if (selected) {
      const auto lo = ImGui::GetItemRectMin(), hi = ImGui::GetItemRectMax();
      ImGui::GetWindowDrawList()->AddLine({lo.x + 5.f, hi.y - 1.f}, {hi.x - 5.f, hi.y - 1.f},
                                          ImGui::GetColorU32(ImGuiCol_CheckMark), 2.f);
    }
    return clicked;
  };
  ImGui::PushID("Studio navigation");
  const bool driving = WorkspacePageActive("Driving perception");
  if (driving) ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {unit * .5f, unit * .25f});
  const char* tool_label = width >= unit * 48.f ? "Tools    Ctrl+K" : "Tools";
  const float tool_width = ImGui::CalcTextSize(tool_label).x + 2.f * ImGui::GetStyle().FramePadding.x;
  const float right = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
  // The point-cloud viewer also places its native help control at the right edge.
  const float margin = active_backend == Workspace::Lidar ? 12.f * unit : 2.f;
  const auto tools_left = right - tool_width - margin;
  if (driving) {
    DrawDrivingHeader(tools_left - ImGui::GetStyle().ItemSpacing.x);
  } else {
    if (navigation_button(ProductName, false)) {
      ReturnToNativeWorkspace();
      OpenDrivingStudio();
    }
    ImGui::SetItemTooltip("Return to Scene and Recordings");
  }
  if (tools_left >= ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetStyle().ItemSpacing.x)
    ImGui::SameLine(tools_left);
  else SameLineIfFits(tool_label);
  const bool tools = navigation_button(tool_label, WorkspacePageActive("Workspace tools"));
  ImGui::SetItemTooltip("Find tools, examples, labels and training (Ctrl+K)");
  if (tools || (!ImGui::GetIO().WantTextInput && ImGui::Shortcut(ImGuiMod_Ctrl | ImGuiKey_K, ImGuiInputFlags_RouteGlobal))) {
    if (WorkspacePageActive("Workspace tools")) CloseWorkspacePage();
    else {
      if (WorkspacePageActive("Driving perception")) UseDrivingToolContext();
      OpenWorkspacePage("Workspace tools");
    }
  }
  if (driving) ImGui::PopStyleVar();
  ImGui::PopID();
  if (!view_error.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Dismiss")) view_error.clear();
    if (!view_error.empty()) ImGui::SetItemTooltip("%s", view_error.c_str());
  }
}

void OpenLidarExamples()
{
  OpenDrivingLidarExamples(false);
}

void OpenElevatorLioExamples()
{
  OpenDrivingLidarExamples(true);
}

bool TakeElevatorLioExamplesRequest()
{
  return std::exchange(open_elevator_examples, false);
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

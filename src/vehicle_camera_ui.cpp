#include "vehicle_camera_ui.hpp"
#include "industrial_image.hpp"
#include "object_gaps.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace perception {
namespace {
struct CameraView {
  bool requested{}, boxes{true}, lidar{};
  std::optional<ReviewBox> projected;
  std::size_t projected_camera{};
  VehicleReturns returns;
  std::size_t current{};
  std::string channel;
  const SessionFrame* frame{};
  const ReviewBox* focus{};
  std::vector<GapImage> options;
  std::filesystem::path path;
  bool failed{};
  std::unique_ptr<studio::render::Renderer> renderer;
  studio::render::Texture texture{};
} view;

void LoadImage(const GapImage& camera)
{
  view.path = camera.image;
  view.texture = {};
  view.failed = false;
  try {
    if (std::filesystem::file_size(camera.image) > 40'000'000) throw std::runtime_error("Oversized image");
    const auto image = industrial::ReadImage(camera.image, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.empty() || image.cols != camera.dimensions[0] || image.rows != camera.dimensions[1])
      throw std::runtime_error("Image size mismatch");
    cv::Mat rgba;
    cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
    if (!view.renderer) view.renderer = studio::render::CreateOpenGLRenderer();
    view.texture = view.renderer->UploadImage({rgba.datastart,rgba.dataend}, rgba.cols,rgba.rows);
  } catch (const std::exception&) {
    view.failed = true;
  }
}
}

void ReleaseVehicleCamera()
{
  view = CameraView{};
}

bool ChooseVehicleCamera(const SessionFrame& frame, const ReviewBox& focus)
{
  // Select and crop from the same detector box on both passes, before any adjustment.
  // Frames and original boxes are immutable throughout the open draft.
  if (&frame != view.frame || &focus != view.focus) {
    view.options = VehicleViews(frame, focus, true);
    view.channel.clear();
    view.projected.reset();
    view.frame = &frame;
    view.focus = &focus;
  }
  if (view.options.empty()) return false;
  SameLineIfFits("Camera");
  ImGui::Checkbox("Camera", &view.requested);
  ImGui::SetItemTooltip("Replace the side view with a synchronized image. Click it to hide or show boxes.");
  if (!view.requested) {
    view.failed = false;
    return false;
  }
  SameLineIfFits("LiDAR overlay");
  if (ImGui::Checkbox("LiDAR overlay", &view.lidar) && view.lidar) view.boxes = true;
  ImGui::SetItemTooltip("Blue points are at box depth. Red points are over 15 cm nearer.\n"
                        "Nearer returns can indicate occlusion, timing differences or box errors.");
  view.current = 0;
  for (std::size_t i = 0; i < view.options.size(); ++i)
    if (view.options[i].channel == view.channel) view.current = i;
  if (view.options.size() > 1) {
    SameLineIfFits("CAM_FRONT_RIGHT       ");
    ImGui::SetNextItemWidth(184.f);
    if (ImGui::BeginCombo("##VehicleCamera", view.options[view.current].channel.c_str())) {
      for (std::size_t i = 0; i < view.options.size(); ++i)
        if (ImGui::Selectable(view.options[i].channel.c_str(), i == view.current)) {
          view.current = i;
          view.channel = view.options[i].channel;
        }
      ImGui::EndCombo();
    }
  }
  return true;
}

VehicleCameraUse DrawVehicleCamera(const ImVec2& size, const ReviewBox& vehicle, const ReviewBox* reference,
                              const VehicleScan& scan, double* load_seconds)
{
  const auto& camera = view.options.at(view.current);
  if (load_seconds) *load_seconds = 0.;
  if (view.path != camera.image || (!view.texture.handle && !view.failed)) {
    const auto start = std::chrono::steady_clock::now();
    LoadImage(camera);
    if (load_seconds) *load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  }
  const auto origin = ImGui::GetCursorScreenPos();
  const ImVec2 end{origin.x+size.x, origin.y+size.y};
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin,end,IM_COL32(12,19,27,255),6);
  if (ImGui::InvisibleButton("##VehicleImage", size)) view.boxes = !view.boxes;
  if (ImGui::IsItemHovered()) {
    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    ImGui::SetItemTooltip("%s   %+.1f ms relative to LiDAR\nDots mark the front face. Click to %s overlays.", camera.channel.c_str(),
                          camera.offset_ms, view.boxes ? "hide" : "show");
  }
  if (!view.texture.handle || view.texture.width != camera.dimensions[0] ||
      view.texture.height != camera.dimensions[1]) {
    draw->AddText({origin.x+8,origin.y+8}, IM_COL32_WHITE, "Missing or resized camera image");
    return {};
  }
  const auto& b = camera.projection.bounds;
  const double w = view.texture.width, h = view.texture.height;
  const double scale = std::max({std::min(size.x/w, size.y/h),
                                  std::min(size.x / std::max(200., 1.65*(b[2]-b[0])),
                                           size.y / std::max(130., 1.65*(b[3]-b[1])))});
  const auto width = std::min(w, size.x/scale), height = std::min(h, size.y/scale);
  const double left = std::clamp((b[0]+b[2]-width)/2, 0., w-width);
  const double top = std::clamp((b[1]+b[3]-height)/2, 0., h-height);
  const auto pixel = [&](double x, double y) {
    return ImVec2{origin.x + float((size.x-width*scale)/2 + scale*(x-left)),
                  origin.y + float((size.y-height*scale)/2 + scale*(y-top))};
  };
  const auto a = pixel(left,top), z = pixel(left+width,top+height);
  draw->AddImage(ImTextureID(view.texture.handle), a, z, {float(left/w),float(top/h)},
                 {float((left+width)/w),float((top+height)/h)});
  draw->PushClipRect(a,z,true);
  constexpr ImU32 blue = IM_COL32(72,204,255,245), coral = IM_COL32(255,97,94,255);
  unsigned surface{}, nearer{};
  if (view.boxes && view.lidar) {
    const auto& box = view.projected;
    if (!box || view.projected_camera != view.current || box->center != vehicle.center ||
        box->size != vehicle.size || ReviewBoxOrientation(*box) != ReviewBoxOrientation(vehicle)) {
      const auto start = std::chrono::steady_clock::now();
      view.returns = ProjectVehicleReturns(scan, camera.geometry, vehicle);
      view.projected = vehicle;
      view.projected_camera = view.current;
      if (load_seconds) *load_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    }
    const auto paint = [&](const auto& returns, ImU32 color, float radius) {
      unsigned count = 0;
      for (const auto& p : returns) {
        const auto pos = pixel(p[0],p[1]);
        if (pos.x < a.x || pos.x >= z.x || pos.y < a.y || pos.y >= z.y) continue;
        draw->AddCircleFilled(pos, radius, color, 6);
        ++count;
      }
      return count;
    };
    surface = paint(view.returns.surface, blue, 1.45f);
    nearer = paint(view.returns.nearer, coral, 2.1f);
  }
  bool front_visible = false;
  if (view.boxes) {
    const auto outline = [&](const ReviewBox& box, ImU32 color, float stroke) {
      const auto projection = ProjectReviewBox(box, {SessionCamera{},camera.geometry,"session_calibration"});
      if (projection)
        for (const auto& edge : projection->edges)
          draw->AddLine(pixel(edge[0],edge[1]), pixel(edge[2],edge[3]), color, stroke);
      front_visible = false;
      if (const auto front = VehicleFrontPixel(camera.geometry, box)) {
        const auto marker = pixel(front->at(0), front->at(1));
        front_visible = marker.x >= a.x && marker.x < z.x && marker.y >= a.y && marker.y < z.y;
        draw->AddCircleFilled(marker, stroke*2.8f+1.5f, IM_COL32(9,17,24,240));
        draw->AddCircleFilled(marker, stroke*2.8f, color);
      }
    };
    if (reference) outline(*reference, IM_COL32(255,186,78,255), 2.5f);
    outline(vehicle, IM_COL32(75,230,167,255), 1.6f);
  }
  const auto text = camera.channel + (!view.boxes ? "  /  Image only" : front_visible ? "" : "  /  Front outside view");
  const auto label = ImGui::CalcTextSize(text.c_str());
  draw->AddRectFilled({a.x+4,a.y+4}, {a.x+label.x+14,a.y+label.y+10}, IM_COL32(0,0,0,195),3);
  draw->AddText({a.x+9,a.y+7},IM_COL32_WHITE,text.c_str());
  if (view.boxes && view.lidar) {
    const auto depth = "Box depth " + std::to_string(surface);
    const auto front = "Nearer " + std::to_string(nearer);
    const float offset = ImGui::CalcTextSize(depth.c_str()).x + 14;
    const float start = z.x - offset - ImGui::CalcTextSize(front.c_str()).x - 10;
    const float y = start > a.x + label.x + 24 ? a.y + 7 : z.y - label.y - 10;
    draw->AddRectFilled({start-6,y-3}, {z.x-4,y+label.y+3}, IM_COL32(0,0,0,220),3);
    draw->AddText({start,y},blue,depth.c_str());
    draw->AddText({start+offset,y},coral,front.c_str());
  }
  draw->PopClipRect();
  return {camera.channel, view.boxes && view.lidar};
}
}

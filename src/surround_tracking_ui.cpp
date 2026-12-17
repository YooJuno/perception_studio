#include "surround_tracking_ui.hpp"
#include "surround_review.hpp"
#include "surround_crossings.hpp"
#include "fusion_report_job.hpp"
#include "industrial_image.hpp"
#include "nuscenes_import_ui.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr ImU32 aqua = IM_COL32(68, 231, 214, 255);
constexpr ImU32 amber = IM_COL32(255, 176, 72, 255);
constexpr ImU32 muted = IM_COL32(159, 177, 198, 255);
constexpr ImU32 dark = IM_COL32(12, 22, 31, 245);

struct CameraImage {
  fs::path file;
  studio::render::Texture texture;
};

FusionReportJob job;
std::unique_ptr<studio::render::Renderer> renderer;
std::array<CameraImage, 2> images;
Json report;
fs::path reportFile;
bool axisMode{}, overlapMode{};
bool can_mode{}, detection_mode{}, requested{}, near_only{true}, playing{};
constexpr std::array detectionMethods{"lidar_box_kf", "fused_box_kf", "confirmed_box_kf", "confirmed_box_ekf"};
constexpr std::array detectionNames{"LiDAR KF", "Fusion KF", "Confirmed Fusion KF", "Confirmed Fusion EKF"};
enum class EventGroup { Tracking, Parked, Occlusion, Relink, Crossing, Uncertainty };
EventGroup selectedGroup{};
const char* model = "kf";
int frame{}, camera{}, event_index{-1};
double last_step{};
std::string error;

void ValidateUncertainty(const Json& uncertainty, const Json& frames, int matched)
{
  int total = 0, outside = 0;
  for (const auto* state : {"observed", "coasting"}) {
    const auto& summary = uncertainty.at(state);
    const auto count = summary.at("count").get<int>(), inside = summary.at("inside").get<int>();
    if (inside < 0 || inside > count || count > matched - total)
      throw std::runtime_error("Invalid position uncertainty counts.");
    total += count;
    outside += count - inside;
  }
  const auto& cases = uncertainty.at("events");
  if (!cases.is_array() || cases.size() > std::size_t(outside))
    throw std::runtime_error("Invalid position uncertainty cases.");
  for (const auto& item : cases) {
    const auto index = item.at("index").get<std::size_t>();
    const auto& channel = item.at("camera");
    const auto axes = item.at("axes_m").get<std::array<double, 2>>();
    for (const auto* coordinate : {"center", "reference"})
      for (double value : item.at(coordinate).get<std::array<double, 2>>())
        if (!std::isfinite(value)) throw std::runtime_error("Invalid uncertainty case position.");
    if (index >= frames.size() || (!channel.is_null() && channel.get<std::size_t>() >= 6) ||
        !item.at("id").is_number_integer() || !std::isfinite(item.at("angle_rad").get<double>()) ||
        !(item.at("nees").get<double>() > 0.) || !(item.at("error_m").get<double>() > 0.) ||
        !(std::isfinite(axes[0]) && axes[0] >= axes[1] && axes[1] > 0.))
      throw std::runtime_error("Invalid position uncertainty case.");
  }
}

void Load(const fs::path& file)
{
  if (fs::file_size(file) > 96 * 1024 * 1024) throw std::runtime_error("Surround tracking report too large.");
  std::ifstream input(file);
  auto data = Json::parse(input);
  const auto& frames = data.at("frames");
  const auto* expected = can_mode ? "PoseTracking" : detection_mode ? "SurroundDetectionTracking" : "SurroundTracking";
  if (data.at("type") != expected || (data.at("schema_version") != 1 && data.at("schema_version") != 2) ||
      !frames.is_array() || frames.empty() || frames.size() > 404)
    throw std::runtime_error("Expected a nuScenes Mini tracking report.");
  std::vector<const char*> models{"kf","ekf"};
  const bool with_depth = data.at("schema_version") == 2;
  if (with_depth) models.insert(models.end(), {"depth_kf", "depth_ekf"});
  if (with_depth && data.at("metrics").at("15").contains("depth_stop")) models.push_back("depth_stop");
  if (with_depth && data.at("metrics").at("15").contains("depth_visual")) models.push_back("depth_visual");
  if (with_depth && data.at("metrics").at("15").contains("depth_link")) models.push_back("depth_link");
  if (detection_mode) models.assign(detectionMethods.begin(), detectionMethods.end());
  if (can_mode) {
    if (!with_depth) throw std::runtime_error("Expected synchronized camera, LiDAR and CAN tracks.");
    models = {"depth_kf", "bicycle", "four"};
    for (const auto& row : frames)
      for (auto method : models)
        if (!(row.at("drift_m").at(method).get<double>() >= 0))
          throw std::runtime_error("Invalid odometry error.");
  }
  for (const auto* radius : {"15", "30"}) {
    for (const auto* method : models) {
      const auto& scores = data.at("metrics").at(radius).at(method);
      const auto idf = scores.at("idf1").get<double>();
      if (!(idf >= 0. && idf <= 1.) || !scores.at("events").is_array())
        throw std::runtime_error("Invalid surround tracking metrics.");
      for (auto field : {"matched", "switches", "missed", "false_positives", "handoffs", "retained"})
        if (scores.at(field).get<int>() < 0) throw std::runtime_error("Invalid tracking count.");
      int switches = 0, transfers = 0, kept = 0;
      for (const auto& event : scores.at("events")) {
        const int before = event.at("before").get<int>(), after = event.at("index").get<int>();
        const bool changed = event.at("switched").get<bool>(), transfer = event.at("transfer").get<bool>();
        if (before < 0 || before >= after || after >= int(frames.size()) ||
            frames.at(before).at("scene") != frames.at(after).at("scene") ||
            changed != (event.at("old_id") != event.at("id")) ||
            (transfer && (after != before + 1 || event.at("old_camera") == event.at("camera"))))
          throw std::runtime_error("Invalid surround tracking event.");
        switches += changed;
        transfers += transfer;
        kept += transfer && !changed;
      }
      if (scores.contains("crossings")) surround::ValidateCrossings(scores.at("crossings"), frames);
      if (scores.contains("uncertainty")) ValidateUncertainty(scores.at("uncertainty"), frames, scores.at("matched").get<int>());
      if (scores.contains("links")) {
        const auto& links = scores.at("links");
        int consistent = 0, conflict = 0, unscored = 0;
        if (!links.at("events").is_array()) throw std::runtime_error("Invalid track links.");
        for (const auto& item : links.at("events")) {
          const int i = item.at("before").get<int>(), j = item.at("index").get<int>();
          if (i < 0 || j >= int(frames.size()) || i >= j || frames.at(i).at("scene") != frames.at(j).at("scene") ||
              item.at("old_camera").get<std::size_t>() >= 6 || item.at("camera").get<std::size_t>() >= 6 ||
              item.at("prior") == item.at("source") || item.at("id") != item.at("old_id"))
            throw std::runtime_error("Invalid track link.");
          if (item.at("same").is_null()) ++unscored;
          else if (item.at("same").get<bool>()) ++consistent;
          else ++conflict;
        }
        if (links.at("consistent") != consistent || links.at("conflict") != conflict || links.at("unscored") != unscored)
          throw std::runtime_error("Invalid link counts.");
      }
      if (scores.contains("occlusion")) {
        const auto& stats = scores.at("occlusion");
        const auto& cases = stats.at("events");
        if (!cases.is_array() || stats.at("observed_both") != cases.size() ||
            stats.at("observed_before").get<std::size_t>() < cases.size() ||
            stats.at("total").get<std::size_t>() < stats.at("observed_before").get<std::size_t>())
          throw std::runtime_error("Invalid visibility counts.");
        int retained = 0;
        for (const auto& item : cases) {
          const int i = item.at("before").get<int>(), j = item.at("index").get<int>();
          if (i < 0 || j >= int(frames.size()) || j < 2 || i >= j-1 || frames.at(i).at("scene") != frames.at(j).at("scene") ||
              item.at("old_camera").get<std::size_t>() >= 6 || item.at("camera").get<std::size_t>() >= 6 ||
              item.at("switched") != (item.at("id") != item.at("old_id")))
            throw std::runtime_error("Invalid visibility event.");
          retained += item.at("id") == item.at("old_id");
        }
        if (stats.at("retained") != retained) throw std::runtime_error("Invalid ID retention count.");
      }
      if (scores.contains("drift")) {
        if (!scores.at("drift").is_array() || scores.at("drift").size() != scores.at("parked_drift").get<std::size_t>() ||
            scores.at("parked_pairs").get<std::size_t>() < scores.at("drift").size())
          throw std::runtime_error("Invalid parked vehicle counts.");
        for (const auto& item : scores.at("drift")) {
          const auto i = item.at("index").get<std::size_t>();
          if (i == 0 || i >= frames.size() || item.at("before") != i-1 || item.at("speed").get<double>() <= .5 ||
              item.at("old_id") != item.at("id") || frames.at(i).at("scene") != frames.at(i-1).at("scene"))
            throw std::runtime_error("Invalid parked vehicle event.");
        }
      }
      if (scores.at("switches") != switches || scores.at("handoffs") != transfers || scores.at("retained") != kept)
        throw std::runtime_error("Tracking events disagree with the scores.");
    }
  }
  for (const auto& row : frames) {
    if (!row.at("scene").is_string() || !row.at("timestamp_ns").is_number_integer())
      throw std::runtime_error("Invalid surround frame.");
    for (const auto* model : models) {
      if (!row.at(model).is_array()) throw std::runtime_error("Missing tracks.");
      for (const auto& t : row.at(model)) {
        if (!t.at("id").is_number_integer() || !t.at("coasting").is_boolean() ||
            !t.at("views").is_array() || !t.at("trail").is_array() ||
            (t.at("kind") != "car" && t.at("kind") != "person"))
          throw std::runtime_error("Invalid surround track.");
        (void)t.at("xy").get<std::array<double, 2>>();
        for (const auto& point : t.at("trail")) (void)point.get<std::array<double, 2>>();
        for (const auto& view : t.at("views")) {
          if (view.contains("uv")) {
            if (!view.at("uv").is_array() || view.at("uv").size() > 64)
              throw std::runtime_error("Invalid LiDAR support.");
            for (const auto& pixel : view.at("uv")) (void)pixel.get<std::array<int,2>>();
          }
          const auto box = view.at("box").get<std::array<float, 4>>();
          if (view.at("camera").get<std::size_t>() >= 6 || !(box[0] >= 0 && box[0] < box[2] && box[2] <= 1600 &&
                box[1] >= 0 && box[1] < box[3] && box[3] <= 900))
            throw std::runtime_error("Invalid nuScenes camera detection.");
        }
      }
    }
    if (!row.at("cameras").is_array() || row.at("cameras").size() != 6) throw std::runtime_error("Missing camera views.");
    for (const auto& view : row.at("cameras")) {
      if (!view.at("name").is_string()) throw std::runtime_error("Invalid camera name.");
      const auto path = fs::u8path(view.at("image").get<std::string>());
      if (path.has_root_path() || path.empty() || *path.begin() != "samples" ||
          std::find(path.begin(), path.end(), "..") != path.end() || path.extension() != ".jpg")
        throw std::runtime_error("Expected a relative nuScenes sample image.");
    }
  }
  int first = 0;
  // Start with established tracks visible in front, even when the first view is empty.
  int best = 0;
  const auto& rows = data.at("frames");
  for (int i = 0; i < int(rows.size()); ++i) {
    const auto& row = rows.at(i);
    int people = 0, cars = 0, support = 0;
    const auto ego = row.at("ego").get<std::array<double, 3>>();
    for (const auto& t : row.at(detection_mode ? "confirmed_box_kf" : with_depth ? "depth_kf" : "kf")) {
      const auto p = t.at("xy").get<std::array<double, 2>>();
      if (t.at("hits").get<int>() < 2 || std::hypot(p[0]-ego[0], p[1]-ego[1]) > 15.) continue;
      for (const auto& v : t.at("views")) {
        const auto box = v.at("box").get<std::array<float,4>>();
        if (v.at("camera") != 0 || box[3]-box[1] < 90 || (with_depth && !detection_mode && !v.contains("uv"))) continue;
        (t.at("kind") == "car" ? cars : people)++;
        support += std::min(70,v.value("returns",0));
      }
    }
    const int score = 50*(std::min(people, 3) + std::min(cars, 3)) + 35*std::min({cars,people,3}) + support;
    if (score > best) { best = score; first = i; }
  }
  model = detection_mode ? "confirmed_box_kf" : can_mode ? "four" : with_depth ? "depth_kf" : "kf";
  near_only = true;
  report = std::move(data);
  reportFile = file;
  event_index = -1;
  frame = first;
  camera = 0;
  images = {};
  playing = false;
  error.clear();
}

std::vector<std::pair<fs::file_time_type, fs::path>> SavedReports(const fs::path& runs)
{
  std::error_code ec;
  std::vector<std::pair<fs::file_time_type, fs::path>> results;
  for (const auto& entry : fs::directory_iterator(runs, ec)) {
    const auto file = entry.path() / "result" / "report.json";
    const auto time = fs::last_write_time(file, ec);
    if (!ec) results.emplace_back(time, file);
  }
  std::sort(results.rbegin(), results.rend());
  return results;
}

void Latest(const fs::path& runs)
{
  for (const auto& item : SavedReports(runs)) {
    try { Load(item.second); return; }
    catch (const std::exception& problem) { error = problem.what(); }
  }
}

fs::path LatestRecoveryReport(const fs::path& home)
{
  for (const auto& item : SavedReports(home / "fusion-reports/camera-lidar-recovery")) {
    std::error_code status;
    if (fs::is_regular_file(item.second.parent_path() / "frames.jsonl", status)) return item.second;
  }
  return {};
}

struct Captions {
  std::vector<std::pair<ImVec2, ImVec2>> used;

  void Add(ImDrawList* draw, ImVec2 anchor, const std::string& text, ImU32 color, bool above)
  {
    const auto size = ImGui::CalcTextSize(text.c_str());
    const auto start = ImGui::GetItemRectMin(), end = ImGui::GetItemRectMax();
    const float w = size.x + 10, h = size.y + 4;
    if (w > end.x-start.x || h > end.y-start.y) return;
    const float x = std::clamp(anchor.x - (above ? w*.5f : -3.f), start.x, end.x - w);
    for (int lane : {0, 1, 2, -1, -2}) {
      const float y = std::clamp(anchor.y - (above ? h+1 : h*.5f) - lane*(h+2), start.y, end.y-h);
      if (std::any_of(used.begin(), used.end(), [&](const auto& r) {
        return x < r.second.x+1 && x+w+1 > r.first.x && y < r.second.y+1 && y+h+1 > r.first.y;
      })) continue;
      used.push_back({{x,y}, {x+w,y+h}});
      if (lane) draw->AddLine(anchor, {std::clamp(anchor.x, x, x+w), y+h*.5f}, color);
      draw->AddRectFilled({x,y}, {x+w,y+h}, dark, 3);
      draw->AddText({x+5,y+2}, color, text.c_str());
      break;
    }
  }
};

const studio::render::Texture& CameraTexture(const fs::path& raw, const Json& camera, int slot)
{
  const auto file = raw / fs::u8path(camera.at("image").get<std::string>());
  auto& cache = images.at(slot);
  if (file != cache.file) {
    const auto src = industrial::ReadImage(file, cv::IMREAD_COLOR);
    if (src.empty()) throw std::runtime_error("Camera image missing. Restore nuScenes Mini.");
    cv::Mat rgba;
    cv::cvtColor(src, rgba, cv::COLOR_BGR2RGBA);
    if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
    cache.texture = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows, slot);
    cache.file = file;
  }
  return cache.texture;
}

void DrawOverlapPhoto(const fs::path& raw, const Json& row, int channel, const Json& label,
                      const Json* detection, int slot, float width, float height)
{
  const auto& tex = CameraTexture(raw, row.at("cameras").at(channel), slot);
  const auto reference = label.get<std::array<float, 4>>();
  const auto detected = detection ? detection->at("box").get<std::array<float, 4>>() : reference;
  const float left = std::min(reference[0], detected[0]);
  const float top = std::min(reference[1], detected[1]);
  const float right = std::max(reference[2], detected[2]);
  const float bottom = std::max(reference[3], detected[3]);
  const float fit = std::min(width / tex.width, height / tex.height);
  const float zoom = std::min(width / std::max(160.f, (right-left)*1.5f),
                             height / std::max(110.f, (bottom-top)*1.55f));
  const float scale = std::max(fit, zoom);
  const float w = std::min(float(tex.width), width/scale);
  const float h = std::min(float(tex.height), height/scale);
  const float x = std::clamp((left+right-w)*.5f, 0.f, tex.width-w);
  const float y = std::clamp((top+bottom-h)*.5f, 0.f, tex.height-h);
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (width-w*scale)*.5f);
  ImGui::Image(ImTextureID(tex.handle), {w*scale,h*scale},
               {x/tex.width,y/tex.height}, {(x+w)/tex.width,(y+h)/tex.height});
  auto* draw = ImGui::GetWindowDrawList();
  const auto start = ImGui::GetItemRectMin();
  draw->PushClipRect(start, ImGui::GetItemRectMax(), true);
  const auto box = [&](const std::array<float, 4>& bounds, ImU32 color, float stroke) {
    draw->AddRect({start.x+(bounds[0]-x)*scale,start.y+(bounds[1]-y)*scale},
                  {start.x+(bounds[2]-x)*scale,start.y+(bounds[3]-y)*scale}, color, 2, 0, stroke);
  };
  if (detection) box(detected, aqua, 4.f);
  box(reference, IM_COL32_WHITE, 2.f);
  draw->PopClipRect();
}

void DrawCamera(const fs::path& raw, const Json& row, int channel, int selected,
                int slot, float width, float height, ImU32 color, const char* filter = nullptr,
                const Json* reference = nullptr)
{
  const auto& tex = CameraTexture(raw, row.at("cameras").at(channel), slot);
  const float scale = std::min(width / tex.width, height / tex.height);
  const auto x0 = ImGui::GetCursorPosX();
  ImGui::SetCursorPosX(x0 + (width - tex.width * scale) * .5f);
  std::array<float, 4> focus{};
  ImGui::Image(ImTextureID(tex.handle), {scale * tex.width, scale * tex.height});
  auto* draw = ImGui::GetWindowDrawList();
  const auto start = ImGui::GetItemRectMin();
  Captions names;
  draw->PushClipRect(start, ImGui::GetItemRectMax(), true);
  for (const auto& t : row.at(filter ? filter : model)) {
    const auto id = t.at("id").get<int>();
    if ((reference || selected >= 0) && selected != id) continue;
    const auto& ego = row.at("ego");
    const auto& xy = t.at("xy");
    if (selected < 0 && std::hypot(xy.at(0).get<double>() - ego.at(0).get<double>(),
                                   xy.at(1).get<double>() - ego.at(1).get<double>()) > (near_only ? 15 : 30)) continue;
    for (const auto& view : t.at("views")) {
      if (view.at("camera") != channel) continue;
      const auto box = view.at("box").get<std::array<float, 4>>();
      if (view.contains("uv")) {
        for (const auto& pixel : view.at("uv"))
          draw->AddCircleFilled({start.x + pixel.at(0).get<int>()*scale, start.y + pixel.at(1).get<int>()*scale},
                                std::clamp(scale*2.f, 1.f, 2.5f), IM_COL32(255,214,74,235));
      }
      focus = box;
      const ImVec2 a{start.x + box[0]*scale, start.y + box[1]*scale};
      draw->AddRect(a, {start.x + box[2]*scale, start.y + box[3]*scale}, color, 2, 0, 2);
      names.Add(draw, {start.x + (box[0]+box[2])*.5f*scale, a.y},
                t.at("kind").get<std::string>() + " #" + std::to_string(id), color, true);
    }
  }
  if (reference) {
    const auto uv = reference->get<std::array<float,2>>();
    const ImVec2 point{start.x + uv[0]*tex.width*scale, start.y + uv[1]*tex.height*scale};
    draw->AddCircle(point, 7.f, dark, 24, 4.f);
    draw->AddCircle(point, 7.f, IM_COL32_WHITE, 24, 2.f);
    if (selected < 0) {
      const float x = uv[0]*tex.width, y = uv[1]*tex.height;
      focus = {x-150, y-110, x+150, y+110};
    }
  }
  draw->PopClipRect();
  const float spare = height - tex.height * scale - ImGui::GetStyle().ItemSpacing.y;
  if ((selected >= 0 || reference) && spare >= 100 && focus[2] > focus[0] && focus[3] > focus[1]) {
    // A second view of the same texture keeps distant objects readable without changing aspect.
    const float w = std::min(width, spare * 1.65f);
    const float zoom = std::min(w / (focus[2]-focus[0]), spare / (focus[3]-focus[1])) * .85f;
    const float dx = w / (zoom * tex.width), dy = spare / (zoom * tex.height);
    if (dx <= 1 && dy <= 1) {
      const float u = std::clamp((focus[0]+focus[2])/(2*tex.width) - dx/2, 0.f, 1.f-dx);
      const float v = std::clamp((focus[1]+focus[3])/(2*tex.height) - dy/2, 0.f, 1.f-dy);
      ImGui::SetCursorPosX(x0 + (width - w) * .5f);
      ImGui::Image(ImTextureID(tex.handle), {w,spare}, {u,v}, {u+dx,v+dy});
    }
  }
}

void DrawTopView(const Json& row, float side, const Json* uncertainty = nullptr, int focus_id = -1)
{
  ImGui::InvisibleButton("##Tracks", {side, side});
  const auto origin = ImGui::GetItemRectMin();
  const auto end = ImGui::GetItemRectMax();
  const ImVec2 center{origin.x + side/2, origin.y + side/2};
  const auto ego = row.at("ego").get<std::array<double, 3>>();
  auto anchor = std::array<double, 2>{ego[0], ego[1]};
  auto axes = std::array<double, 2>{};
  double radius = near_only ? 15. : 30.;
  if (uncertainty) {
    anchor = uncertainty->at("center").get<std::array<double, 2>>();
    axes = uncertainty->at("axes_m").get<std::array<double, 2>>();
    radius = std::max({.25, axes[0], uncertainty->at("error_m").get<double>()}) * 1.25;
  }
  const float scale = .46f * side / radius;
  const auto project = [&](double worldX, double worldY) {
    const double x = worldX - anchor[0], y = worldY - anchor[1];
    return ImVec2{center.x + float(x*std::sin(ego[2]) - y*std::cos(ego[2])) * scale,
                  center.y - float(x*std::cos(ego[2]) + y*std::sin(ego[2])) * scale};
  };
  const auto point = [&](const Json& xy) { return project(xy.at(0).get<double>(), xy.at(1).get<double>()); };
  auto* draw = ImGui::GetWindowDrawList();
  Captions names;
  draw->PushClipRect(origin, end, true);
  draw->AddRectFilled(origin, end, dark, 6.f);
  for (int ring = 1; ring <= 3; ++ring)
    draw->AddCircle(center, ring * radius * scale / 3.f, IM_COL32(49, 68, 83, 255), 72);
  if (uncertainty) {
    const double angle = uncertainty->at("angle_rad").get<double>();
    const double c = std::cos(angle), s = std::sin(angle);
    std::array<ImVec2, 64> ellipse;
    for (std::size_t i = 0; i < ellipse.size(); ++i) {
      const double theta = 6.283185307179586 * i / ellipse.size();
      const double x = axes[0] * std::cos(theta), y = axes[1] * std::sin(theta);
      ellipse[i] = project(anchor[0] + c*x - s*y, anchor[1] + s*x + c*y);
    }
    draw->AddPolyline(ellipse.data(), int(ellipse.size()), amber, ImDrawFlags_Closed, 2.f);
    const auto reference = point(uncertainty->at("reference"));
    draw->AddLine(center, reference, amber, 2.f);
    draw->AddCircleFilled(center, 4.f, aqua);
    draw->AddCircle(reference, 5.f, IM_COL32_WHITE, 16, 2.f);
    char scaleLabel[32];
    std::snprintf(scaleLabel, sizeof(scaleLabel), "%.2g m radius", radius);
    draw->AddText({origin.x+8, origin.y+6}, muted, scaleLabel);
  } else {
    draw->AddTriangleFilled({center.x, center.y-10}, {center.x-6, center.y+6}, {center.x+6, center.y+6}, IM_COL32_WHITE);
    for (const auto& t : row.at(model)) {
      const auto p = point(t.at("xy"));
      if (std::hypot(p.x-center.x, p.y-center.y) > radius*scale) continue;
      const int id = t.at("id").get<int>();
      const auto color = t.at("coasting").get<bool>() ? muted : aqua;
      ImVec2 prev = p;
      for (const auto& xy : t.at("trail")) {
        const auto current = point(xy);
        if (&xy != &t.at("trail").front()) draw->AddLine(prev, current, color, 1.5f);
        prev = current;
      }
      if (t.at("coasting").get<bool>()) draw->AddLine(prev, p, muted);
      draw->AddCircleFilled(p, 4.f, color);
      if (id == focus_id) draw->AddCircle(p, 9.f, amber, 20, 2.f);
      names.Add(draw, p, std::to_string(id), id == focus_id ? amber : color, false);
    }
    draw->AddText({origin.x+8, origin.y+6}, muted, near_only ? "15 m" : "30 m");
  }
  draw->PopClipRect();
}

void DrawUncertaintyCase(const fs::path& raw, const Json& row, const Json& item)
{
  const auto& channel = item.at("camera");
  ImGui::TextWrapped("%s · Track #%d · %s · Center error %.2f m · NEES %.2f",
      row.at("scene").get_ref<const std::string&>().c_str(), item.at("id").get<int>(),
      item.value("coasting", channel.is_null()) ? "Prediction only" : "Observation update",
      item.at("error_m").get<double>(), item.at("nees").get<double>());
  ImGui::TextDisabled("Amber ellipse: 95%% position region. Blue: estimate. White ring: annotated center.");
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x <= 1 || area.y <= 1) return;
  if (channel.is_null()) {
    DrawTopView(row, std::min(area.x, area.y), &item);
    return;
  }
  const bool wide = area.x > 800.f;
  const float side = wide ? std::min(area.y, area.x * .45f) : std::min(area.x, area.y * .48f);
  const auto start = ImGui::GetCursorPos();
  DrawCamera(raw, row, channel.get<int>(), item.at("id").get<int>(), 0,
             wide ? area.x - side - 10.f : area.x, wide ? area.y : side, amber);
  if (wide) ImGui::SetCursorPos({start.x + area.x - side, start.y});
  DrawTopView(row, side, &item);
}


void Scores(const Json& scores)
{
  if (!ImGui::BeginTable("##TrackingScores", detection_mode ? 5 : 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) return;
  const bool compact = ImGui::GetContentRegionAvail().x < 6 * ImGui::CalcTextSize("False positives  ").x;
  for (auto name : {"Model", "IDF1", compact ? "IDSW" : "ID switches"}) ImGui::TableSetupColumn(name);
  if (!detection_mode) ImGui::TableSetupColumn(compact ? "Kept" : "View changes");
  ImGui::TableSetupColumn("Missed");
  ImGui::TableSetupColumn(compact ? "FP" : "False positives");
  ImGui::TableHeadersRow();
  const std::array<const char*,9> methods{"kf","depth_kf","ekf","depth_ekf","depth_stop","depth_link","depth_visual","bicycle","four"};
  const std::array<const char*,9> names{"Camera KF",can_mode ? "Recorded" : "Fusion KF","Camera EKF","Fusion EKF","Fusion Stop","Fusion Link","Fusion HSV","Bicycle","4-wheel"};
  const auto draw_model = [&](const char* method, const char* name) {
    if (!scores.contains(method)) return;
    const auto& s = scores.at(method);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    if (ImGui::Selectable(name, std::string_view(model) == method, ImGuiSelectableFlags_SpanAllColumns)) {
      if (selectedGroup == EventGroup::Crossing && event_index >= 0 && s.contains("crossings"))
        event_index = surround::FindCrossing(s.at("crossings").at("events"),
            scores.at(model).at("crossings").at("events").at(event_index));
      else event_index = -1;
      model = method;
    }
    const std::string_view id(method);
    if (id == "depth_visual") ImGui::SetItemTooltip("Fusion KF with color similarity between current and last observed crops. No future frames.");
    if (id == "depth_link") ImGui::SetItemTooltip("Offline Fusion KF. Reconnects fragments using motion in both directions and camera appearance.");
    if (id == "depth_stop") ImGui::SetItemTooltip("Fusion KF with soft velocity correction for cars whose positions remain close.");
    if (id == "confirmed_box_kf" || id == "confirmed_box_ekf")
      ImGui::SetItemTooltip("A new track started by a camera-recovered box is shown after a second consistent observation.");
    ImGui::TableNextColumn(); ImGui::Text("%.1f%%", 100*s.at("idf1").get<double>());
    ImGui::TableNextColumn(); ImGui::Text("%d", s.at("switches").get<int>());
    if (!detection_mode) {
      ImGui::TableNextColumn();
      const auto& changes = s.contains("crossings") ? s.at("crossings") : s;
      ImGui::Text(compact ? "%d/%d" : "%d / %d kept", changes.at("retained").get<int>(),
                  changes.at(s.contains("crossings") ? "total" : "handoffs").get<int>());
      ImGui::SetItemTooltip("%s", s.contains("crossings")
        ? "Same ID in both reference views. Includes missed observations. Click a model to compare the same crossing."
        : "Same ID when the highest-confidence camera changed on consecutive matched frames.");
    }
    ImGui::TableNextColumn(); ImGui::Text("%d", s.at("missed").get<int>());
    ImGui::TableNextColumn(); ImGui::Text("%d", s.at("false_positives").get<int>());
  };
  if (detection_mode) {
    for (std::size_t i = 0; i < detectionMethods.size(); ++i) draw_model(detectionMethods[i], detectionNames[i]);
  } else {
    for (std::size_t i = 0; i < methods.size(); ++i) draw_model(methods[i], names[i]);
  }
  ImGui::EndTable();
}

void Review(const fs::path& raw)
{
  const auto& frames = report.at("frames");
  const int count = static_cast<int>(frames.size());
  SameLineIfFits("Near · 15 m");
  ImGui::SetNextItemWidth(138);
  if (ImGui::BeginCombo("##Radius", near_only ? "Near · 15 m" : "Full · 30 m")) {
    if (ImGui::Selectable("Near · 15 m", near_only)) { near_only = true; event_index = -1; }
    if (ImGui::Selectable("Full · 30 m", !near_only)) { near_only = false; event_index = -1; }
    ImGui::EndCombo();
  }
  SameLineIfFits("nuScenes Mini · 404 frames · 6 cameras");
  ImGui::TextDisabled("nuScenes Mini · %d frames · 6 cameras", count);
  const auto& metrics = report.at("metrics").at(near_only ? "15" : "30");
  Scores(metrics);
  const auto& result = metrics.at(model);
  const std::string_view filter(model);
  const bool stationary = filter == "depth_stop";
  const bool visual = filter == "depth_visual";
  const bool linked = filter == "depth_link";
  const bool turning = filter == "ekf" || filter == "depth_ekf";
  const bool fused = filter != "kf" && filter != "ekf";
  if (result.contains("uncertainty") && ImGui::TreeNode("Position uncertainty")) {
    const auto& uncertainty = result.at("uncertainty");
    for (const auto* state : {"observed", "coasting"}) {
      const auto& summary = uncertainty.at(state);
      const auto count = summary.at("count").get<int>(), inside = summary.at("inside").get<int>();
      const char* label = std::string_view(state) == "observed" ? "Updated" : "Prediction only";
      if (count) ImGui::Text("%s · %d/%d inside the 95%% ellipse (%.1f%%)", label, inside, count, 100. * inside / count);
      else ImGui::TextDisabled("%s · No scored matches", label);
    }
    ImGui::TextWrapped("Coverage uses same-class matches within 2 m.");
    const auto& cases = uncertainty.at("events");
    ImGui::BeginDisabled(cases.empty());
    if (ImGui::Button("Next outside ellipse")) {
      event_index = selectedGroup == EventGroup::Uncertainty ? (event_index + 1) % int(cases.size()) : 0;
      selectedGroup = EventGroup::Uncertainty;
      const auto& item = cases.at(event_index);
      frame = item.at("index").get<int>();
      if (!item.at("camera").is_null()) camera = item.at("camera").get<int>();
      playing = false;
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Up to 100 cases, highest normalized squared position error (NEES) first.");
    ImGui::TreePop();
  }
  if (result.contains("median_position_m") && ImGui::TreeNode("Position error and timing")) {
    if (result.at("median_position_m").is_number())
      ImGui::Text("Matched objects · median center error %.2f m", result.at("median_position_m").get<double>());
    if (result.at("median_parked_mps").is_number())
      ImGui::Text("Parked labels · median speed %.2f m/s", result.at("median_parked_mps").get<double>());
    if (result.contains("false_stops"))
      ImGui::TextWrapped("Cars moving above 1 m/s · %d/%d estimated at or below 0.5 m/s",
          result.at("false_stops").get<int>(), result.at("moving_pairs").get<int>());
    if (!detection_mode && result.contains("occlusion")) {
      const auto& stats = result.at("occlusion");
      ImGui::TextWrapped("Low visibility · %d intervals, %d observed before, %d on both sides, %d same ID",
        stats.at("total").get<int>(), stats.at("observed_before").get<int>(),
        stats.at("observed_both").get<int>(), stats.at("retained").get<int>());
    }
    const auto& runtime = report.at("timing");
    const auto& timer = (can_mode || detection_mode) ? runtime.at(std::string(model) + "_ms")
                                : runtime.at(visual ? "visual_filter_ms" : linked ? "link_scene_ms" : stationary ? "stop_filter_ms" : fused ? "fusion_ms" : "camera_ms");
    if (can_mode) {
      const auto& params = report.at("parameters");
      ImGui::TextWrapped("Vehicle model · %.2f m wheelbase, %.2f m track, %.3f m wheel radius, %.1f steering ratio",
        params.at("wheelbase").get<double>(), params.at("track").get<double>(),
        params.at("radius").get<double>(), params.at("ratio").get<double>());
      ImGui::TextWrapped("%d frames excluded. All seven sensors must have CAN coverage. Object scores use vehicle-relative positions.",
                         report.at("excluded_frames").get<int>());
    }
    ImGui::TextWrapped("%s / %s   ·   p50 %.1f ms   ·   p95 %.1f ms   ·   %s",
        runtime.at("system").get_ref<const std::string&>().c_str(), runtime.at("machine").get_ref<const std::string&>().c_str(),
        timer.at("p50").get<double>(), timer.at("p95").get<double>(),
        detection_mode ? runtime.at("scope").get_ref<const std::string&>().c_str() :
        can_mode ? "Projection and Fusion KF only" : visual ? "Decode, color and KF after projection" : linked ? "Offline linking per scene, after Fusion KF" : stationary ? "Stop filter only, excluding detection and projection" : "KF + EKF after detection");
    ImGui::TreePop();
  }
  const auto& events = result.at("events");
  auto next = [&](bool change) {
    const int n = int(events.size());
    for (int i = 1; i <= n; ++i) {
      const int pos = ((selectedGroup != EventGroup::Tracking ? -1 : event_index) + i) % n;
      const auto& item = events.at(pos);
      if (!item.at(change ? "transfer" : "switched").get<bool>()) continue;
      selectedGroup = EventGroup::Tracking;
      event_index = pos;
      frame = item.at("index").get<int>();
      camera = item.at("camera").is_null() ? 0 : item.at("camera").get<int>();
      playing = false;
      return;
    }
  };
  if (result.contains("crossings")) {
    const auto& cases = result.at("crossings").at("events");
    ImGui::BeginDisabled(cases.empty());
    enum class Selection { All, Missing, Changed };
    const auto advance = [&](Selection selection) {
      const int count = int(cases.size());
      for (int step = 1; step <= count; ++step) {
        const int pos = ((selectedGroup == EventGroup::Crossing ? event_index : -1) + step) % count;
        const auto& entry = cases.at(pos);
        if (selection == Selection::Changed && !entry.contains("kf_outcome")) continue;
        if (selection == Selection::Missing && !entry.at("old_id").is_null() && !entry.at("id").is_null()) continue;
        event_index = pos;
        selectedGroup = EventGroup::Crossing;
        frame = entry.at("index").get<int>();
        camera = entry.at("camera").get<int>();
        playing = false;
        break;
      }
    };
    if (ImGui::Button("Next view change")) advance(Selection::All);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Reference center changes camera at 60%% or higher visibility. ID switches first, then missing observations.");
    if (result.at("crossings").value("different", 0) > 0) {
      SameLineIfFits("Compare KF");
      if (ImGui::Button("Compare KF")) advance(Selection::Changed);
      ImGui::SetItemTooltip("Jump to the next view change where this model and Fusion KF differ.");
    }
    if (selectedGroup == EventGroup::Crossing && event_index >= 0 && result.at("crossings").at("missing") != 0) {
      SameLineIfFits("Next missing");
      if (ImGui::Button("Next missing")) advance(Selection::Missing);
    }
  } else if (!detection_mode) {
    ImGui::BeginDisabled(result.at("handoffs") == 0);
    if (ImGui::Button("Next view change")) next(true);
    ImGui::EndDisabled();
  }
  const bool in_crossing = selectedGroup == EventGroup::Crossing && event_index >= 0;
  if (!in_crossing) {
    SameLineIfFits("Next ID switch");
    ImGui::BeginDisabled(result.at("switches") == 0);
    if (ImGui::Button("Next ID switch")) next(false);
    ImGui::EndDisabled();
  }
  auto cycle = [&](const char* label, EventGroup group, const Json& cases, const char* help) {
    if (in_crossing || cases.empty()) return;
    SameLineIfFits(label);
    if (ImGui::Button(label)) {
      event_index = selectedGroup == group ? (event_index+1) % int(cases.size()) : 0;
      selectedGroup = group;
      playing = false;
      const auto& item = cases.at(event_index);
      frame = item.at("index").get<int>();
      if (!item.at("camera").is_null()) camera = item.at("camera").get<int>();
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s", help);
  };
  if (result.contains("links")) {
    const auto& links = result.at("links");
    cycle("Review links", EventGroup::Relink, links.at("events"),
          "Conflicts first. Compare the two original Fusion KF IDs against annotated identities.");
    if (event_index < 0) {
      SameLineIfFits("16 consistent   1 conflict   3 unscored");
      ImGui::TextDisabled("%d consistent   %d conflict   %d unscored",
                           links.at("consistent").get<int>(), links.at("conflict").get<int>(),
                           links.at("unscored").get<int>());
    }
  }
  if (!detection_mode && result.contains("occlusion"))
    cycle("After occlusion", EventGroup::Occlusion, result.at("occlusion").at("events"),
          "Visibility falls from at least 60% to 0–40% and returns to at least 60%. Observed endpoints only. ID changes first.");
  if (result.contains("drift"))
    cycle("Parked car drift", EventGroup::Parked, result.at("drift"),
          "Tracks matched to parked labels, highest speed first. Check for incorrect matches.");
  if (event_index >= 0) {
    SameLineIfFits("Back to scene");
    if (ImGui::Button("Back to scene")) event_index = -1;
  }
  if (event_index >= 0) {
    if (selectedGroup == EventGroup::Uncertainty) {
      DrawUncertaintyCase(raw, frames.at(frame), result.at("uncertainty").at("events").at(event_index));
      return;
    }
    const bool parked = selectedGroup == EventGroup::Parked;
    const bool occluded = selectedGroup == EventGroup::Occlusion;
    const bool joining = selectedGroup == EventGroup::Relink;
    const bool crossing = selectedGroup == EventGroup::Crossing;
    const auto& event = (crossing ? result.at("crossings").at("events") : parked ? result.at("drift") : occluded ? result.at("occlusion").at("events") :
                         joining ? result.at("links").at("events") : events).at(event_index);
    const auto& prior = frames.at(event.at("before").get<int>());
    const auto& current = frames.at(event.at("index").get<int>());
    const bool changed = !parked && event.at("switched").get<bool>();
    const bool missing = crossing && (event.at("old_id").is_null() || event.at("id").is_null());
    const auto color = changed || missing || parked || (joining && event.at("same") != true) ? amber : aqua;
    if (crossing) {
      const auto& stats = result.at("crossings");
      std::string outcome = missing ? "Missing view" : changed ? "ID switched" : "ID kept";
      if (event.contains("kf_outcome"))
        outcome += "   ·   Fusion KF " + event.at("kf_outcome").get<std::string>();
      ImGui::TextWrapped("%s   ·   %d kept, %d switched, %d missing   ·   White ring = projected label center",
          outcome.c_str(), stats.at("retained").get<int>(),
          stats.at("switched").get<int>(), stats.at("missing").get<int>());
    } else if (joining) {
      const auto& same = event.at("same");
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s   ·   KF #%d + #%d   ·   Linked #%d   ·   %.2f s",
          same.is_null() ? "Unscored" : same == true ? "Same reference ID" : "Conflicting reference IDs",
          event.at("prior").get<int>(), event.at("source").get<int>(), event.at("id").get<int>(),
          (current.at("timestamp_ns").get<long long>() - prior.at("timestamp_ns").get<long long>()) * 1.e-9);
    } else if (occluded) {
      const auto& stats = result.at("occlusion");
      ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s   ·   #%d to #%d   ·   %.2f s   ·   %d/%d kept",
        changed ? "ID switched" : "ID kept", event.at("old_id").get<int>(), event.at("id").get<int>(),
        (current.at("timestamp_ns").get<long long>() - prior.at("timestamp_ns").get<long long>()) * 1.e-9,
        stats.at("retained").get<int>(), stats.at("observed_both").get<int>());
    } else if (parked) ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color),
        "Parked label   ·   Track speed %.2f m/s   ·   %d/%d pairs above 0.5 m/s",
        event.at("speed").get<double>(), result.at("parked_drift").get<int>(), result.at("parked_pairs").get<int>());
    else ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(color), "%s   ·   #%d to #%d   ·   %.2f s",
        changed ? "ID switched" : "ID kept", event.at("old_id").get<int>(), event.at("id").get<int>(),
        (current.at("timestamp_ns").get<long long>() - prior.at("timestamp_ns").get<long long>()) * 1.e-9);
    const auto area = ImGui::GetContentRegionAvail();
    const bool wide = area.x > 820;
    const float w = wide ? (area.x - 12.f)/2 : area.x;
    const float h = (wide ? area.y : area.y/2) - ImGui::GetTextLineHeightWithSpacing() - 12.f;
    if (h < 1) return;
    const auto start = ImGui::GetCursorPos();
    for (int i = 0; i < 2; ++i) {
      const auto& view = i ? current : prior;
      const auto& channel = event.at(i ? "camera" : "old_camera");
      const auto& identity = event.at(i ? "id" : "old_id");
      const int id = identity.is_null() ? -1 : identity.get<int>();
      if (i && wide) ImGui::SetCursorPos({start.x + w + 12, start.y});
      if (channel.is_null()) {
        ImGui::Text("Track #%d · %s", id, detection_mode ? "Top view" : "Predicted position only");
        if (i && wide) ImGui::SetCursorPosX(start.x + w + 12);
        ImGui::PushID(i);
        DrawTopView(view, std::min(w, h), nullptr, detection_mode ? id : -1);
        ImGui::PopID();
      } else {
        const int cam = channel.get<int>();
        ImGui::Text("%s   ·   %s   ·   %s", view.at("scene").get_ref<const std::string&>().c_str(),
          view.at("cameras").at(cam).at("name").get_ref<const std::string&>().c_str(),
          id < 0 ? "No match" : ("#" + std::to_string(id)).c_str());
        if (i && wide) ImGui::SetCursorPosX(start.x + w + 12);
        DrawCamera(raw, view, cam, id, i, w, h, i ? color : aqua, nullptr,
                   crossing ? &event.at(i ? "uv" : "old_uv") : nullptr);
      }
    }
    return;
  }

  if (playing && frame+1 < count) {
    const auto dt = (frames.at(frame+1).at("timestamp_ns").get<long long>() -
                     frames.at(frame).at("timestamp_ns").get<long long>()) * 1.e-9;
    if (ImGui::GetTime() - last_step >= std::clamp(dt, .02, 1.)) {
      if (frames.at(frame+1).at("scene") != frames.at(frame).at("scene")) playing = false;
      else ++frame;
      last_step = ImGui::GetTime();
    }
  }
  if (frame+1 == count) playing = false;
  if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + 202.f <=
      ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x) ImGui::SameLine();
  const auto& cameras = frames.at(frame).at("cameras");
  ImGui::SetNextItemWidth(202);
  if (ImGui::BeginCombo("##Channel", cameras.at(camera).at("name").get_ref<const std::string&>().c_str())) {
    for (int i = 0; i < 6; ++i)
      if (ImGui::Selectable(cameras.at(i).at("name").get_ref<const std::string&>().c_str(), camera == i)) camera = i;
    ImGui::EndCombo();
  }
  if (ImGui::Button(playing ? "Pause" : "Play")) {
    if (frame+1 == count) frame = 0;
    else if (frames.at(frame+1).at("scene") != frames.at(frame).at("scene")) ++frame;
    playing = !playing;
    last_step = ImGui::GetTime();
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(-1);
  int number = frame + 1;
  if (ImGui::SliderInt("##Frame", &number, 1, count, "Frame %d", ImGuiSliderFlags_AlwaysClamp)) {
    frame = number-1;
    playing = false;
  }
  const auto& row = frames.at(frame);
  if (can_mode) {
    const auto& drift = row.at("drift_m");
    ImGui::TextWrapped("%s   ·   Fusion KF   ·   Ego position error     Bicycle %.2f m     4-wheel %.2f m",
        row.at("scene").get_ref<const std::string&>().c_str(), drift.at("bicycle").get<double>(), drift.at("four").get<double>());
    ImGui::SetItemTooltip("Distance to the recorded vehicle pose after aligning the first frame of each scene.");
  } else if (detection_mode) {
    const auto method = std::find_if(detectionMethods.begin(), detectionMethods.end(),
                                     [&](const char* name) { return filter == name; });
    ImGui::TextWrapped("%s · %s · Camera-confirmed boxes in the image. Gray tracks are predictions.",
        row.at("scene").get_ref<const std::string&>().c_str(), detectionNames[method - detectionMethods.begin()]);
  } else ImGui::TextWrapped("%s   ·   %s   ·   Gray tracks are predictions.%s",
                     row.at("scene").get_ref<const std::string&>().c_str(), visual ? "Color-assisted KF" : linked ? "Offline linked KF" : stationary ? "Stop-aware KF" : turning ? "EKF" : "KF", fused ? " Yellow dots show supporting LiDAR returns." : "");
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x <= 1 || area.y <= 1) return;
  const bool wide = area.x > 800.f;
  const float side = wide ? std::min(area.y, area.x * .35f) : std::min(area.x, area.y * .48f);
  const auto start = ImGui::GetCursorPos();
  DrawCamera(raw, row, camera, -1, 0, wide ? area.x - side - 10 : area.x, wide ? area.y : side, aqua);
  if (wide) ImGui::SetCursorPos({start.x + area.x - side, start.y});
  else ImGui::SetCursorPosX(start.x + (area.x-side)*.5f);
  DrawTopView(row, side);
}
}

void OpenSurroundTracking() { requested = true; OpenWorkspacePage("Surround tracking"); }

void DrawSurroundTracking(const fs::path& home)
{
  const auto latest = [&] {
    if (!home.empty()) {
      const auto* folder = can_mode ? "surround-pose-tracking" :
                           detection_mode ? "surround-detection-tracking" : "surround-tracking";
      Latest(home / folder / "runs");
    }
  };
  try {
    if (const auto file = job.Poll()) Load(*file);
    if (requested && report.is_null()) latest();
  } catch (const std::exception& problem) { error = problem.what(); }
  surround::Poll();
  requested = false;
  if (BeginWorkspacePage("Surround tracking")) {
    if (ImGui::BeginTabBar("##SurroundPages")) {
      if (ImGui::BeginTabItem("Tracking")) {
        const auto raw = home / "datasets/nuscenes-mini/raw";
        std::error_code ec;
        ImGui::BeginDisabled(job.Active());
        bool use_can = can_mode;
        bool use_detections = detection_mode;
        if (ImGui::RadioButton("Sensors", !can_mode && !detection_mode && !axisMode && !overlapMode))
          use_can = use_detections = axisMode = overlapMode = false;
        SameLineIfFits("3D detections");
        if (ImGui::RadioButton("3D detections", detection_mode)) {
          use_detections = true;
          use_can = axisMode = overlapMode = false;
        }
        ImGui::SameLine();
        if (ImGui::RadioButton("CAN motion", can_mode)) {
          use_can = true;
          use_detections = axisMode = overlapMode = false;
        }
        ImGui::SetItemTooltip("Compare the same camera + LiDAR tracker using recorded poses or wheel odometry.");
        SameLineIfFits("Vehicle axis      ");
        if (ImGui::RadioButton("Vehicle axis", axisMode)) {
          axisMode = true;
          use_can = use_detections = overlapMode = playing = false;
        }
        SameLineIfFits("Camera overlap");
        if (ImGui::RadioButton("Camera overlap", overlapMode)) {
          overlapMode = true;
          use_can = use_detections = axisMode = playing = false;
        }
        ImGui::EndDisabled();
        if (use_can != can_mode || use_detections != detection_mode) {
          can_mode = use_can;
          detection_mode = use_detections;
          report = nullptr;
          playing = false;
          frame = camera = 0;
          event_index = -1;
          error.clear();
          latest();
        }
        if (overlapMode && !report.is_null() && report.value("schema_version", 1) == 2) {
          try {
            surround::CameraOverlap(home, reportFile, report.at("frames"), [&](int n, int view, const Json& label,
                                                          const Json* detection, int slot, float w, float h) {
              DrawOverlapPhoto(raw, report.at("frames").at(n), view, label, detection, slot, w, h);
            });
          } catch (const std::exception& problem) { error = problem.what(); }
        } else if (axisMode && !report.is_null() && report.value("schema_version", 1) == 2) {
          try {
            surround::VehicleAxes(home, reportFile, [&](int n, int view, int id, float w, float h) {
              DrawCamera(raw, report.at("frames").at(n), view, id, 0, w, h, aqua, "depth_kf");
            });
          } catch (const std::exception& problem) { error = problem.what(); }
        } else {
          SameLineIfFits("Track nuScenes Mini");
          if (job.Active()) {
            const auto progress = job.SurroundProgress();
            ImGui::TextUnformatted(progress.empty() ? "Tracking vehicles and pedestrians…" : progress.c_str());
            ImGui::SameLine();
            if (ImGui::Button("Stop")) job.Cancel();
          } else if (!fs::is_regular_file(raw / "v1.0-mini/scene.json", ec)) {
            if (ImGui::Button("Download nuScenes Mini…")) OpenNuScenesMiniDownload();
          } else if (ImGui::Button(report.is_null() ? (detection_mode ? "Track 3D detections" : "Track nuScenes Mini") : "Run again")) {
            try {
              if (can_mode) job.StartMotion(home, surround::Geometry(), true);
              else if (detection_mode) {
                const auto source = LatestRecoveryReport(home);
                if (source.empty()) throw std::runtime_error("Create a Camera + LiDAR recovery report first.");
                job.StartSurroundDetectionTracking(home, source);
              }
              else job.StartSurroundTracking(home);
              error.clear();
            }
            catch (const std::exception& problem) { error = problem.what(); }
          }
          if (can_mode) surround::VehicleSettings();
          else if (detection_mode) ImGui::SetItemTooltip("Use the latest saved nuScenes Mini Camera + LiDAR recovery report.");
          else ImGui::SetItemTooltip("YOLOX-s and TrackEval are installed on first use. Uses recorded ego poses and camera calibration.");
          if (!can_mode && !detection_mode && !axisMode && !overlapMode && fs::is_regular_file(raw / "v1.0-mini/scene.json", ec))
            surround::ProfileButton(home, job.Active());
          if (overlapMode)
            ImGui::TextWrapped("Run sensor tracking first to compare camera overlap.");
          else if (axisMode)
            ImGui::TextWrapped("Run sensor tracking first to get camera boxes and LiDAR depth for vehicle fitting.");
          else if (report.is_null())
            ImGui::TextWrapped("%s", can_mode ? "Compare recorded poses, bicycle and 4-wheel odometry with Fusion KF. Downloads nuScenes CAN bus (781 MB) on first use."
                                               : detection_mode ? "Compare LiDAR and camera-fused 3D tracks with immediate or two-observation confirmation."
                                               : "Compare camera and camera + LiDAR tracking on six views. Inspect ID changes between views.");
          else {
            try { Review(raw); }
            catch (const std::exception& problem) { error = problem.what(); playing = false; }
          }
        }
        if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
        ImGui::EndTabItem();
      } else playing = false;
      const auto previousFrame = frame;
      surround::DrawTabs(home, report, frame, camera);
      if (previousFrame != frame) event_index = -1;
      ImGui::EndTabBar();
    }
    EndWorkspacePage();
  } else playing = false;
}

void ReleaseSurroundTracking()
{
  job.Cancel();
  surround::Release();
  images = {};
  renderer.reset();
  playing = false;
}
}

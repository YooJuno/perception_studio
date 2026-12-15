#include "surround_near_field_ui.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace perception::surround {
namespace {
constexpr float kMaximumHeight = 2.3f;
constexpr ImU32 kRoad = IM_COL32(64,224,194,240);
constexpr ImU32 kElevated = IM_COL32(255,166,73,250);
constexpr ImU32 kOther = IM_COL32(105,125,145,130);
constexpr ImU32 kReference = IM_COL32(229,106,234,255);

bool IsStructure(int label)
{
  return (label >= 1 && label <= 23) || (label >= 28 && label <= 30);
}
}

void NearFieldPanel::Prepare(const std::filesystem::path& path)
{
  if (source_ == path) return;
  source_ = path;
  plane_.reset();
  returns_.clear();
  reference_plane_.reset();
  error_.clear();
  try {
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) > 8 * 1024 * 1024)
      throw std::runtime_error("Near-field data unavailable. Segment this frame again.");
    std::ifstream file(path);
    const auto report = nlohmann::json::parse(file);
    const auto read_plane = [&](const char* key) -> std::optional<std::array<float,3>> {
      auto item = report.find(key);
      if (item == report.end() || item->is_null()) return {};
      const auto plane = item->get<std::array<float,3>>();
      if (!(std::hypot(plane[0], plane[1]) <= .361f && std::abs(plane[2]) <= 1.f))
        throw std::runtime_error("Invalid road plane");
      return plane;
    };
    plane_ = read_plane("plane");
    reference_plane_ = read_plane("reference_plane");
    const auto& points = report.at("points");
    if (!points.is_array() || points.size() > 200'000) throw std::runtime_error("Invalid LiDAR sample size");
    returns_.reserve(points.size());
    for (const auto& item : points) {
      if (!item.is_array() || item.size() != 5) throw std::runtime_error("Invalid LiDAR return");
      const auto p = item.get<std::array<float,5>>();
      if (!(std::abs(p[0]) <= 17.f && std::abs(p[1]) <= 17.f && std::abs(p[2]) <= 4.5f) ||
          (p[3] != 0.f && p[3] != 1.f) || !(p[4] >= -1.f && p[4] <= 31.f) || std::floor(p[4]) != p[4])
        throw std::runtime_error("LiDAR return outside preview bounds");
      returns_.push_back({p[0],p[1],p[2],p[3] == 1.f,int(p[4])});
    }
  } catch (const std::exception& issue) {
    error_ = issue.what();
    returns_.clear();
    plane_.reset();
    reference_plane_.reset();
  }
}

float NearFieldPanel::Height(const Return& point) const
{
  if (use_ground_ && plane_)
    return point.z - ((*plane_)[0]*point.x + (*plane_)[1]*point.y + (*plane_)[2]);
  return point.z;
}

NearFieldPanel::Corridor NearFieldPanel::Measure(float sign, float bumper) const
{
  Corridor result;
  std::array<bool,12> slices{};
  for (const auto& point : returns_) {
    if (std::abs(point.y) > width_*.5f) continue;
    const float distance = sign*point.x - bumper;
    if (distance < 0.f || distance >= length_) continue;
    const auto height = Height(point);
    if (point.road && std::abs(height) < .15f) slices.at(static_cast<int>(distance)) = true;
    if (height >= minimum_ && height <= kMaximumHeight && (!result.first || distance < *result.first)) {
      result.first = distance;
      result.left = point.y;
    }
  }
  result.road_slices = std::count(slices.begin(), slices.end(), true);
  return result;
}

void NearFieldPanel::Controls()
{
  if (!error_.empty()) {
    ImGui::TextWrapped("%s", error_.c_str());
    return;
  }
  ImGui::BeginDisabled(!plane_);
  ImGui::Checkbox("Use road plane", &use_ground_);
  ImGui::SetItemTooltip("Estimate height above the surrounding road. Uses camera road labels and LiDAR points.");
  ImGui::EndDisabled();
  if (!plane_) {
    SameLineIfFits("Road plane unavailable");
    ImGui::TextDisabled("Road plane unavailable");
  }
  if (reference_plane_) {
    SameLineIfFits("Reference returns");
    ImGui::Checkbox("Reference returns", &show_reference_);
    ImGui::SetItemTooltip("Highlight labeled objects by their height above the separately fitted reference road.");
  }
  SameLineIfFits("Corridor settings");
  if (ImGui::Button("Corridor settings")) ImGui::OpenPopup("Near-field settings");
  if (ImGui::BeginPopup("Near-field settings")) {
    ImGui::SliderFloat("Width", &width_, 1.2f, 5.f, "%.2f m");
    ImGui::SliderFloat("Range", &length_, 2.f, 12.f, "%.0f m");
    length_ = std::round(length_);
    ImGui::SliderFloat("Front bumper offset", &front_, .5f, 4.8f, "%.2f m");
    ImGui::SliderFloat("Rear bumper offset", &rear_, .5f, 3.f, "%.2f m");
    ImGui::SliderFloat("Minimum height", &minimum_, .10f, 1.3f, "%.2f m");
    if (ImGui::Button("Reset dimensions")) {
      width_ = 2.2f; length_ = 8.f; front_ = 3.6f; rear_ = 1.1f; minimum_ = .22f;
    }
    ImGui::EndPopup();
  }
  front_reading_ = Measure(1, front_);
  rear_reading_ = Measure(-1, rear_);
  auto text = [&](const char* name, const Corridor& region) {
    if (region.first)
      ImGui::Text("%s   %.2f m   ·   Road in %d/%d slices", name, *region.first, region.road_slices, int(length_));
    else
      ImGui::Text("%s   No raised return   ·   Road in %d/%d slices", name, region.road_slices, int(length_));
    ImGui::SetItemTooltip("Distance from the bumper to the nearest return in the height band. Each road slice spans one metre.");
  };
  text("Front", front_reading_);
  SameLineIfFits("Rear 00.00 m   ·   Road in 12/12 slices");
  text("Rear", rear_reading_);
}

void NearFieldPanel::Draw(float side) const
{
  if (!error_.empty() || side < 40.f) return;
  const auto origin = ImGui::GetCursorScreenPos();
  const ImVec2 end{origin.x + side, origin.y + side};
  ImGui::Dummy({side, side});
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(origin, end, IM_COL32(15,23,31,255),5);
  draw->PushClipRect(origin,end,true);
  const auto scale = (side - 22.f) / (2.f * length_ + front_ + rear_);
  const auto mid = (front_ - rear_)*.5f;
  const auto pixel = [&](float forward, float left) {
    return ImVec2{origin.x + side*.5f - left*scale,
                  origin.y + side*.5f - (forward-mid)*scale};
  };
  const auto corridor = [&](float near, float far) {
    const auto left = pixel(far, width_*.5f), right = pixel(near, -width_*.5f);
    draw->AddRectFilled(left,right,IM_COL32(31,43,54,255));
    draw->AddRect(left,right,IM_COL32(111,132,153,235));
    for (int i = 1; i < length_; ++i) {
      const auto x = near + static_cast<float>(i);
      draw->AddLine(pixel(x,width_*.5f),pixel(x,-width_*.5f),IM_COL32(57,78,100,240));
    }
  };
  corridor(front_,front_+length_);
  corridor(-rear_-length_,-rear_);
  constexpr float display_width = 0.95f;
  for (const auto& p : returns_) {
    if (p.x < -rear_-length_ || p.x > front_+length_ ||
        (p.x > -rear_ && p.x < front_ && std::abs(p.y) < display_width))
      continue;
    const auto pos = pixel(p.x,p.y);
    if (pos.x < origin.x || pos.x >= end.x) continue;
    const float h = Height(p);
    const bool elevated = h >= minimum_ && h <= kMaximumHeight;
    const bool road = p.road && std::abs(h) < .15f;
    const auto color = elevated ? kElevated : road ? kRoad : kOther;
    draw->AddCircleFilled(pos, elevated ? 1.7f : 1.15f, color, 6);
    if (show_reference_ && reference_plane_ && IsStructure(p.label)) {
      const auto reference_height = p.z - ((*reference_plane_)[0]*p.x + (*reference_plane_)[1]*p.y +
                                           (*reference_plane_)[2]);
      if (reference_height >= minimum_ && reference_height <= kMaximumHeight)
        draw->AddCircle(pos,2.7f,kReference,8,1.4f);
    }
  }
  draw->AddRectFilled(pixel(front_,display_width),pixel(-rear_,-display_width),IM_COL32(118,139,159,235),2);
  draw->AddTriangleFilled(pixel(front_-.4f,0),pixel(front_-.9f,.3f),pixel(front_-.9f,-.3f),IM_COL32_WHITE);
  const auto marker = [&](const Corridor& reading, float sign, float bumper) {
    if (!reading.first) return;
    const auto pos = pixel(sign*(bumper+*reading.first),reading.left);
    draw->AddCircleFilled(pos,5.5f,kElevated,12);
    draw->AddCircle(pos,6.5f,IM_COL32(5,9,14,255),12,2.f);
    char label[24];
    std::snprintf(label, sizeof(label), "%.2f m", *reading.first);
    const auto text = ImGui::CalcTextSize(label);
    const float x = std::min(pos.x + 8.f, end.x - text.x - 8.f);
    const float y = std::clamp(pos.y - text.y*.5f, origin.y + 4.f, end.y - text.y - 5.f);
    draw->AddRectFilled({x-3,y-2},{x+text.x+4,y+text.y+2},IM_COL32(13,20,28,245),3);
    draw->AddText({x,y},IM_COL32_WHITE,label);
  };
  marker(front_reading_,1.f,front_);
  marker(rear_reading_,-1.f,rear_);
  draw->AddRectFilled({origin.x+4,origin.y+4},{origin.x+52,origin.y+22},IM_COL32(10,17,24,235),3);
  draw->AddRectFilled({origin.x+4,end.y-25},{origin.x+52,end.y-5},IM_COL32(10,17,24,235),3);
  draw->AddText({origin.x+9,origin.y+7},IM_COL32_WHITE,"Front");
  draw->AddText({origin.x+9,end.y-22},IM_COL32_WHITE,"Rear");
  const float legend_bottom = origin.y + (show_reference_ && reference_plane_ ? 75.f : 58.f);
  draw->AddRectFilled({end.x-85,origin.y+4},{end.x-4,legend_bottom},IM_COL32(10,17,24,235),3);
  draw->AddText({end.x-73,origin.y+7},kRoad,"Road");
  draw->AddText({end.x-73,origin.y+24},kElevated,"Elevated");
  draw->AddText({end.x-73,origin.y+41},IM_COL32(174,189,205,255),"Other");
  if (show_reference_ && reference_plane_) draw->AddText({end.x-73,origin.y+58},kReference,"Reference");
  draw->PopClipRect();
}
}

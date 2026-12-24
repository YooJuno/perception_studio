#pragma once

#include <Eigen/Core>
#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace perception {
class DrivingOrbit {
public:
  bool Changed() const { return yaw_ != 0. || elevation_ != 0. || scale_ != 1. || !offset_.isZero(); }
  void Reset() { *this = DrivingOrbit{}; }

  void Update(bool hovered, bool active, double elevation, double distance, float focal)
  {
    const auto& io = ImGui::GetIO();
    if (hovered && io.MouseWheel != 0.f)
      scale_ = std::clamp(scale_ * std::pow(.88, io.MouseWheel), .24, 4.5);
    if (!active) return;
    const bool left = ImGui::IsMouseDragging(ImGuiMouseButton_Left);
    if (ImGui::IsMouseDragging(ImGuiMouseButton_Right) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle) ||
        (left && io.KeyShift)) {
      const auto meters = distance * scale_ / focal;
      offset_ += (-Right() * io.MouseDelta.x + Up(elevation) * io.MouseDelta.y) * meters;
    } else if (left) {
      yaw_ = std::remainder(yaw_ - io.MouseDelta.x * .008, 6.283185307179586);
      elevation_ = std::clamp(elevation_ + io.MouseDelta.y * .007, .04-elevation, 1.53-elevation);
    }
  }

  Eigen::Vector3d Right() const { return {std::sin(yaw_), -std::cos(yaw_), 0.}; }
  Eigen::Vector3d Up(double elevation) const
  {
    const double angle = elevation + elevation_;
    return {std::sin(angle)*std::cos(yaw_), std::sin(angle)*std::sin(yaw_), std::cos(angle)};
  }
  Eigen::Vector3d Forward(double elevation) const
  {
    const double angle = elevation + elevation_;
    return {std::cos(angle)*std::cos(yaw_), std::cos(angle)*std::sin(yaw_), -std::sin(angle)};
  }
  double Scale() const { return scale_; }
  const Eigen::Vector3d& Offset() const { return offset_; }

private:
  double yaw_{}, elevation_{}, scale_{1.};
  Eigen::Vector3d offset_ = Eigen::Vector3d::Zero();
};

class DrivingPerspective {
  using Vec = Eigen::Vector3d;
public:
  static constexpr double Near = .7;
  static constexpr auto Buttons = ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight |
                                  ImGuiButtonFlags_MouseButtonMiddle;

  DrivingPerspective(ImVec2 low, ImVec2 high, const DrivingOrbit& orbit, const Vec& target, double distance,
                     double elevation, float center_y)
      : eye(target + orbit.Offset() - orbit.Forward(elevation) * (distance * orbit.Scale())),
        forward_(orbit.Forward(elevation)), up_(orbit.Up(elevation)), right_(orbit.Right()),
        center_{(low.x + high.x)*.5f, low.y + (high.y - low.y)*center_y}, focal_(Focal(low,high)) {}

  static float Focal(ImVec2 low, ImVec2 high)
  {
    return std::min((high.y - low.y)*.94f, (high.x - low.x)*.87f);
  }

  Vec Camera(const Vec& point) const
  {
    const auto delta = point - eye;
    return {right_.dot(delta), up_.dot(delta), forward_.dot(delta)};
  }
  ImVec2 Screen(const Vec& point) const
  {
    return {center_.x + focal_*float(point.x()/point.z()), center_.y - focal_*float(point.y()/point.z())};
  }
  static Vec Intersect(const Vec& a, const Vec& b)
  {
    return a + (b-a)*((Near-a.z())/(b.z()-a.z()));
  }
  void Line(ImDrawList& draw, const Vec& a, const Vec& b, ImU32 color, float weight = 1.f) const
  {
    auto p = Camera(a), q = Camera(b);
    if (p.z() < Near && q.z() < Near) return;
    if (p.z() < Near) p = Intersect(p,q);
    if (q.z() < Near) q = Intersect(q,p);
    draw.AddLine(Screen(p), Screen(q), color, weight);
  }
  const Vec eye;

private:
  const Vec forward_, up_, right_;
  const ImVec2 center_;
  const float focal_;
};
}

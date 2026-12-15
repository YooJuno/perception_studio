#include "vehicle_revision.hpp"
#include "content_digest.hpp"
#include "perception/lidar_session.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <utility>

namespace perception {
namespace {
constexpr auto title = "Vehicle corrections";
constexpr ImU32 amber = IM_COL32(255, 186, 78, 255), green = IM_COL32(75, 230, 167, 255);
using Decision = VehicleChange::Decision;
std::future<VehicleReview> loading;
std::optional<VehicleReview> review;
std::size_t selected{};
bool show{}, changed{};
std::string error;
fs::path exported;
std::optional<std::size_t> displayed;
std::vector<Eigen::Vector3d> points;
float zoom = 1.f;

Eigen::Isometry3d Pose(const ReviewBox& box)
{
  const auto q = ReviewBoxOrientation(box);
  auto pose = Eigen::Isometry3d::Identity();
  pose.linear() = Eigen::Quaterniond(q[3], q[0], q[1], q[2]).toRotationMatrix();
  pose.translation() = Eigen::Map<const Eigen::Vector3d>(box.center.data());
  return pose;
}

void LoadPoints(const SessionFrame& frame, const VehicleChange& change)
{
  if (displayed == selected) return;
  points.clear();
  displayed = selected;
  error.clear();
  try {
    if (!fs::is_regular_file(frame.scan) || fs::file_size(frame.scan) > 128 * 1024 * 1024)
      throw std::runtime_error("Missing or oversized vehicle scan");
    std::ifstream input(frame.scan, std::ios::binary);
    std::string bytes(fs::file_size(frame.scan), '\0');
    if (!input.read(bytes.data(), static_cast<std::streamsize>(bytes.size())) ||
        ContentSha256(bytes) != change.scan_sha256)
      throw std::runtime_error("Source scan has changed since object extraction");
    const auto cloud = LoadFramePoints(MakeLidarFrame(frame));
    const auto local = Pose(change.original).inverse();
    const auto& size = change.original.size;
    for (const auto& p : cloud.points) {
      const Eigen::Vector3d xyz = local * Eigen::Vector3d(p.x, p.y, p.z);
      if (std::abs(xyz.x()) < size[0] / 2. + 1. && std::abs(xyz.y()) < size[1] / 2. + 1. &&
          std::abs(xyz.z()) < size[2] / 2. + 1.) points.push_back(xyz);
    }
    if (points.empty()) throw std::runtime_error("No source points near this vehicle");
  } catch (const std::exception& problem) {
    error = problem.what();
  }
}

void Panel(const ReviewBox& original, const ReviewBox& proposal, int axis, ImVec2 size)
{
  auto* draw = ImGui::GetWindowDrawList();
  const auto lo = ImGui::GetCursorScreenPos();
  const ImVec2 hi{lo.x + size.x, lo.y + size.y};
  ImGui::InvisibleButton(axis == 1 ? "##Top" : "##Side", size);
  if (ImGui::IsItemHovered() && ImGui::GetIO().MouseWheel != 0.)
    zoom = std::clamp(zoom * std::exp(.14f * ImGui::GetIO().MouseWheel), .65f, 4.f);
  const auto scale = zoom * std::min(size.x / (original.size[0] + 1.6), size.y / (original.size[axis] + 1.5));
  const auto screen = [&](const Eigen::Vector3d& v) {
    return ImVec2{float(lo.x + size.x * .5 + v.x() * scale), float(lo.y + size.y * .5 - v[axis] * scale)};
  };
  draw->AddRectFilled(lo, hi, IM_COL32(12, 19, 27, 255), 6);
  draw->PushClipRect(lo, hi, true);
  for (const auto& p : points) {
    const auto pixel = screen(p);
    draw->AddCircleFilled(pixel, 1.6f, IM_COL32(186, 208, 226, 210), 6);
  }
  const auto outline = [&](const ReviewBox& box, ImU32 color, float width) {
    const Eigen::Isometry3d transform = Pose(original).inverse() * Pose(box);
    ImVec2 corners[8];
    for (int i = 0; i < 8; ++i) {
      Eigen::Vector3d v;
      for (int a = 0; a < 3; ++a) v[a] = box.size[a] * ((i & (1 << a)) ? .5 : -.5);
      corners[i] = screen(transform * v);
      for (int bit : {1, 2, 4})
        if (i & bit) draw->AddLine(corners[i ^ bit], corners[i], color, width);
    }
    draw->AddLine(screen(transform.translation()), screen(transform * Eigen::Vector3d(box.size[0] * .5, 0., 0.)), color, width);
  };
  outline(original, amber, 3.f);
  outline(proposal, green, 1.5f);
  draw->AddText({lo.x + 10, lo.y + 7}, IM_COL32_WHITE, axis == 1 ? "Top" : "Side");
  draw->PopClipRect();
}

void DrawChange()
{
  auto& changes = review->changes;
  const auto count = changes.size();
  ImGui::BeginDisabled(selected == 0);
  if (ImGui::Button("Previous")) --selected;
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::Text("%zu / %zu", selected + 1, count);
  ImGui::SameLine();
  ImGui::BeginDisabled(selected + 1 == count);
  if (ImGui::Button("Next")) ++selected;
  ImGui::EndDisabled();
  auto& change = changes[selected];
  const auto& track = review->tracks.tracks[change.location.track];
  const auto& row = track.observations[change.location.observation];
  ImGui::SameLine();
  ImGui::Text("%s  ·  %s  ·  %s #%s  ·  Frame %zu", track.scene.c_str(), track.profile.c_str(),
              row.box.label.c_str(), track.id.c_str(), row.frame + 1);
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(amber), "Original");
  ImGui::SameLine();
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(green), "Proposed");
  ImGui::SameLine();
  const auto method = change.method == "icp" ? "PCL ICP" :
                      change.method == "oriented" ? "Stationary axis" : "Stationary pose";
  ImGui::Text("%s  ·  %.1f mm  ·  %.2f°", method, change.shift_m * 1000., change.rotation_deg);
  LoadPoints(review->tracks.session->frames[row.frame], change);
  const auto avail = ImGui::GetContentRegionAvail();
  const bool split = avail.x >= 680.f;
  const float width = split ? (avail.x - ImGui::GetStyle().ItemSpacing.x) * .5f : std::max(1.f, avail.x);
  const ImVec2 size{width, std::clamp(avail.y - 134.f, 190.f, 410.f) / (split ? 1.f : 2.f)};
  Panel(change.original, row.box, 1, size);
  if (split) ImGui::SameLine();
  Panel(change.original, row.box, 2, size);
  ImGui::BeginDisabled(!exported.empty() || points.empty());
  const auto choose = [&](const char* label, Decision decision) {
    if (ImGui::RadioButton(label, change.decision == decision)) {
      change.decision = decision;
      changed = true;
    }
  };
  choose("Accept correction", Decision::Accept);
  ImGui::SameLine();
  choose("Keep original", Decision::Restore);
  ImGui::SameLine();
  choose("Undecided", Decision::Pending);
  ImGui::EndDisabled();
  const auto total = [&](Decision decision) {
    return static_cast<std::size_t>(std::count_if(changes.begin(), changes.end(),
        [&](const auto& item) { return item.decision == decision; }));
  };
  const auto pending = total(Decision::Pending);
  ImGui::TextDisabled("%zu accepted  ·  %zu kept  ·  %zu remaining", total(Decision::Accept), total(Decision::Restore), pending);
  ImGui::BeginDisabled(pending != 0 || !exported.empty());
  if (ImGui::Button("Export revision")) {
    try {
      exported = ExportVehicleDecisions(*review);
      changed = false;
      error.clear();
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
}
}

void OpenVehicleDraft(const fs::path& path)
{
  if (loading.valid() || TrackReviewBusy()) throw std::runtime_error("Track review is still opening");
  review.reset();
  displayed.reset();
  exported.clear();
  error.clear();
  changed = false;
  selected = 0;
  zoom = 1.f;
  loading = std::async(std::launch::async, ReadVehicleDraft, fs::absolute(path));
  show = true;
}

void DrawVehicleReview()
{
  if (loading.valid() && loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      review = loading.get();
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  if (std::exchange(show, false)) ImGui::OpenPopup(title);
  const auto viewport = ImGui::GetMainViewport()->Size;
  ImGui::SetNextWindowSize({std::min(1120.f, viewport.x - 24.f), std::min(560.f, viewport.y - 24.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(title)) return;
  if (loading.valid()) ImGui::TextUnformatted("Checking vehicle draft...");
  if (review) DrawChange();
  ImGui::BeginDisabled(loading.valid());
  if (ImGui::Button(changed ? "Discard decisions" : "Close")) {
    review.reset();
    points.clear();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!exported.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(exported.u8string().c_str());
    ImGui::TextWrapped("%s", exported.u8string().c_str());
  }
  ImGui::EndPopup();
}
}

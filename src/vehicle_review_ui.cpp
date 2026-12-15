#include "vehicle_study.hpp"
#include "vehicle_quality_ui.hpp"
#include "vehicle_camera_ui.hpp"
#include "content_digest.hpp"
#include "perception/lidar_session.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <random>
#include <utility>

namespace perception {
namespace {
constexpr auto title = "Vehicle corrections";
constexpr ImU32 amber = IM_COL32(255, 186, 78, 255), green = IM_COL32(75, 230, 167, 255);
using Decision = VehicleChange::Decision;
std::future<VehicleReview> loading;
std::optional<VehicleReview> review;
std::optional<VehicleStudy> study;
std::optional<nlohmann::json> study_report;
VehicleQualityPanel quality;
bool comparing{}, scan_unavailable{};
std::size_t selected{};
bool show{}, changed{};
std::string error;
fs::path exported;
std::optional<std::size_t> displayed;
std::vector<Eigen::Vector3d> points;
VehicleScan scan;
float zoom = 1.f;

Eigen::Isometry3d Pose(const ReviewBox& box)
{
  const auto q = ReviewBoxOrientation(box);
  auto pose = Eigen::Isometry3d::Identity();
  pose.linear() = Eigen::Quaterniond(q[3], q[0], q[1], q[2]).toRotationMatrix();
  pose.translation() = Eigen::Map<const Eigen::Vector3d>(box.center.data());
  return pose;
}

void LoadPoints(const SessionFrame& frame, const VehicleChange& change, const ReviewBox& basis)
{
  if (displayed == selected) return;
  points.clear();
  scan.clear();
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
    const auto local = Pose(basis).inverse();
    const auto& size = basis.size;
    scan.reserve(cloud.points.size());
    for (const auto& p : cloud.points) {
      scan.push_back({float(p.x),float(p.y),float(p.z)});
      const Eigen::Vector3d xyz = local * Eigen::Vector3d(p.x, p.y, p.z);
      if (std::abs(xyz.x()) < size[0] / 2. + 1. && std::abs(xyz.y()) < size[1] / 2. + 1. &&
          std::abs(xyz.z()) < size[2] / 2. + 1.) points.push_back(xyz);
    }
    if (points.empty()) throw std::runtime_error("No source points near this vehicle");
  } catch (const std::exception& problem) {
    displayed.reset();
    points.clear();
    error = problem.what();
  }
}

void Panel(const ReviewBox& original, const ReviewBox& proposal, int axis, ImVec2 size, bool show_original = true)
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
  if (show_original) outline(original, amber, 3.f);
  outline(proposal, green, 1.5f);
  draw->AddText({lo.x + 10, lo.y + 7}, IM_COL32_WHITE, axis == 1 ? "Top" : "Side");
  draw->PopClipRect();
}

ReviewBox ScoredBox(const nlohmann::json& data)
{
  ReviewBox box;
  box.center = data.at("center_m").get<std::array<double,3>>();
  box.size = data.at("size_m").get<std::array<double,3>>();
  box.source_rotation = data.at("orientation_xyzw").get<std::array<double,4>>();
  const auto& q = box.source_rotation;
  const Eigen::Quaterniond rotation(q[3], q[0], q[1], q[2]);
  const auto direction = rotation * Eigen::Vector3d::UnitX();
  box.yaw_deg = std::atan2(direction.y(), direction.x()) * 180. / kPi;
  if (!ValidReviewBox(box) || std::abs(rotation.norm() - 1.) > 1.e-5)
    throw std::runtime_error("Invalid scored vehicle box");
  return box;
}

void DrawScoredVehicle()
{
  bool proposed{}, before{};
  const auto* item = quality.Inspect(proposed, before);
  if (!item) return;
  const auto index = item->at("change_index").get<std::size_t>();
  const auto& change = review->changes.at(index);
  const auto& track = review->tracks.tracks.at(change.location.track);
  const auto frame_index = track.observations.at(change.location.observation).frame;
  const auto& frame = review->tracks.session->frames.at(frame_index);
  if (item->at("scene") != track.scene || item->at("profile") != track.profile ||
      item->at("frame") != frame.token || item->at("track_id") != track.id || item->at("method") != change.method)
    throw std::runtime_error("Scored vehicle differs from the draft");
  const auto& attempt = item->at(proposed ? "proposed" : "original");
  const auto& scores = attempt.at(before ? "initial" : "final");
  const auto method = change.method == "icp" ? "PCL ICP" :
                      change.method == "oriented" ? "Axis only" : "Center and axis";
  ImGui::TextWrapped("%s   ·   #%s   ·   Frame %zu   ·   %s", track.scene.c_str(), track.id.c_str(),
                     frame_index+1, method);
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(amber), "nuScenes");
  ImGui::SameLine();
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(green), before ? "Start" : "Reviewed");
  ImGui::SameLine();
  ImGui::TextWrapped("Center %.2f cm   ·   Axis %.2f deg   ·   Heading %.2f deg",
                     100*scores.at("center_m").get<double>(), scores.at("axis_deg").get<double>(),
                     scores.at("heading_deg").get<double>());
  const auto reference = ScoredBox(item->at("reference_box"));
  const auto compared = ScoredBox(attempt.at(before ? "initial_box" : "final_box"));
  if (displayed != index) zoom = 1.f;
  selected = index;
  const bool camera = ChooseVehicleCamera(frame, change.original);
  LoadPoints(frame, change, reference);
  if (points.empty()) return;
  const auto avail = ImGui::GetContentRegionAvail();
  const bool split = avail.x >= 680.f;
  const auto width = split ? (avail.x - ImGui::GetStyle().ItemSpacing.x)*.5f : std::max(1.f, avail.x);
  const ImVec2 size{width, std::clamp(avail.y-90.f, 200.f, 410.f)/(split ? 1.f : 2.f)};
  Panel(reference, compared, 1, size);
  if (split) ImGui::SameLine();
  if (camera) DrawVehicleCamera(size, compared, &reference, scan);
  else Panel(reference, compared, 2, size);
}

void DrawStudyResults()
{
  if (!study_report) study_report = study->Report(*review);
  const auto& summary = study_report->at("summary");
  ImGui::Text("%zu paired frames  ·  %zu excluded", summary.at("pairs").get<std::size_t>(),
              summary.at("excluded_pairs").get<std::size_t>());
  if (ImGui::BeginTable("Review effort", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
    for (const auto* label : {"Start", "Edited boxes", "Edits", "Active time"}) ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (const auto* key : {"original", "proposed"}) {
      const auto& group = summary.at(key);
      ImGui::TableNextColumn(); ImGui::TextUnformatted(key);
      ImGui::TableNextColumn(); ImGui::Text("%zu", group.at("changed").get<std::size_t>());
      ImGui::TableNextColumn(); ImGui::Text("%zu", group.at("edits").get<std::size_t>());
      ImGui::TableNextColumn(); ImGui::Text("%.1f s", group.at("seconds").get<double>());
    }
    ImGui::EndTable();
  }
  if (summary.at("original").at("camera_frames") != 0 || summary.at("proposed").at("camera_frames") != 0)
    ImGui::TextWrapped("Frames with camera   ·   Original %d   ·   Proposed %d",
                       summary.at("original").at("camera_frames").get<int>(),
                       summary.at("proposed").at("camera_frames").get<int>());
  ImGui::TextWrapped("Pairs with a skipped attempt are excluded. Study edits never change approved labels.");
  if (exported.empty() && ImGui::Button("Save comparison")) {
    try {
      exported = SaveVehicleStudy(*review, *study);
      changed = false;
      error.clear();
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  if (exported.empty()) ImGui::SameLine();
}

void DrawStudy()
{
  if (quality.Inspecting()) {
    try { DrawScoredVehicle(); }
    catch (const std::exception& problem) {
      quality.Reset();
      error = problem.what();
    }
    return;
  }
  if (study->Done() || !exported.empty()) {
    if (study->Done()) DrawStudyResults();
    if (!exported.empty()) quality.Draw(exported, review->digest, error);
    return;
  }
  const auto& attempt = study->Current();
  selected = attempt.change;
  const auto& change = review->changes.at(selected);
  const auto& track = review->tracks.tracks.at(change.location.track);
  const auto& row = track.observations.at(change.location.observation);
  const auto& initial = StartingBox(*review, attempt);
  const auto& io = ImGui::GetIO();
  const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  const bool input = ImGui::IsAnyItemActive() || ImGui::IsMouseClicked(0) || io.MouseWheel != 0 ||
                     io.MouseDelta.x != 0 || io.MouseDelta.y != 0;
  study->Tick(now, !io.AppFocusLost && ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows), input);
  ImGui::Text("Pose comparison  ·  %zu / %zu", study->Index()+1, study->Count());
  if (!study->Active()) {
    ImGui::TextWrapped("Fit the green box to the vehicle. Each scan appears twice with a different starting pose. "
                       "Use Skip if the surface is unclear. Pauses after 30 s of inactivity.");
    ImGui::BeginDisabled(quality.Busy());
    const bool start = ImGui::Button(attempt.seconds > 0 ? "Resume" : "Start frame");
    ImGui::EndDisabled();
    if (start) {
      LoadPoints(review->tracks.session->frames[row.frame], change, initial);
      scan_unavailable = points.empty();
      if (!scan_unavailable) {
        const auto ready = std::chrono::steady_clock::now().time_since_epoch();
        study->Resume(std::chrono::duration<double>(ready).count());
      }
    }
    if (!study->Active() && study->Index() == 0 && attempt.seconds == 0 && !scan_unavailable) {
      ImGui::SameLine();
      quality.Browse(review->file, exported, error);
    }
    if (scan_unavailable) {
      ImGui::SameLine();
      if (ImGui::Button("Skip unavailable scan")) {
        study->Resume(now);
        study->Finish(true);
        scan_unavailable = false;
        error.clear();
        changed = true;
        displayed.reset();
      }
    }
    ImGui::SameLine();
    return;
  }

  const bool camera = ChooseVehicleCamera(review->tracks.session->frames[row.frame], change.original);
  auto values = attempt.adjustment;
  const auto area = ImGui::GetContentRegionAvail();
  const bool split = area.x >= 680.f;
  const auto width = split ? (area.x - ImGui::GetStyle().ItemSpacing.x)*.5f : std::max(1.f,area.x);
  const ImVec2 size{width,std::clamp(area.y-117.f,190.f,410.f)/(split ? 1.f : 2.f)};
  const auto adjusted = AdjustedBox(initial, attempt);
  Panel(initial, adjusted, 1, size, false);
  if (split) ImGui::SameLine();
  if (camera) {
    double load_seconds{};
    const auto used = DrawVehicleCamera(size, adjusted, nullptr, scan, &load_seconds);
    study->ExcludeCameraLoad(load_seconds);
    if (!used.channel.empty()) study->RecordCamera(used.channel, used.overlay);
  } else Panel(initial, adjusted, 2, size, false);
  const char* labels[] = {"Forward", "Left", "Up", "Yaw"};
  if (ImGui::BeginTable("Adjust pose", area.x >= 600.f ? 4 : 2, ImGuiTableFlags_SizingStretchSame)) {
    for (int i = 0; i < 4; ++i) {
      ImGui::TableNextColumn();
      ImGui::SetNextItemWidth(-1);
      const auto bound = i == 3 ? 180.f : 100.f;
      const std::string format = std::string(labels[i]) + (i == 3 ? " %.1f°" : " %.1f cm");
      const bool moving = ImGui::DragFloat((std::string("##") + labels[i]).c_str(), &values[i], i == 3 ? .1f : .25f,
                                          -bound, bound, format.c_str(), ImGuiSliderFlags_AlwaysClamp);
      const bool commit = ImGui::IsItemDeactivatedAfterEdit();
      if ((moving || commit) && std::isfinite(values[i])) {
        study->Adjust(values, commit);
        changed = true;
      }
    }
    ImGui::EndTable();
  }
  const bool finish = ImGui::Button("Done");
  ImGui::SameLine();
  const bool skip = ImGui::Button("Skip");
  ImGui::SameLine();
  if (ImGui::Button("Flip heading")) {
    values[3] += values[3] > 0.f ? -180.f : 180.f;
    study->Adjust(values, true);
    changed = true;
  }
  ImGui::SameLine();
  if (ImGui::Button("Reset pose") && values != std::array<float,4>{}) study->Adjust({},true);
  ImGui::SameLine();
  if (ImGui::Button("Pause")) study->Pause();
  if (finish || skip) {
    study->Finish(skip);
    displayed.reset();
    points.clear();
    zoom = 1.f;
    changed = true;
  }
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
  const bool camera = ChooseVehicleCamera(review->tracks.session->frames[row.frame], change.original);
  LoadPoints(review->tracks.session->frames[row.frame], change, change.original);
  const auto avail = ImGui::GetContentRegionAvail();
  const bool split = avail.x >= 680.f;
  const float width = split ? (avail.x - ImGui::GetStyle().ItemSpacing.x) * .5f : std::max(1.f, avail.x);
  const ImVec2 size{width, std::clamp(avail.y - 134.f, 190.f, 410.f) / (split ? 1.f : 2.f)};
  Panel(change.original, row.box, 1, size);
  if (split) ImGui::SameLine();
  if (camera) DrawVehicleCamera(size, row.box, &change.original, scan);
  else Panel(change.original, row.box, 2, size);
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

void OpenVehicleDraft(const fs::path& path, bool compare)
{
  if (loading.valid() || TrackReviewBusy()) throw std::runtime_error("Track review is still opening");
  review.reset();
  ReleaseVehicleCamera();
  quality.Reset();
  scan_unavailable = false;
  comparing = compare;
  study.reset();
  study_report.reset();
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
      if (comparing) study.emplace(*review, std::random_device{}());
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  if (std::exchange(show, false)) ImGui::OpenPopup(title);
  const auto viewport = ImGui::GetMainViewport()->Size;
  ImGui::SetNextWindowSize({std::min(1120.f, viewport.x - 24.f), std::min(560.f, viewport.y - 24.f)}, ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(title)) return;
  if (loading.valid()) ImGui::TextUnformatted("Checking vehicle draft...");
  if (study) DrawStudy();
  else if (review && !comparing) DrawChange();
  if (study && study->Active()) {
    ImGui::EndPopup();
    return;
  }
  ImGui::BeginDisabled(loading.valid() || quality.Busy());
  if (ImGui::Button(changed ? (comparing ? "Discard comparison" : "Discard decisions") : "Close")) {
    review.reset();
    study.reset();
    study_report.reset();
    points.clear();
    VehicleScan{}.swap(scan);
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (!exported.empty()) {
    ImGui::SameLine();
    if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(exported.u8string().c_str());
    if (!quality.Inspecting()) ImGui::TextWrapped("%s", exported.u8string().c_str());
  }
  ImGui::EndPopup();
}
}

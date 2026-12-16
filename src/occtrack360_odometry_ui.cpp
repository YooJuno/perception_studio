#include "occtrack360_odometry_ui.hpp"

#include "content_digest.hpp"
#include "fusion_report_job.hpp"
#include "mapping_review_ui.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <imgui.h>
#include <iterator>
#include <map>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>
#include <vector>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Point = std::array<double,3>;
struct Result {
  fs::path file;
  PreparedSession recording;
  MappingReview metrics;
  std::map<std::string,double> times;
  std::map<std::string,std::string> failures;
  std::map<std::string,std::vector<Point>> paths;
  double duration;
};
FusionReportJob job;
std::optional<Result> result;
std::string error, selectedPath;

Result Read(const fs::path& file)
{
  std::ifstream stream(file);
  const auto data = Json::parse(stream);
  if (data.at("type") != "OccTrack360Odometry" || data.at("schema_version") != 1)
    throw std::runtime_error("Invalid KITTI-360 odometry report");
  const auto manifest = fs::u8path(data.at("manifest").get<std::string>());
  std::ifstream input(manifest,std::ios::binary);
  const std::string contents{std::istreambuf_iterator<char>(input),{}};
  if (ContentSha256(contents) != data.at("manifest_sha256"))
    throw std::runtime_error("The KITTI-360 recording changed. Run the comparison again.");
  auto recording = ReadPreparedSession(manifest);
  auto review = ReadMappingReview(file.parent_path() / "evaluation/summary.json",recording);
  auto paths = data.at("aligned_paths_m").get<std::map<std::string,std::vector<Point>>>();
  for (const auto& [name, points] : paths) {
    if (points.size() != review.common_frames || !std::all_of(points.begin(),points.end(),[](const auto& point) {
          return std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]);
        })) throw std::runtime_error("Invalid KITTI-360 trajectory plot for "+name);
  }
  if (!paths.count("Reference")) throw std::runtime_error("The KITTI-360 reference trajectory is missing");
  return {file,std::move(recording),std::move(review),data.at("mapping_seconds").get<std::map<std::string,double>>(),
          data.at("failures").get<std::map<std::string,std::string>>(),std::move(paths),
          data.at("recording_duration_s").get<double>()};
}

void LoadLatest(const fs::path& runs)
{
  fs::path latest;
  fs::file_time_type time{};
  std::error_code problem;
  for (const auto& entry : fs::directory_iterator(runs,problem)) {
    const auto file = entry.path() / "result/report.json";
    const auto modified = fs::last_write_time(file,problem);
    if (!problem && (latest.empty() || modified > time)) {
      latest = file;
      time = modified;
    }
  }
  if (!latest.empty()) result = Read(latest);
}

ImU32 PathColor(const std::string& name)
{
  if (name == "ICP") return IM_COL32(250,177,86,255);
  if (name == "GICP") return IM_COL32(100,213,165,255);
  if (name == "NDT") return IM_COL32(107,170,247,255);
  if (name == "KISS-ICP") return IM_COL32(210,153,243,255);
  return IM_COL32(231,237,248,255);
}

void DrawChart(const Result& review)
{
  ImGui::SetNextItemWidth(175.f);
  if (ImGui::BeginCombo("##Odometry paths",selectedPath.empty() ? "All trajectories" : selectedPath.c_str())) {
    if (ImGui::Selectable("All trajectories",selectedPath.empty())) selectedPath.clear();
    for (const auto& [name, points] : review.paths)
      if (name != "Reference" && ImGui::Selectable(name.c_str(),selectedPath == name)) selectedPath = name;
    ImGui::EndCombo();
  }
  for (const auto& [name,points] : review.paths) {
    if (name != "Reference" && !selectedPath.empty() && name != selectedPath) continue;
    SameLineIfFits(name.c_str());
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(PathColor(name)),"%s",name.c_str());
  }
  const auto& reference = review.paths.at("Reference");
  Point minimum=reference.front(), maximum=minimum;
  for (const auto& [name, points] : review.paths)
    for (const auto& point : points)
      for (std::size_t axis = 0; axis < minimum.size(); ++axis) {
        minimum[axis] = std::min(minimum[axis],point[axis]);
        maximum[axis] = std::max(maximum[axis],point[axis]);
      }
  const ImVec2 area{ImGui::GetContentRegionAvail().x,ImGui::GetMainViewport()->WorkSize.y*.32f};
  if (area.x < 40 || area.y < 40) return;
  ImGui::InvisibleButton("##Odometry chart",area);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const double scale = std::min((area.x-32)/std::max(.1,maximum[1]-minimum[1]),
                                (area.y-32)/std::max(.1,maximum[0]-minimum[0]));
  const double cx = .5*(minimum[0]+maximum[0]), cy = .5*(minimum[1]+maximum[1]);
  const auto project = [&](const Point& p) {
    return ImVec2{.5f*(low.x+high.x)-static_cast<float>((p[1]-cy)*scale),
                  .5f*(low.y+high.y)-static_cast<float>((p[0]-cx)*scale)};
  };
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(low,high,IM_COL32(16,22,31,255));
  draw->PushClipRect(low,high,true);
  const auto path = [&](const std::vector<Point>& points, ImU32 color, float width) {
    std::vector<ImVec2> line;
    line.reserve(points.size());
    std::transform(points.begin(),points.end(),std::back_inserter(line),project);
    draw->AddPolyline(line.data(),static_cast<int>(line.size()),color,ImDrawFlags_None,width);
  };
  path(reference,PathColor("Reference"),4.4f);
  for (const auto& [name,points] : review.paths) {
    if (name != "Reference" && (selectedPath.empty() || selectedPath == name)) path(points,PathColor(name),1.8f);
  }
  draw->AddCircleFilled(project(reference.front()),4.f,PathColor("Reference"));
  draw->PopClipRect();
}
}

void PollOccTrack360Odometry()
{
  try {
    if (const auto file = job.Poll()) {
      result = Read(*file);
      selectedPath.clear();
    }
  } catch (const std::exception& problem) { error = problem.what(); }
}

std::optional<OccTrack360OdometrySelection> DrawOccTrack360Odometry(const fs::path& home, bool busy)
{
  constexpr auto title = "KITTI-360 LiDAR odometry";
  const auto runs = home / "occtrack360/odometry-runs";
  SameLineIfFits("Compare odometry…");
  ImGui::BeginDisabled(home.empty());
  if (ImGui::SmallButton("Compare odometry…")) {
    try { if (!result && !job.Active()) LoadLatest(runs); }
    catch (const std::exception& problem) { error = problem.what(); }
    ImGui::OpenPopup(title);
  }
  ImGui::EndDisabled();
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Always,{.5f,.5f});
  const float width = std::min(viewport->WorkSize.x-26,760.f);
  ImGui::SetNextWindowSizeConstraints({width,0.f},{width,viewport->WorkSize.y-26});
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return {};
  std::optional<OccTrack360OdometrySelection> selection;
  if (result) ImGui::TextDisabled("Drive 06  ·  %zu consecutive scans  ·  %.1f s",result->recording.frames.size(),result->duration);
  else ImGui::TextDisabled("Drive 06  ·  141 consecutive scans  ·  Approx. 263 MB download");
  if (job.Active()) {
    const auto progress = job.SurroundProgress();
    ImGui::TextUnformatted(progress.empty() ? "Preparing the LiDAR recording…" : progress.c_str());
    SameLineIfFits("Cancel");
    if (ImGui::Button("Cancel")) job.Cancel();
  } else if (ImGui::Button(result ? "Compare again" : "Compare LiDAR odometry")) {
    try { job.StartOccTrack360Odometry(home,runs); error.clear(); }
    catch (const std::exception& problem) { error = problem.what(); }
  }
  if (result) {
    DrawMappingMetrics(result->metrics,"KITTI-360 recorded poses",&result->times);
    DrawChart(*result);
    for (const auto& [method, failure] : result->failures)
      ImGui::TextWrapped("%s  %s",method.c_str(),failure.c_str());
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Open LiDAR recording…")) selection = OccTrack360OdometrySelection{result->recording.manifest,{}};
    if (ImGui::TreeNode("Largest position errors")) {
      for (const auto& method : result->metrics.methods) {
        if (method.frames.empty()) continue;
        const auto& worst = method.frames.front();
        const auto& row = result->recording.frames.at(worst.index);
        if (ImGui::SmallButton((method.name+" · scan "+row.token).c_str()))
          selection = OccTrack360OdometrySelection{result->recording.manifest,row.token};
        SameLineIfFits("0.000 m");
        ImGui::TextDisabled("%.3f m",worst.position_error_m);
      }
      ImGui::TreePop();
    }
    ImGui::EndDisabled();
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close") || selection) ImGui::CloseCurrentPopup();
  ImGui::EndPopup();
  return selection;
}

void ReleaseOccTrack360Odometry()
{
  job.Cancel();
  result.reset();
  selectedPath.clear();
}
}

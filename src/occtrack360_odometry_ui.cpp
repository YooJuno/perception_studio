#include "occtrack360_odometry_ui.hpp"

#include "content_digest.hpp"
#include "fusion_report_job.hpp"
#include "mapping_review_ui.hpp"
#include "occtrack360_odometry_map_ui.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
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
  std::map<std::string,fs::path> maps;
  double duration;
};
FusionReportJob job;
std::optional<Result> result;
std::string error, selectedPath, mapMethod;
enum class ResultView { Trajectories, Error, Map };
ResultView view = ResultView::Trajectories;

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
  std::map<std::string,fs::path> maps;
  for (const auto& [name, model] : data.at("models").items()) {
    const auto folder = fs::u8path(model.at("trajectory_csv").get<std::string>()).parent_path().filename();
    const auto path = file.parent_path() / "maps" / folder / "map.pcd";
    if (fs::is_regular_file(path)) maps.emplace(name,path);
  }
  return {file,std::move(recording),std::move(review),data.at("mapping_seconds").get<std::map<std::string,double>>(),
          data.at("failures").get<std::map<std::string,std::string>>(),std::move(paths),std::move(maps),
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

void DrawLegend(const Result& review, bool errors)
{
  ImGui::SetNextItemWidth(175.f);
  constexpr auto all = "All methods";
  if (ImGui::BeginCombo("##Odometry paths",selectedPath.empty() ? all : selectedPath.c_str())) {
    if (ImGui::Selectable(all,selectedPath.empty())) selectedPath.clear();
    for (const auto& [name, points] : review.paths)
      if (name != "Reference" && ImGui::Selectable(name.c_str(),selectedPath == name)) selectedPath = name;
    ImGui::EndCombo();
  }
  for (const auto& [name,points] : review.paths) {
    if (errors && name == "Reference") continue;
    if (name != "Reference" && !selectedPath.empty() && name != selectedPath) continue;
    SameLineIfFits(name.c_str());
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(PathColor(name)),"%s",name.c_str());
  }
}

void DrawChart(const Result& review)
{
  DrawLegend(review,false);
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

double Distance(const Point& a, const Point& b)
{
  return std::hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]);
}

void DrawErrors(const Result& review)
{
  DrawLegend(review,true);
  const auto& reference = review.paths.at("Reference");
  std::vector<double> distance(reference.size(),0.);
  for (std::size_t index = 1; index < reference.size(); ++index)
    distance[index] = distance[index-1]+Distance(reference[index],reference[index-1]);
  double largest = .1;
  for (const auto& [name, points] : review.paths)
    for (std::size_t index = 0; index < points.size(); ++index)
      largest = std::max(largest,Distance(points[index],reference[index]));
  const ImVec2 area{ImGui::GetContentRegionAvail().x,ImGui::GetMainViewport()->WorkSize.y*.32f};
  if (area.x < 100 || area.y < 60) return;
  ImGui::InvisibleButton("##Odometry error by distance",area);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(low,high,IM_COL32(16,22,31,255));
  draw->PushClipRect(low,high,true);
  const ImVec2 corner{low.x+59.f,high.y-29.f};
  const float right = high.x-26.f, top = low.y+19.f;
  const double rounded = std::ceil(largest*10.)/10.;
  const double pathLength = std::max(distance.back(),.1);
  for (int mark = 0; mark <= 4; ++mark) {
    const float y = corner.y-(corner.y-top)*mark/4.f;
    draw->AddLine({corner.x,y},{right,y},IM_COL32(55,68,83,255));
    char label[28];
    std::snprintf(label,sizeof(label),"%.2f m",rounded*mark/4.);
    draw->AddText({low.x+6.f,y-7.f},IM_COL32(178,193,211,255),label);
  }
  draw->AddText({corner.x,corner.y+7.f},IM_COL32(178,193,211,255),"0 m");
  char end[28];
  std::snprintf(end,sizeof(end),"%.0f m",distance.back());
  draw->AddText({right-ImGui::CalcTextSize(end).x,corner.y+7.f},IM_COL32(178,193,211,255),end);
  for (const auto& [name, points] : review.paths) {
    if (name == "Reference" || (!selectedPath.empty() && selectedPath != name)) continue;
    std::vector<ImVec2> line;
    line.reserve(points.size());
    for (std::size_t index = 0; index < points.size(); ++index) {
      const double error = Distance(points[index],reference[index]);
      line.push_back({corner.x+static_cast<float>((right-corner.x)*distance[index]/pathLength),
                      corner.y-static_cast<float>((corner.y-top)*error/rounded)});
    }
    draw->AddPolyline(line.data(),static_cast<int>(line.size()),PathColor(name),ImDrawFlags_None,1.8f);
  }
  draw->PopClipRect();
  ImGui::TextDisabled("Aligned position error along the recorded path");
}

void DrawResultView(const Result& review)
{
  if (ImGui::RadioButton("Trajectories",view == ResultView::Trajectories)) view = ResultView::Trajectories;
  ImGui::SameLine();
  if (ImGui::RadioButton("Position error",view == ResultView::Error)) view = ResultView::Error;
  if (!review.maps.empty()) {
    ImGui::SameLine();
    if (ImGui::RadioButton("3D map",view == ResultView::Map)) view = ResultView::Map;
  }
  if (view == ResultView::Error) {
    DrawErrors(review);
    return;
  }
  if (view != ResultView::Map || review.maps.empty()) {
    DrawChart(review);
    return;
  }
  if (!review.maps.count(mapMethod)) {
    const auto best = std::min_element(review.metrics.methods.begin(),review.metrics.methods.end(),[](const auto& a, const auto& b) {
      return a.rmse_m < b.rmse_m;
    });
    mapMethod = best != review.metrics.methods.end() && review.maps.count(best->name) ? best->name : review.maps.begin()->first;
  }
  ImGui::SetNextItemWidth(132.f);
  if (ImGui::BeginCombo("##Mapped method",mapMethod.c_str())) {
    for (const auto& [name,path] : review.maps)
      if (ImGui::Selectable(name.c_str(),mapMethod == name)) mapMethod = name;
    ImGui::EndCombo();
  }
  const auto track = review.file.parent_path() / "evaluation" / ("estimate-"+mapMethod+".tum");
  try { DrawOccTrack360OdometryMap(review.maps.at(mapMethod),track,ImGui::GetMainViewport()->WorkSize.y*.37f); }
  catch (const std::exception& problem) { ImGui::TextWrapped("%s",problem.what()); }
}
}

void PollOccTrack360Odometry()
{
  try {
    if (const auto file = job.Poll()) {
      result = Read(*file);
      selectedPath.clear();
      mapMethod.clear();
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
    DrawResultView(*result);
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
  mapMethod.clear();
  view = ResultView::Trajectories;
  ReleaseOccTrack360OdometryMap();
}
}

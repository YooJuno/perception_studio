#include "occtrack360_ui.hpp"
#include "occtrack360_sensor_ui.hpp"

#include "fusion_report_job.hpp"
#include "label_scene_viewport.hpp"
#include "perception/workspace.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <imgui.h>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace render = studio::render;
using Json = nlohmann::json;
constexpr render::Camera initial{{20.,0.,-.3},.55f,.65f,67.f,false};
constexpr std::size_t recordSize = 10;

struct Frame {
  fs::path file;
  int source;
  int capture;
  double time;
  std::size_t count;
  std::optional<std::array<double,16>> worldFromVelodyne;
};

struct Track {
  std::uint32_t id;
  std::string name;
  std::vector<int> frames;
  std::vector<std::array<double,3>> worldPositions;
};

struct Class {
  std::string name;
  render::Color color;
};

struct Recording {
  fs::path folder;
  float voxel;
  std::array<float,3> origin;
  std::vector<Frame> frames;
  std::vector<Track> tracks;
  std::unordered_map<unsigned,Class> classes;
  bool hasWorldPoses{};
};

struct Voxel {
  unsigned char x, y, z, flags;
  unsigned label;
  std::uint32_t track;
};

FusionReportJob job;
std::optional<Recording> recording;
std::string error;
bool show{}, playing{}, onlyTrack{}, trail{true}, fixedFrame{};
int frame{}, loadedFrame{-1}, selectedTrack{-1}, visibility{};
double playClock{}, playTime{};
ImGuiTextFilter trackFilter;
std::vector<Voxel> voxels;
std::size_t visibleVoxels{}, shownPositions{};
render::Scene scene;
render::Camera camera = initial;
render::Camera fixedCamera;
std::unique_ptr<render::Renderer> renderer;

studio::Vec3 SensorPosition(const std::array<double,16>& pose)
{
  return {pose[3],pose[7],pose[11]};
}

studio::Vec3 TransformPoint(const std::array<double,16>& pose, studio::Vec3 p)
{
  return {pose[0]*p.x+pose[1]*p.y+pose[2]*p.z+pose[3],
          pose[4]*p.x+pose[5]*p.y+pose[6]*p.z+pose[7],
          pose[8]*p.x+pose[9]*p.y+pose[10]*p.z+pose[11]};
}

render::Camera FitFixedView(const Recording& input)
{
  const auto origin = SensorPosition(*input.frames.front().worldFromVelodyne);
  auto lower = studio::Vec3{}, upper = studio::Vec3{};
  for (const auto& view : input.frames) {
    const auto& pose = *view.worldFromVelodyne;
    for (const double x : {0.,51.2}) {
      for (const double y : {-25.6,25.6}) {
        const auto point = render::Sub(TransformPoint(pose,{x,y,0.}),origin);
        lower = {std::min(lower.x,point.x),std::min(lower.y,point.y),std::min(lower.z,point.z)};
        upper = {std::max(upper.x,point.x),std::max(upper.y,point.y),std::max(upper.z,point.z)};
      }
    }
  }
  const auto center = render::Scale(render::Add(lower,upper),.5);
  const auto extent = std::max(upper.x-lower.x, upper.y-lower.y);
  return {center,.55f,.65f,static_cast<float>(extent*1.05),true};
}

Recording ReadRecording(const fs::path& file)
{
  if (fs::file_size(file) > 8*1024*1024) throw std::runtime_error("The OccTrack360 index is too large");
  std::ifstream input(file);
  const auto data = Json::parse(input);
  if (data.at("type") != "OccTrack360" || data.at("schema_version") != 2 || data.at("record_bytes") != recordSize)
    throw std::runtime_error("Prepare drive 06 again to use the published capture index");
  Recording result{file.parent_path(), data.at("voxel_m").get<float>(), data.at("origin_m").get<std::array<float,3>>()};
  if (result.voxel != .2f || result.origin != std::array<float,3>{0.f,-25.6f,-2.f})
    throw std::runtime_error("Unexpected OccTrack360 grid geometry");
  for (const auto& [key, label] : data.at("classes").items()) {
    const auto color = label.at("rgb").get<std::array<unsigned char,3>>();
    result.classes.emplace(std::stoul(key), Class{label.at("name").get<std::string>(),
                                                  {color[0]/255.f,color[1]/255.f,color[2]/255.f,1.f}});
  }
  double previous = -1.;
  for (const auto& item : data.at("frames")) {
    const auto path = fs::u8path(item.at("file").get<std::string>());
    const auto count = item.at("voxels").get<std::size_t>();
    const auto time = item.at("time_s").get<double>();
    if (path.filename() != path || path.extension() != ".voxels" || !std::isfinite(time) || time < 0 ||
        time <= previous || count > 256*256*32)
      throw std::runtime_error("Invalid frame in the OccTrack360 index");
    std::optional<std::array<double,16>> world;
    if (item.contains("world_from_velodyne")) {
      world = item.at("world_from_velodyne").get<std::array<double,16>>();
      if (!std::all_of(world->begin(),world->end(),[](double value) { return std::isfinite(value); }))
        throw std::runtime_error("Invalid Velodyne pose in the OccTrack360 index");
    }
    result.frames.push_back({path,item.at("recorded_frame").get<int>(),item.at("capture_frame").get<int>(),time,count,world});
    previous = time;
  }
  if (result.frames.empty()) throw std::runtime_error("The OccTrack360 recording has no frames");
  result.hasWorldPoses = std::all_of(result.frames.begin(),result.frames.end(),
                                   [](const auto& view) { return view.worldFromVelodyne.has_value(); });
  for (const auto& item : data.at("tracks")) {
    auto frames = item.at("frames").get<std::vector<int>>();
    if (frames.empty() || !std::is_sorted(frames.begin(),frames.end()) || frames.front() < 0 ||
        static_cast<std::size_t>(frames.back()) >= result.frames.size())
      throw std::runtime_error("Invalid track interval in the OccTrack360 index");
    const auto& type = result.classes.at(item.at("class_id").get<unsigned>());
    const auto id = item.at("id").get<std::uint32_t>();
    std::vector<std::array<double,3>> positions;
    if (item.contains("world_positions_m")) {
      positions = item.at("world_positions_m").get<std::vector<std::array<double,3>>>();
      if (positions.size() != frames.size()) throw std::runtime_error("OccTrack360 trajectory length differs from the track interval");
    }
    result.tracks.push_back({id,type.name + " #" + std::to_string(id),std::move(frames),std::move(positions)});
  }
  return result;
}

void LoadRecording(const fs::path& file)
{
  recording = ReadRecording(file);
  frame = 0;
  loadedFrame = selectedTrack = -1;
  playing = onlyTrack = fixedFrame = false;
  visibility = 0;
  camera = initial;
  if (recording->hasWorldPoses) fixedCamera = FitFixedView(*recording);
  trackFilter.Clear();
  error.clear();
}

fs::path Latest(const fs::path& runs)
{
  fs::path latest;
  fs::file_time_type time{};
  std::error_code problem;
  for (const auto& run : fs::directory_iterator(runs, problem)) {
    const auto path = run.path() / "result/report.json";
    const auto modified = fs::last_write_time(path, problem);
    if (!problem && (latest.empty() || modified > time)) {
      latest = path;
      time = modified;
    }
  }
  return latest;
}

std::uint32_t ReadUnsigned(const unsigned char* bytes, std::size_t count)
{
  std::uint32_t value{};
  for (std::size_t i = 0; i < count; ++i) value |= std::uint32_t(bytes[i]) << (8*i);
  return value;
}

void ReadVoxels(const Recording& input, int index)
{
  const auto& view = input.frames.at(index);
  const auto path = input.folder / view.file;
  std::vector<unsigned char> bytes(view.count*recordSize);
  std::ifstream source(path, std::ios::binary);
  if (fs::file_size(path) != bytes.size() || !source.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
    throw std::runtime_error("OccTrack360 frame file is missing data. Prepare the recording again.");
  voxels.clear();
  voxels.reserve(view.count);
  for (std::size_t offset = 0; offset < bytes.size(); offset += recordSize) {
    const auto* entry = bytes.data()+offset;
    const auto label = ReadUnsigned(entry+3,2);
    if (entry[2] >= 32 || entry[9] > 15 || input.classes.find(label) == input.classes.end())
      throw std::runtime_error("Invalid voxel in the prepared OccTrack360 frame");
    voxels.push_back({entry[0],entry[1],entry[2],entry[9],label,ReadUnsigned(entry+5,4)});
  }
  loadedFrame = index;
}

studio::Vec3 InSensorFrame(const std::array<double,16>& pose, const std::array<double,3>& world)
{
  const double x = world[0]-pose[3], y = world[1]-pose[7], z = world[2]-pose[11];
  return {pose[0]*x+pose[4]*y+pose[8]*z,pose[1]*x+pose[5]*y+pose[9]*z,pose[2]*x+pose[6]*y+pose[10]*z};
}

void AddTrail(const Recording& input, const Track& track)
{
  const auto& current = input.frames.at(frame);
  if (!current.worldFromVelodyne || track.worldPositions.empty()) return;
  constexpr render::Color color{1.f,.91f,.42f,1.f};
  studio::Vec3 previous{};
  int previousFrame = -2;
  for (std::size_t index = 0; index < track.frames.size() && track.frames[index] <= frame; ++index) {
    const int observed = track.frames[index];
    const auto& world = track.worldPositions[index];
    const auto point = fixedFrame
        ? render::Sub({world[0],world[1],world[2]},SensorPosition(*input.frames.front().worldFromVelodyne))
        : InSensorFrame(*current.worldFromVelodyne,world);
    if (observed == previousFrame+1 && input.frames[observed].time-input.frames[previousFrame].time <= 1.2)
      render::Line(scene,previous,point,color);
    scene.points.push_back(render::V(point,color));
    previous = point;
    previousFrame = observed;
    ++shownPositions;
  }
}

void AddSensorPath(const Recording& input, studio::Vec3 origin, const std::array<double,16>& pose)
{
  constexpr render::Color pathColor{.51f,.78f,.96f,1.f};
  constexpr render::Color sensorColor{.23f,.86f,1.f,1.f};
  studio::Vec3 previous{};
  for (int index = 1; index <= frame; ++index) {
    const auto point = render::Sub(SensorPosition(*input.frames[index].worldFromVelodyne),origin);
    render::Line(scene,previous,point,pathColor);
    previous = point;
  }
  render::Triangle(scene,TransformPoint(pose,{3.6,0.,.35}),TransformPoint(pose,{-1.4,1.65,.35}),
                   TransformPoint(pose,{-1.4,-1.65,.35}),sensorColor);
}

void UpdateScene(const Recording& input)
{
  static int prevTrack{-2}, prevVisibility{-1};
  static bool prevOnly{}, prevTrail{}, prevFixed{};
  if (loadedFrame == frame && prevTrack == selectedTrack && prevVisibility == visibility &&
      prevOnly == onlyTrack && prevTrail == trail && prevFixed == fixedFrame) return;
  if (loadedFrame != frame) ReadVoxels(input,frame);
  prevTrack = selectedTrack;
  prevVisibility = visibility;
  prevOnly = onlyTrack;
  prevTrail = trail;
  prevFixed = fixedFrame;
  const unsigned mask = visibility > 0 ? 1U << (visibility-1) : 0;
  const auto focused = selectedTrack < 0 ? 0 : input.tracks.at(selectedTrack).id;
  studio::Vec3 origin{};
  std::array<double,16> pose{};
  if (fixedFrame) {
    origin = SensorPosition(*input.frames.front().worldFromVelodyne);
    pose = *input.frames.at(frame).worldFromVelodyne;
    pose[3] -= origin.x;
    pose[7] -= origin.y;
    pose[11] -= origin.z;
  }
  scene.points.clear();
  scene.lines.clear();
  scene.triangles.clear();
  scene.points.reserve(voxels.size());
  for (const auto& voxel : voxels) {
    const bool chosen = focused && voxel.track == focused;
    if ((mask && !(voxel.flags & mask)) || (onlyTrack && focused && !chosen)) continue;
    const auto position = studio::Vec3{input.origin[0]+(voxel.x+.5f)*input.voxel,
                                       input.origin[1]+(voxel.y+.5f)*input.voxel,
                                       input.origin[2]+(voxel.z+.5f)*input.voxel};
    auto color = input.classes.at(voxel.label).color;
    if (chosen) color = {1.f,.91f,.42f,1.f};
    else if (focused) color = {.3f*color.r,.3f*color.g,.3f*color.b,1.f};
    scene.points.push_back(render::V(fixedFrame ? TransformPoint(pose,position) : position,color));
  }
  visibleVoxels = scene.points.size();
  shownPositions = 0;
  if (trail && selectedTrack >= 0) AddTrail(input,input.tracks.at(selectedTrack));
  if (fixedFrame) AddSensorPath(input,origin,pose);
  else render::Line(scene,{0,0,0},{3,0,0},{.96f,.36f,.32f,1});
  ++scene.revision;
}

void SeekTrack(const Recording& data)
{
  const char* preview = selectedTrack < 0 ? "All instances" : data.tracks.at(selectedTrack).name.c_str();
  ImGui::SetNextItemWidth(155.f);
  if (ImGui::BeginCombo("##OccTrack360 instance",preview)) {
    trackFilter.Draw("##Find ID",165.f);
    if (ImGui::Selectable("All instances",selectedTrack < 0)) selectedTrack = -1;
    for (std::size_t i = 0; i < data.tracks.size(); ++i) {
      const auto& track = data.tracks[i];
      if (trackFilter.PassFilter(track.name.c_str()) && ImGui::Selectable(track.name.c_str(),static_cast<int>(i) == selectedTrack)) {
        selectedTrack = static_cast<int>(i);
        if (!std::binary_search(track.frames.begin(),track.frames.end(),frame)) {
          const auto next = std::lower_bound(track.frames.begin(),track.frames.end(),frame);
          frame = next == track.frames.end() ? track.frames.front() : *next;
          playing = false;
        }
      }
    }
    ImGui::EndCombo();
  }
  if (selectedTrack < 0) return;
  const auto& selected = data.tracks.at(selectedTrack);
  const auto& times = selected.frames;
  SameLineIfFits("Selected only");
  ImGui::Checkbox("Selected only",&onlyTrack);
  SameLineIfFits("Next observation");
  if (ImGui::SmallButton("Next observation")) {
    const auto next = std::upper_bound(times.begin(),times.end(),frame);
    frame = next == times.end() ? times.front() : *next;
    playing = false;
  }
  SameLineIfFits("000 recorded observations");
  ImGui::TextDisabled("%zu observed frames",times.size());
  if (!selected.worldPositions.empty()) {
    SameLineIfFits("Track trail");
    ImGui::Checkbox("Track trail",&trail);
    ImGui::SetItemTooltip("The trail uses observed voxel bounds and the matched KITTI-360 poses.");
  }
}

void DrawRecording(const Recording& data, ImGuiViewport* viewport, const fs::path& home)
{
  if (ImGui::Button(playing ? "Pause" : "Play")) {
    playing = !playing;
    if (playing && frame == int(data.frames.size())-1) frame = 0;
    playClock = ImGui::GetTime();
    playTime = data.frames.at(frame).time;
  }
  if (playing) {
    const auto seconds = playTime+ImGui::GetTime()-playClock;
    const auto next = std::upper_bound(data.frames.begin(),data.frames.end(),seconds,
                                      [](double time, const Frame& item) { return time < item.time; });
    frame = std::max(0,static_cast<int>(next-data.frames.begin())-1);
    if (next == data.frames.end()) playing = false;
  }
  SameLineIfFits("0000000000000000000000");
  ImGui::SetNextItemWidth(208.f);
  int ordinal = frame+1;
  const auto format = "%d / " + std::to_string(data.frames.size());
  if (ImGui::SliderInt("##OccTrack360 frame",&ordinal,1,static_cast<int>(data.frames.size()),format.c_str(),ImGuiSliderFlags_AlwaysClamp)) {
    playing = false;
    frame = ordinal-1;
  }
  SameLineIfFits("Drive 06 · Scan 000000");
  ImGui::Text("Drive 06 · Scan %06d · %.1f s",data.frames.at(frame).source,data.frames.at(frame).time);
  ImGui::SetItemTooltip("Original KITTI-360 capture %010d", data.frames.at(frame).capture);
  if (data.hasWorldPoses) {
    SameLineIfFits("Fixed frame");
    ImGui::Checkbox("Fixed frame",&fixedFrame);
    ImGui::SetItemTooltip("Keep the scene in KITTI-360 world coordinates and move the LiDAR pose.");
  }
  constexpr const char* views[]{"All labelled voxels", "Camera-visible voxels", "Left fisheye frustum", "Right fisheye frustum", "Front camera frustum"};
  ImGui::SetNextItemWidth(174.f);
  ImGui::Combo("##OccTrack360 visibility",&visibility,views,IM_ARRAYSIZE(views));
  SameLineIfFits("00000000000000000000");
  SeekTrack(data);
  SameLineIfFits("Top view");
  auto& viewCamera = fixedFrame ? fixedCamera : camera;
  ImGui::Checkbox("Top view",&viewCamera.top);
  UpdateScene(data);
  if (!renderer) renderer = render::CreateOpenGLRenderer();
  DrawLabelSceneViewport(*renderer,scene,viewCamera,{ImGui::GetContentRegionAvail().x,viewport->WorkSize.y*.57f});
  if (shownPositions) ImGui::TextDisabled("%zu voxels shown  ·  %zu observed positions",visibleVoxels,shownPositions);
  else ImGui::TextDisabled("%zu voxels shown  ·  20 cm cells",visibleVoxels);
  SameLineIfFits("Camera + LiDAR…");
  ImGui::BeginDisabled(playing || home.empty());
  const auto track = selectedTrack < 0 ? 0U : data.tracks.at(selectedTrack).id;
  DrawOccTrack360Sensors(home,data.frames.at(frame).source,track);
  ImGui::EndDisabled();
}
}

void OpenOccTrack360() { show = true; }

void DrawOccTrack360(const fs::path& home)
{
  PollOccTrack360Sensors();
  constexpr auto title = "OccTrack360 occupancy tracking";
  try {
    if (const auto file = job.Poll()) LoadRecording(*file);
    if (show && !recording && !home.empty()) {
      const auto file = Latest(home / "occtrack360/runs");
      if (!file.empty()) LoadRecording(file);
    }
  } catch (const std::exception& problem) { error = problem.what(); }
  if (std::exchange(show,false)) ImGui::OpenPopup(title);
  const auto viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetCenter(),ImGuiCond_Appearing,{.5f,.5f});
  ImGui::SetNextWindowSize({std::min(viewport->WorkSize.x-25,940.f),0},ImGuiCond_Appearing);
  if (!ImGui::BeginPopupModal(title,nullptr,ImGuiWindowFlags_AlwaysAutoResize)) return;
  const bool missingTrail = recording && !recording->hasWorldPoses;
  if (job.Active()) {
    const auto progress = job.SurroundProgress();
    ImGui::TextUnformatted(progress.empty() ? "Preparing the drive…" : progress.c_str());
    SameLineIfFits("Cancel");
    if (ImGui::Button("Cancel")) job.Cancel();
  } else if (!recording || !error.empty() || missingTrail) {
    if (!recording) ImGui::TextDisabled("KITTI-360 drive 06  ·  96 labelled frames  ·  Approx. 23 MB download");
    ImGui::BeginDisabled(home.empty());
    if (ImGui::Button(missingTrail ? "Prepare track trails" : "Prepare drive 06")) {
      try { job.StartOccTrack360(home); error.clear(); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
  }
  if (recording && !job.Active()) {
    try { DrawRecording(*recording,viewport,home); }
    catch (const std::exception& problem) { error = problem.what(); }
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close")) {
    playing = false;
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndPopup();
}

void ReleaseOccTrack360()
{
  job.Cancel();
  ReleaseOccTrack360Sensors();
  renderer.reset();
  voxels.clear();
  scene = {};
  recording.reset();
}
}

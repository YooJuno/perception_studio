#include "occtrack360_ui.hpp"
#include "perception/runtime_paths.hpp"
#include "occtrack360_ground_map_ui.hpp"
#include "occtrack360_point_export_ui.hpp"
#include "occtrack360_sensor_ui.hpp"
#include "occtrack360_static_map.hpp"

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
#include <unordered_set>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace render = studio::render;
using Json = nlohmann::json;
constexpr render::Camera initial{{20.,0.,-.3},.55f,.65f,67.f,false};
constexpr std::size_t recordSize = 10;
struct Drive {
  int id;
  const char* name;
  const char* scene;
  const char* cache;
  const char* summary;
};
constexpr Drive drives[]{
  {6,"Drive 06","2013_05_28_drive_0006_sync","runs","96 labelled frames  ·  Approx. 23 MB download"},
  {9,"Drive 09","2013_05_28_drive_0009_sync","drive-0009/runs","240 labelled frames  ·  Approx. 59 MB download"}
};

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
  std::unordered_set<std::uint32_t> trackIds;
  std::vector<int> rawFrames, cameraLidarFrames;
  std::vector<OccTrack360CameraFrame> cameraFrames;
  bool hasWorldPoses{};
};

struct Voxel {
  unsigned char x, y, z, flags;
  unsigned label;
  std::uint32_t track;
};

FusionReportJob job;
OccTrack360StaticMap staticMap;
std::optional<Recording> recording;
std::string error;
enum class ViewMode { Lidar, Fixed, StaticMap };
ViewMode mode = ViewMode::Lidar;
bool show{}, playing{}, onlyTrack{}, trail{true};
int frame{}, loadedFrame{-1}, selectedTrack{-1}, visibility{}, chosenDrive{};
double playClock{}, playTime{};
ImGuiTextFilter trackFilter;
std::vector<Voxel> voxels;
std::size_t visibleVoxels{}, shownPositions{}, shownMapCells{};
render::Scene scene;
render::Camera camera = initial;
render::Camera fixedCamera;
float fixedMaxDistance = 240.f;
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

Recording ReadRecording(const fs::path& file, const Drive& drive)
{
  if (fs::file_size(file) > 8*1024*1024) throw std::runtime_error("The OccTrack360 index is too large");
  std::ifstream input(file);
  const auto data = Json::parse(input);
  if (data.at("type") != "OccTrack360" || data.at("schema_version") != 2 || data.at("record_bytes") != recordSize)
    throw std::runtime_error("Prepare the drive again to use the published capture index");
  if (data.at("scene") != drive.scene) throw std::runtime_error("The prepared recording belongs to a different drive");
  Recording result{file.parent_path(), data.at("voxel_m").get<float>(), data.at("origin_m").get<std::array<float,3>>()};
  if (result.voxel != .2f || result.origin != std::array<float,3>{0.f,-25.6f,-2.f})
    throw std::runtime_error("Unexpected OccTrack360 grid geometry");
  const auto catalogName = "occtrack360-drive"+std::to_string(drive.id)+"-sensors.json";
  std::ifstream catalogStream(perception::ToolsDirectory().parent_path() / "config" / catalogName);
  auto catalog = Json::object();
  if (catalogStream) catalog = Json::parse(catalogStream).at("frames");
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
    const int scan = item.at("recorded_frame").get<int>();
    const auto assets = catalog.find(std::to_string(scan));
    result.frames.push_back({path,scan,item.at("capture_frame").get<int>(),time,count,world});
    if (assets != catalog.end()) {
      const int ordinal = static_cast<int>(result.frames.size())-1;
      const bool raw = assets->contains("lidar");
      if (raw) result.rawFrames.push_back(ordinal+1);
      if (assets->contains("front") || assets->contains("left") || assets->contains("right")) {
        result.cameraFrames.push_back({ordinal,scan,raw});
        if (raw) result.cameraLidarFrames.push_back(ordinal+1);
      }
    }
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
    result.trackIds.insert(id);
  }
  return result;
}

void LoadRecording(const fs::path& file)
{
  recording = ReadRecording(file,drives[chosenDrive]);
  staticMap.Reset(file);
  frame = 0;
  loadedFrame = selectedTrack = -1;
  playing = onlyTrack = false;
  mode = ViewMode::Lidar;
  visibility = 0;
  camera = initial;
  if (recording->hasWorldPoses) {
    fixedCamera = FitFixedView(*recording);
    fixedMaxDistance = std::max(240.f,fixedCamera.distance*1.5f);
  }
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

void AddTrail(const Recording& input, const Track& track, bool fixedFrame)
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

void DrawTopViewPath(const Recording& input, const render::Camera& view)
{
  const auto low = ImGui::GetItemRectMin();
  const auto high = ImGui::GetItemRectMax();
  const ImVec2 center{.5f*(low.x+high.x),.5f*(low.y+high.y)};
  const double scale = (high.y-low.y)/(2.*view.distance*render::TopViewHalfHeightScale);
  const auto origin = SensorPosition(*input.frames.front().worldFromVelodyne);
  const auto project = [&](studio::Vec3 world) {
    const auto point = render::Sub(render::Sub(world,origin),view.target);
    return ImVec2{center.x-static_cast<float>(point.y*scale),center.y-static_cast<float>(point.x*scale)};
  };
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(low,high,true);
  std::vector<ImVec2> path;
  path.reserve(frame+1);
  for (int index = 0; index <= frame; ++index)
    path.push_back(project(SensorPosition(*input.frames[index].worldFromVelodyne)));
  if (path.size() > 1) {
    draw->AddPolyline(path.data(),static_cast<int>(path.size()),IM_COL32(10,17,26,230),ImDrawFlags_None,4.f);
    draw->AddPolyline(path.data(),static_cast<int>(path.size()),IM_COL32(126,215,255,255),ImDrawFlags_None,1.8f);
  }
  if (trail && selectedTrack >= 0) {
    const auto& selected = input.tracks.at(selectedTrack);
    int previous = -1;
    ImVec2 last{};
    for (std::size_t index = 0; index < selected.worldPositions.size() && selected.frames[index] <= frame; ++index) {
      const auto& position = selected.worldPositions[index];
      const auto point = project({position[0],position[1],position[2]});
      const int observed = selected.frames[index];
      if (previous >= 0 && observed == previous+1 && input.frames[observed].time-input.frames[previous].time <= 1.2)
        draw->AddLine(last,point,IM_COL32(255,235,111,255),1.8f);
      draw->AddCircleFilled(point,2.2f,IM_COL32(255,235,111,255));
      previous = observed;
      last = point;
    }
  }
  const auto& pose = *input.frames[frame].worldFromVelodyne;
  const double planar = std::hypot(pose[0],pose[4]);
  const auto position = path.back();
  if (planar > 1e-6) {
    const ImVec2 dir{static_cast<float>(-pose[4]/planar),static_cast<float>(-pose[0]/planar)};
    const ImVec2 tip{position.x+9.f*dir.x,position.y+9.f*dir.y};
    const ImVec2 left{position.x-5.f*dir.x-5.f*dir.y,position.y-5.f*dir.y+5.f*dir.x};
    const ImVec2 right{position.x-5.f*dir.x+5.f*dir.y,position.y-5.f*dir.y-5.f*dir.x};
    draw->AddTriangleFilled(tip,left,right,IM_COL32(79,220,255,255));
    draw->AddTriangle(tip,left,right,IM_COL32(8,25,38,255),1.25f);
  } else draw->AddCircleFilled(position,4.f,IM_COL32(79,220,255,255));
  draw->PopClipRect();
}

void UpdateScene(const Recording& input)
{
  static int prevTrack{-2}, prevVisibility{-1};
  static bool prevOnly{}, prevTrail{}, prevStatic{};
  static ViewMode prevMode = ViewMode::Lidar;
  const auto& background = staticMap.Background();
  const bool fixedFrame = mode != ViewMode::Lidar;
  const bool hasStatic = mode == ViewMode::StaticMap && !background.empty();
  if (loadedFrame == frame && prevTrack == selectedTrack && prevVisibility == visibility &&
      prevOnly == onlyTrack && prevTrail == trail && prevMode == mode && prevStatic == hasStatic) return;
  if (loadedFrame != frame) ReadVoxels(input,frame);
  prevTrack = selectedTrack;
  prevVisibility = visibility;
  prevOnly = onlyTrack;
  prevTrail = trail;
  prevMode = mode;
  prevStatic = hasStatic;
  const unsigned mask = mode != ViewMode::StaticMap && visibility > 0 ? 1U << (visibility-1) : 0;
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
  if (hasStatic && !(onlyTrack && focused)) scene.points.assign(background.begin(),background.end());
  shownMapCells = scene.points.size();
  scene.points.reserve(shownMapCells+voxels.size());
  for (const auto& voxel : voxels) {
    const bool chosen = focused && voxel.track == focused;
    if ((mask && !(voxel.flags & mask)) || (onlyTrack && focused && !chosen)) continue;
    if (hasStatic && !input.trackIds.count(voxel.track)) continue;
    const auto position = studio::Vec3{input.origin[0]+(voxel.x+.5f)*input.voxel,
                                       input.origin[1]+(voxel.y+.5f)*input.voxel,
                                       input.origin[2]+(voxel.z+.5f)*input.voxel};
    auto color = input.classes.at(voxel.label).color;
    if (chosen) color = {1.f,.91f,.42f,1.f};
    else if (focused) color = {.3f*color.r,.3f*color.g,.3f*color.b,1.f};
    scene.points.push_back(render::V(fixedFrame ? TransformPoint(pose,position) : position,color));
  }
  visibleVoxels = scene.points.size()-shownMapCells;
  shownPositions = 0;
  if (trail && selectedTrack >= 0) AddTrail(input,input.tracks.at(selectedTrack),fixedFrame);
  if (fixedFrame) AddSensorPath(input,origin,pose);
  else render::Line(scene,{0,0,0},{3,0,0},{.96f,.36f,.32f,1});
  ++scene.revision;
}

void OpenStaticMap(const Recording& data, const fs::path& home)
{
  const auto runs = home / "occtrack360/static-map-runs" / data.folder.parent_path().filename();
  staticMap.Open(runs,Latest(runs));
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

std::optional<OccTrack360OdometrySelection> DrawRecording(const Recording& data, ImGuiViewport* viewport, const fs::path& home,
                                                         bool busy)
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
  SameLineIfFits("Scan 000000 · 000.0 s");
  ImGui::Text("Scan %06d · %.1f s",data.frames.at(frame).source,data.frames.at(frame).time);
  ImGui::SetItemTooltip("Original KITTI-360 capture %010d", data.frames.at(frame).capture);
  if (data.hasWorldPoses) {
    SameLineIfFits("000000000000000");
    ImGui::SetNextItemWidth(132.f);
    constexpr const char* modes[]{"LiDAR frame","Fixed frame","Static map"};
    if (ImGui::BeginCombo("##OccTrack360 map view",modes[static_cast<int>(mode)])) {
      if (ImGui::Selectable(modes[0],mode == ViewMode::Lidar)) mode = ViewMode::Lidar;
      if (ImGui::Selectable(modes[1],mode == ViewMode::Fixed)) mode = ViewMode::Fixed;
      ImGui::BeginDisabled(home.empty());
      if (ImGui::Selectable(modes[2],mode == ViewMode::StaticMap)) {
        mode = ViewMode::StaticMap;
      }
      ImGui::EndDisabled();
      ImGui::EndCombo();
    }
  }
  if (mode != ViewMode::StaticMap) {
    constexpr const char* views[]{"All labelled voxels", "Camera-visible voxels", "Left fisheye frustum", "Right fisheye frustum", "Front camera frustum"};
    ImGui::SetNextItemWidth(174.f);
    ImGui::Combo("##OccTrack360 visibility",&visibility,views,IM_ARRAYSIZE(views));
    SameLineIfFits("00000000000000000000");
  } else if (!staticMap.Active() && staticMap.Background().empty() && staticMap.Error().empty()) {
    OpenStaticMap(data,home);
  }
  SeekTrack(data);
  SameLineIfFits("Top view");
  auto& viewCamera = mode == ViewMode::Lidar ? camera : fixedCamera;
  ImGui::Checkbox("Top view",&viewCamera.top);
  if (mode != ViewMode::Lidar) {
    SameLineIfFits("Center LiDAR");
    if (ImGui::SmallButton("Center LiDAR")) {
      const auto current = SensorPosition(*data.frames[frame].worldFromVelodyne);
      viewCamera.target = render::Sub(current,SensorPosition(*data.frames.front().worldFromVelodyne));
      viewCamera.distance = std::min(viewCamera.distance,95.f);
    }
    ImGui::SetItemTooltip("Center the view at the LiDAR position for this scan.");
  }
  if (mode == ViewMode::Fixed && drives[chosenDrive].id == 6) {
    if (const auto selection = DrawOccTrack360Odometry(home,busy)) return selection;
  }
  UpdateScene(data);
  if (!renderer) renderer = render::CreateOpenGLRenderer();
  DrawLabelSceneViewport(*renderer,scene,viewCamera,{ImGui::GetContentRegionAvail().x,viewport->WorkSize.y*.57f},
                         mode == ViewMode::Lidar ? 240.f : fixedMaxDistance);
  if (mode != ViewMode::Lidar && viewCamera.top && ImGui::IsItemVisible()) DrawTopViewPath(data,viewCamera);
  if (shownMapCells) ImGui::TextDisabled("%zu static cells  ·  %zu tracked voxels",shownMapCells,visibleVoxels);
  else if (shownPositions) ImGui::TextDisabled("%zu voxels shown  ·  %zu observed positions",visibleVoxels,shownPositions);
  else ImGui::TextDisabled("%zu voxels shown  ·  20 cm cells",visibleVoxels);
  SameLineIfFits("Camera + LiDAR…");
  ImGui::BeginDisabled(playing || home.empty() || data.cameraFrames.empty());
  const auto track = selectedTrack < 0 ? 0U : data.tracks.at(selectedTrack).id;
  DrawOccTrack360Sensors(home,drives[chosenDrive].id,frame,data.cameraFrames,track);
  ImGui::EndDisabled();
  if (data.hasWorldPoses)
    DrawOccTrack360PointExport(home,data.folder / "report.json",frame+1,static_cast<int>(data.frames.size()),
                               data.rawFrames,data.cameraLidarFrames);
  if (mode == ViewMode::StaticMap) {
    if (staticMap.Active()) ImGui::TextDisabled("Building the static map…");
    else if (!staticMap.Error().empty()) {
      ImGui::TextWrapped("%s",staticMap.Error().c_str());
      if (ImGui::SmallButton("Retry static map")) OpenStaticMap(data,home);
    }
    if (!staticMap.Report().empty()) DrawOccTrack360GroundMap(home,staticMap.Report());
  }
  return {};
}

fs::path DriveRuns(const fs::path& home)
{
  return home / "occtrack360" / drives[chosenDrive].cache;
}

void LoadCachedDrive(const fs::path& home)
{
  if (home.empty()) return;
  try {
    const auto file = Latest(DriveRuns(home));
    if (!file.empty()) LoadRecording(file);
  } catch (const std::exception& problem) { error = problem.what(); }
}
}

void OpenOccTrack360() { show = true; }

std::optional<OccTrack360OdometrySelection> DrawOccTrack360(const fs::path& home, bool busy)
{
  PollOccTrack360Sensors();
  PollOccTrack360PointExport();
  PollOccTrack360Odometry();
  staticMap.Poll();
  constexpr auto title = "OccTrack360 occupancy tracking";
  try {
    if (const auto file = job.Poll()) LoadRecording(*file);
  } catch (const std::exception& problem) { error = problem.what(); }
  if (std::exchange(show,false)) {
    if (!recording && !job.Active()) LoadCachedDrive(home);
    OpenWorkspacePage(title);
  }
  if (!WorkspacePageActive(title)) {
    playing = false;
    if (recording) {
      const auto& data = *recording;
      const auto track = selectedTrack < 0 ? 0U : data.tracks.at(selectedTrack).id;
      DrawOccTrack360Sensors(home, drives[chosenDrive].id, frame, data.cameraFrames, track, false);
      if (data.hasWorldPoses)
        DrawOccTrack360PointExport(home, data.folder / "report.json", frame + 1, static_cast<int>(data.frames.size()),
                                   data.rawFrames, data.cameraLidarFrames, false);
      if (!staticMap.Report().empty()) DrawOccTrack360GroundMap(home, staticMap.Report(), false);
      return DrawOccTrack360Odometry(home, busy, false);
    }
    return {};
  }
  const auto viewport = ImGui::GetMainViewport();
  if (!BeginWorkspacePage(title)) return {};
  std::optional<OccTrack360OdometrySelection> selection;
  ImGui::BeginDisabled(job.Active());
  ImGui::SetNextItemWidth(132.f);
  if (ImGui::BeginCombo("##OccTrack360 drive",drives[chosenDrive].name)) {
    for (int index = 0; index < IM_ARRAYSIZE(drives); ++index) {
      if (ImGui::Selectable(drives[index].name,index == chosenDrive) && index != chosenDrive) {
        chosenDrive = index;
        recording.reset();
        staticMap.Reset();
        playing = false;
        error.clear();
        LoadCachedDrive(home);
      }
    }
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  const bool missingTrail = recording && !recording->hasWorldPoses;
  if (job.Active()) {
    SameLineIfFits("Preparing the drive…");
    const auto progress = job.SurroundProgress();
    ImGui::TextUnformatted(progress.empty() ? "Preparing the drive…" : progress.c_str());
    SameLineIfFits("Cancel");
    if (ImGui::Button("Cancel")) job.Cancel();
  } else if (!recording || !error.empty() || missingTrail) {
    if (!recording) {
      SameLineIfFits(drives[chosenDrive].summary);
      ImGui::TextDisabled("%s",drives[chosenDrive].summary);
      SameLineIfFits("Prepare drive");
    }
    ImGui::BeginDisabled(home.empty());
    if (ImGui::Button(missingTrail ? "Prepare track trails" : "Prepare drive")) {
      try { job.StartOccTrack360(home,DriveRuns(home),drives[chosenDrive].id); error.clear(); }
      catch (const std::exception& problem) { error = problem.what(); }
    }
    ImGui::EndDisabled();
  }
  if (recording && !job.Active()) {
    if (error.empty() && !missingTrail) SameLineIfFits("Pause");
    try { selection = DrawRecording(*recording,viewport,home,busy); }
    catch (const std::exception& problem) { error = problem.what(); }
  }
  if (!error.empty()) ImGui::TextWrapped("%s",error.c_str());
  if (ImGui::Button("Close") || selection) {
    playing = false;
    CloseWorkspacePage();
  }
  EndWorkspacePage();
  return selection;
}

void ReleaseOccTrack360()
{
  job.Cancel();
  staticMap.Reset();
  ReleaseOccTrack360Sensors();
  ReleaseOccTrack360PointExport();
  ReleaseOccTrack360Odometry();
  ReleaseOccTrack360GroundMap();
  renderer.reset();
  voxels.clear();
  scene = {};
  recording.reset();
}
}

#include "loop_maps.hpp"
#include "perception/lidar_session.hpp"

#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
namespace mapping = lidar_viewer::mapping;
namespace fs = std::filesystem;
using FrameKey = std::pair<std::string, std::string>;
constexpr std::array<const char*, 2> kMapFiles{"initial.pcd", "optimized.pcd"};

struct IndexedRecording {
  explicit IndexedRecording(const std::filesystem::path& path) : session(ReadPreparedSession(path))
  {
    for (const auto& frame : session.frames) {
      if (!frames.emplace(FrameKey{frame.scene, frame.token}, &frame).second) {
        throw std::runtime_error("Recording has an ambiguous scan ID: " + frame.token);
      }
    }
  }

  PreparedSession session;
  std::map<FrameKey, const SessionFrame*> frames;
};

mapping::Pose ReadMapPose(const Json& row)
{
  if (!row.is_array() || row.size() != 7) throw std::runtime_error("Invalid graph pose");
  const auto values = row.get<std::array<float, 7>>();
  if (std::any_of(values.begin(), values.end(), [](float value) { return !std::isfinite(value); }) ||
      std::max({std::abs(values[0]), std::abs(values[1]), std::abs(values[2])}) >= 1e7f) {
    throw std::runtime_error("Graph pose is outside the supported mapping range");
  }
  const auto norm2 = values[3]*values[3] + values[4]*values[4] + values[5]*values[5] + values[6]*values[6];
  if (std::abs(norm2 - 1.f) > .001f) throw std::runtime_error("Expected a unit quaternion in the graph pose");
  return {{values[0], values[1], values[2]}, {values[3], values[4], values[5], values[6]}};
}

const Json& ScanPoses(const Json& document)
{
  if (document.value("type", "") != "LoopPoseGraph" || document.value("schema_version", 0) != 1) {
    throw std::runtime_error("Expected a LoopPoseGraph result");
  }
  if (!document.contains("scan_poses")) throw std::runtime_error("Re-run pose optimization to include scan poses");
  const auto& rows = document.at("scan_poses");
  if (!rows.is_array() || rows.size() != document.at("pose_count").get<std::size_t>() || rows.size() < 2 ||
      rows.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Graph scan pose count does not match the report");
  }
  return rows;
}

void AddScanPoses(LoopMaps& result, const Json& row, std::size_t index)
{
  const bool segment_start = row.at("segment_start").get<bool>();
  if (index == 0 && !segment_start) throw std::runtime_error("The first graph scan must start a trajectory segment");
  const auto status = segment_start ? mapping::Status::Seed : mapping::Status::Registered;
  const auto stamp = row.at("timestamp_ns").get<std::int64_t>();
  result.maps[0].scans.push_back({index, stamp, status, ReadMapPose(row.at("initial"))});
  result.maps[1].scans.push_back({index, stamp, status, ReadMapPose(row.at("optimized"))});
}

void BreakPathsAtSegments(LoopMaps& result)
{
  // A missing pose tells the shared map view to stop drawing the path.
  for (auto& map : result.maps) {
    std::vector<mapping::ScanResult> scans;
    scans.reserve(map.scans.size());
    for (auto& scan : map.scans) {
      if (!scans.empty() && scan.status == mapping::Status::Seed) scans.emplace_back();
      scans.push_back(std::move(scan));
    }
    map.scans = std::move(scans);
  }
}

LoopMaps NewMapPair(float voxel)
{
  if (!(voxel >= .2f && voxel <= 2.f)) throw std::runtime_error("Use a voxel size between 0.20 and 2 m");
  LoopMaps result;
  result.voxel_m = voxel;
  result.maps[0].method = result.maps[1].method = mapping::Method::Gicp;
  result.maps[1].loop_corrected = true;
  return result;
}
Json ReadGraph(const fs::path& graph)
{
  std::ifstream stream(graph / "summary.json");
  if (!stream) throw std::runtime_error("Open a pose graph output folder with summary.json");
  return Json::parse(stream);
}

std::vector<FrameHandle> ResolveScanInputs(const Json& document, LoopMaps& result,
                                          const mapping::Progress& progress)
{
  const auto& rows = ScanPoses(document);
  for (auto& map : result.maps) map.scans.reserve(rows.size());
  std::vector<FrameHandle> inputs;
  inputs.reserve(rows.size());
  std::map<std::filesystem::path, IndexedRecording> recordings;
  std::set<std::pair<std::filesystem::path, FrameKey>> used;
  for (const auto& row : rows) {
    if (progress.cancel.load()) return {};
    auto source = std::filesystem::weakly_canonical(std::filesystem::u8path(row.at("recording").get<std::string>()));
    if (std::filesystem::is_directory(source)) source /= "frames.jsonl";
    const auto& recording = recordings.try_emplace(source, source).first->second;
    const FrameKey key{row.at("scene").get<std::string>(), row.at("frame_id").get<std::string>()};
    const auto frame = recording.frames.find(key);
    if (frame == recording.frames.end() || !row.at("timestamp_ns").is_number_integer() ||
        frame->second->timestamp_ns != row.at("timestamp_ns").get<std::int64_t>() ||
        frame->second->timestamp_domain != row.at("timestamp_domain").get<std::string>() ||
        !used.emplace(source, key).second) {
      throw std::runtime_error("A graph pose does not match a unique source scan: " + key.second);
    }
    AddScanPoses(result, row, inputs.size());
    if (!frame->second->timestamp_ns || frame->second->timestamp_domain.empty()) {
      throw std::runtime_error("A graph scan requires a timestamp and clock domain: " + key.second);
    }
    inputs.push_back(MakeLidarFrame(*frame->second));
  }

  const auto& first = *result.maps[0].scans.front().pose;
  const auto& first_optimized = *result.maps[1].scans.front().pose;
  const bool absolute_frame = document.contains("gnss");
  if (!absolute_frame && (first.position.x != first_optimized.position.x || first.position.y != first_optimized.position.y ||
      first.position.z != first_optimized.position.z || first.orientation_xyzw != first_optimized.orientation_xyzw)) {
    throw std::runtime_error("Graph trajectories must share a fixed first scan pose");
  }
  return inputs;
}

LoopMaps RebuildMaps(const fs::path& graph_path, float voxel, mapping::Progress& progress, const fs::path& output)
{
  auto result = NewMapPair(voxel);
  const auto graph = fs::absolute(graph_path).lexically_normal();
  const auto document = ReadGraph(graph);
  const auto inputs = ResolveScanInputs(document, result, progress);
  if (inputs.empty()) return {};
  mapping::Options options;
  options.voxel_m = voxel;
  const bool absolute_frame = document.contains("gnss");
  // Both GNSS trajectories already use the same navigation frame. Supplying
  // each trajectory as its own reference keeps the map in that frame.
  mapping::FuseTrajectoryMap(result.maps[0], inputs, options, absolute_frame ? &result.maps[0] : nullptr, progress);
  mapping::FuseTrajectoryMap(result.maps[1], inputs, options, absolute_frame ? &result.maps[1] : &result.maps[0], progress);
  if (progress.cancel.load()) return {};
  if (result.maps[0].map.empty() || result.maps[1].map.empty()) {
    throw std::runtime_error("The graph scans produced an empty map");
  }
  result.directory = SaveMapPair(output.empty() ? graph : output, result, kMapFiles,
    {{"type", "LoopMapComparison"}, {"schema_version", 1}, {"voxel_m", voxel},
     {"graph", (graph / "summary.json").u8string()}, {"pose_graph_snapshot", document}});
  BreakPathsAtSegments(result);
  return result;
}
}

LoopMaps ReadLoopMaps(const fs::path& path)
{
  const auto report_path = fs::is_directory(path) ? path / "comparison.json" : path;
  std::ifstream file(report_path);
  if (!file) throw std::runtime_error("Choose the saved loop map comparison.json");
  const auto report = Json::parse(file);
  if (report.value("type", "") != "LoopMapComparison" || report.value("schema_version", 0) != 1 ||
      !report.at("maps").is_array() || report.at("maps").size() != kMapFiles.size()) {
    throw std::runtime_error("Expected a saved loop map comparison");
  }
  auto result = NewMapPair(report.at("voxel_m").get<float>());
  result.directory = fs::absolute(report_path).parent_path();
  for (std::size_t i = 0; i < kMapFiles.size(); ++i) {
    const auto& metadata = report.at("maps").at(i);
    if (metadata.at("file") != kMapFiles[i]) throw std::runtime_error("Unexpected saved loop map file");
    const auto frame = LoadFramePoints(FrameHandle{result.directory / kMapFiles[i], InputFormat::Pcd});
    if (frame.points.empty() || frame.points.size() != metadata.at("points").get<std::size_t>()) {
      throw std::runtime_error(std::string("Point count does not match ") + kMapFiles[i]);
    }
    auto& map = result.maps[i];
    map.map.reserve(frame.points.size());
    for (const auto& p : frame.points) map.map.push_back({p.x, p.y, p.z});
    map.map_limit_reached = metadata.at("voxel_limit_reached").get<bool>();
  }
  if (const auto archive = report.find("pose_graph_snapshot"); archive != report.end()) {
    const auto& rows = ScanPoses(*archive);
    for (std::size_t i = 0; i < rows.size(); ++i) AddScanPoses(result, rows[i], i);
    BreakPathsAtSegments(result);
  }
  return result;
}

int RebuildLoopMapsCommand(const std::vector<std::string>& args)
{
  if (args.size() < 3 || args.size() % 2 == 0)
    throw std::runtime_error("Use --rebuild-loop-maps GRAPH [--voxel M] [--output DIRECTORY]");
  float voxel = .4f;
  fs::path output;
  for (std::size_t i = 3; i < args.size(); i += 2) {
    if (args[i] == "--voxel") {
      std::size_t length{};
      voxel = std::stof(args[i + 1], &length);
      if (length != args[i + 1].size()) throw std::runtime_error("Provide the voxel size in metres");
    } else if (args[i] == "--output") {
      output = fs::absolute(fs::u8path(args[i + 1]));
      if (!fs::is_directory(output)) throw std::runtime_error("The loop map output directory must exist");
    } else {
      throw std::runtime_error("Unknown loop map option: " + args[i]);
    }
  }
  mapping::Progress progress;
  const auto result = RebuildMaps(fs::u8path(args[2]), voxel, progress, output);
  std::cout << result.directory.u8string() << '\n';
  return 0;
}

int ListLoopMapInputsCommand(const std::vector<std::string>& args)
{
  if (args.size() != 3) throw std::runtime_error("Use --loop-map-inputs GRAPH");
  const auto graph = fs::u8path(args[2]);
  mapping::Progress progress;
  auto maps = NewMapPair(.4f);
  auto rows = Json::array();
  for (const auto& scan : ResolveScanInputs(ReadGraph(graph), maps, progress)) {
    rows.push_back({{"cloud", fs::canonical(scan.path).u8string()}, {"format", static_cast<int>(scan.format)}});
  }
  std::cout << rows.dump() << '\n';
  return 0;
}
}

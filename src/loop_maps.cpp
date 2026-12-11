#include "loop_maps.hpp"
#include "perception/lidar_session.hpp"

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
using FrameKey = std::pair<std::string, std::string>;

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

}

LoopMaps RebuildLoopMaps(const std::filesystem::path& graph_path, float voxel,
                         mapping::Progress& progress)
{
  if (!(voxel >= .2f && voxel <= 2.f)) throw std::runtime_error("Use a voxel size between 0.20 and 2 m");
  const auto graph = std::filesystem::absolute(graph_path).lexically_normal();
  std::ifstream stream(graph / "summary.json");
  if (!stream) throw std::runtime_error("Open a pose graph output folder with summary.json");
  const auto document = Json::parse(stream);
  if (document.value("type", "") != "LoopPoseGraph" || document.value("schema_version", 0) != 1) {
    throw std::runtime_error("Expected a LoopPoseGraph result");
  }
  if (!document.contains("scan_poses")) throw std::runtime_error("Re-run pose optimization to include scan poses");
  const auto& rows = document.at("scan_poses");
  if (!rows.is_array() || rows.size() != document.at("pose_count").get<std::size_t>() || rows.size() < 2 ||
      rows.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("Graph scan pose count does not match the report");
  }

  LoopMaps result;
  result.maps[0].method = result.maps[1].method = mapping::Method::Gicp;
  result.maps[1].loop_corrected = true;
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
    const auto initial = ReadMapPose(row.at("initial"));
    const auto optimized = ReadMapPose(row.at("optimized"));
    if (inputs.empty() && !row.at("segment_start").get<bool>()) {
      throw std::runtime_error("The first graph scan must start a trajectory segment");
    }
    const auto status = row.at("segment_start").get<bool>() ? mapping::Status::Seed : mapping::Status::Registered;
    result.maps[0].scans.push_back({inputs.size(), frame->second->timestamp_ns, status, initial});
    result.maps[1].scans.push_back({inputs.size(), frame->second->timestamp_ns, status, optimized});
    inputs.push_back(MakeLidarFrames({frame->second}, 0, 1).front());
  }

  const auto& first = *result.maps[0].scans.front().pose;
  const auto& first_optimized = *result.maps[1].scans.front().pose;
  const bool absolute_frame = document.contains("gnss");
  if (!absolute_frame && (first.position.x != first_optimized.position.x || first.position.y != first_optimized.position.y ||
      first.position.z != first_optimized.position.z || first.orientation_xyzw != first_optimized.orientation_xyzw)) {
    throw std::runtime_error("Graph trajectories must share a fixed first scan pose");
  }
  mapping::Options options;
  options.voxel_m = voxel;
  // Both GNSS trajectories already use the same navigation frame. Supplying
  // each trajectory as its own reference keeps the map in that frame.
  mapping::FuseTrajectoryMap(result.maps[0], inputs, options, absolute_frame ? &result.maps[0] : nullptr, progress);
  mapping::FuseTrajectoryMap(result.maps[1], inputs, options, absolute_frame ? &result.maps[1] : &result.maps[0], progress);
  if (progress.cancel.load()) return {};
  if (result.maps[0].map.empty() || result.maps[1].map.empty()) {
    throw std::runtime_error("The graph scans produced an empty map");
  }
  result.directory = SaveMapPair(graph, result, {"initial.pcd", "optimized.pcd"},
    {{"type", "LoopMapComparison"}, {"schema_version", 1}, {"voxel_m", voxel}, {"graph", (graph / "summary.json").u8string()}});

  // The shared map view breaks the path at missing poses. Use the same gap
  // marker at segment boundaries to avoid drawing links between recordings.
  for (auto& map : result.maps) {
    for (std::size_t i = map.scans.size() - 1; i > 0; --i) {
      if (map.scans[i].status == mapping::Status::Seed) {
        map.scans.insert(map.scans.begin() + static_cast<std::ptrdiff_t>(i), mapping::ScanResult{});
      }
    }
  }
  return result;
}

int RebuildLoopMapsCommand(const std::vector<std::string>& args)
{
  if (args.size() != 3 && (args.size() != 5 || args[3] != "--voxel")) {
    throw std::runtime_error("Use --rebuild-loop-maps GRAPH [--voxel M]");
  }
  float voxel = .4f;
  if (args.size() == 5) {
    std::size_t length{};
    voxel = std::stof(args[4], &length);
    if (length != args[4].size()) throw std::runtime_error("Provide the voxel size in metres");
  }
  mapping::Progress progress;
  const auto result = RebuildLoopMaps(std::filesystem::u8path(args[2]), voxel, progress);
  std::cout << result.directory.u8string() << '\n';
  return 0;
}
}

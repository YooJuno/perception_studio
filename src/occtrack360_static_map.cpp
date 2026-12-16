#include "occtrack360_static_map.hpp"

#include <cmath>
#include <fstream>
#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace render = studio::render;

render::Color BackgroundColor(int label)
{
  switch (label) {
    case 40: case 44: case 48: case 49: return {.30f,.37f,.46f,1.f};
    case 50: case 51: case 52: return {.43f,.51f,.60f,1.f};
    case 70: case 71: case 72: return {.24f,.38f,.32f,1.f};
    case 60: case 80: case 81: return {.55f,.54f,.46f,1.f};
    default: throw std::runtime_error("Unknown static OccTrack360 class");
  }
}
}

void OccTrack360StaticMap::Reset(const fs::path& source)
{
  job_.Cancel();
  source_ = source;
  report_.clear();
  background_.clear();
  error_.clear();
}

void OccTrack360StaticMap::Open(const fs::path& runs, const fs::path& cachedReport)
{
  if (job_.Active() || !background_.empty()) return;
  if (!cachedReport.empty()) {
    try { Load(cachedReport); return; }
    catch (const std::exception&) {
      // A moved source or partial cache can be rebuilt from the prepared recording.
    }
  }
  try {
    job_.StartOccTrack360StaticMap(source_,runs);
    error_.clear();
  } catch (const std::exception& problem) { error_ = problem.what(); }
}

void OccTrack360StaticMap::Poll()
{
  try {
    if (const auto report = job_.Poll()) Load(*report);
  } catch (const std::exception& problem) { error_ = problem.what(); }
}

void OccTrack360StaticMap::Load(const fs::path& file)
{
  std::ifstream input(file);
  const auto report = nlohmann::json::parse(input);
  if (report.at("type") != "OccTrack360StaticMap" || report.at("schema_version") != 1 ||
      report.at("cloud") != "static-map.npy" || !fs::equivalent(source_,fs::u8path(report.at("source_recording").get<std::string>())))
    throw std::runtime_error("The OccTrack360 static map does not match this drive");
  const auto cloud = LoadFramePoints({file.parent_path() / "static-map.npy",InputFormat::Numpy});
  if (cloud.points.size() != report.at("cells").get<std::size_t>() || cloud.points.empty())
    throw std::runtime_error("The OccTrack360 static map is incomplete");
  std::vector<render::Vertex> vertices;
  vertices.reserve(cloud.points.size());
  for (const auto& point : cloud.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
        !std::isfinite(point.intensity) || point.intensity < 40 || point.intensity > 81)
      throw std::runtime_error("Invalid point in the OccTrack360 static map");
    vertices.push_back(render::V({point.x,point.y,point.z},BackgroundColor(static_cast<int>(point.intensity))));
  }
  background_ = std::move(vertices);
  report_ = file;
  error_.clear();
}
}

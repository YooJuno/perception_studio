#include "perception/driving_ground.hpp"
#include "perception/ego_path.hpp"

#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {
void CheckLegacyBoreasPose()
{
  namespace fs = std::filesystem;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = fs::temp_directory_path() / ("studio-boreas-pose-" + std::to_string(stamp));
  if (!fs::create_directory(folder)) throw std::runtime_error("Could not create the pose test folder.");
  struct Cleanup {
    fs::path folder;
    ~Cleanup() { std::error_code ignored; fs::remove_all(folder, ignored); }
  } cleanup{folder};
  const auto manifest = folder / "frames.jsonl";
  {
    std::ofstream file(manifest);
    for (int i = 0; i < 3; ++i) {
      const double x = i * .75;
      const auto time = 1'000'000'000 + i * 250'000'000;
      const nlohmann::json row{
        {"dataset", "boreas-objects-v1"}, {"scene", "test"}, {"frame", std::to_string(i)},
        {"lidar", "scan.bin"}, {"cameras", nlohmann::json::array()},
        {"timestamp_ns", time}, {"ego_timestamp_ns", time}, {"timestamp_domain", "sensor"},
        {"world_from_lidar", {{1.,0.,0.,x}, {0.,1.,0.,0.}, {0.,0.,1.,.45}, {0.,0.,0.,1.}}},
        {"world_from_ego", {{0.,1.,0.,x}, {-1.,0.,0.,0.}, {0.,0.,1.,0.}, {0.,0.,0.,1.}}}
      };
      file << row.dump() << '\n';
    }
  }
  const auto session = perception::ReadPreparedSession(manifest);
  const auto& ego = *session.frames.back().world_from_ego;
  if (ego[0] != 1. || ego[4] != 0. || ego[3] != 1.5 || ego[11] != 0.)
    throw std::runtime_error("Boreas forward axis or ego translation is incorrect.");
  const auto trail = perception::SampleEgoHistory(session, 2);
  if (trail.at(10).xy != std::array<float,2>{-1.5f, 0.f})
    throw std::runtime_error("The past ego trail must extend behind the vehicle.");
}

void CheckMeasuredGround()
{
  Eigen::Matrix4d ego = Eigen::Matrix4d::Identity();
  ego(2, 3) = .45;
  std::vector<KittiPoint> scan;
  for (unsigned x = 0; x < 40; ++x) {
    for (unsigned y = 0; y < 8; ++y) scan.push_back({3.f + .1f * x, -1.75f + .5f * y, -2.19f, 1.f});
    scan.push_back({3.f + .1f * x, .5f, -1.05f, 1.f});
    scan.push_back({0.f, .5f, -3.f, 1.f});
  }
  const auto ground = perception::EstimateDrivingGround(scan, ego);
  if (!ground || std::abs(*ground + 1.74) > .01)
    throw std::runtime_error("The scene must anchor its ground to the local road returns.");
  if (perception::EstimateDrivingGround({scan.front()}, ego))
    throw std::runtime_error("One return is insufficient for a ground estimate.");
}
}

int main()
{
  CheckLegacyBoreasPose();
  CheckMeasuredGround();
}

#include "perception/alpamayo_plan.hpp"
#include "perception/driving_ground.hpp"
#include "perception/ego_path.hpp"

#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace {
void CheckAlpamayoPrefix()
{
  namespace fs = std::filesystem;
  using nlohmann::json;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = fs::temp_directory_path() / ("studio-alpamayo-" + std::to_string(stamp));
  if (!fs::create_directory(folder)) throw std::runtime_error("Could not create the Alpamayo test folder.");
  struct Cleanup {
    fs::path folder;
    ~Cleanup() { std::error_code ignored; fs::remove_all(folder, ignored); }
  } cleanup{folder};
  const auto manifest = folder / "frames.jsonl";
  constexpr auto step = 100'000'000LL;
  {
    std::ofstream file(manifest);
    for (int i = 0; i < 19; ++i) {
      const auto time = (20 + i) * step;
      const auto image = std::to_string(i) + ".jpg";
      std::ofstream(folder / image).put('0');
      const json camera{{"camera_id", "front"}, {"image", image}, {"timestamp_ns", time}, {"timestamp_domain", "clock"},
                        {"source_timestamp_ns", i == 17 ? time + 1 : time},
                        {"K", {{400, 0, 320}, {0, 400, 180}, {0, 0, 1}}}, {"image_size", {640, 360}},
                        {"T_camera_source", {{0,-1,0,0}, {0,0,-1,0}, {1,0,0,0}, {0,0,0,1}}},
                        {"T_camera_lidar_same_time", {{0,-1,0,0}, {0,0,-1,0}, {1,0,0,0}, {0,0,0,1}}}};
      const json pose{{1.,0.,0.,i * .5}, {0.,1.,0.,0.}, {0.,0.,1.,0.}, {0.,0.,0.,1.}};
      const json row{{"scene", "test"}, {"frame", std::to_string(i)}, {"cameras", json::array({camera})},
                     {"timestamp_ns", time}, {"ego_timestamp_ns", time}, {"timestamp_domain", "clock"},
                     {"world_from_lidar", pose}, {"world_from_ego", pose}};
      file << row.dump() << '\n';
    }
  }
  auto session = perception::ReadPreparedSession(manifest);
  const auto input = perception::PrepareAlpamayoInput(session, 17);
  if (input["ego_history"][0]["xyz"] != json::array({-7.5, 0., 0.}) ||
      input["ego_history"].back()["xyz"] != json::array({0., 0., 0.}) ||
      input["cameras"][0]["images"].back()["source_timestamp_ns"] != 36 * step)
    throw std::runtime_error("Invalid Alpamayo past camera or ego history.");
  session.frames.resize(18);
  if (perception::PrepareAlpamayoInput(session, 17) != input)
    throw std::runtime_error("Future recording frames affected Alpamayo input.");
  const auto output = folder / "result.json";
  json waypoints = json::array();
  for (int i = 1; i <= 64; ++i) waypoints.push_back(json::array({i * .5, 0., 0.}));
  const json result{{"type", "AlpamayoPlan"}, {"schema_version", 1}, {"scene", "test"}, {"frame", "17"},
                    {"model", "nvidia/Alpamayo-1.5-10B"}, {"timestamp_ns", 37 * step}, {"step_ns", step},
                    {"coordinate_frame", "ego_flu"}, {"waypoints", waypoints}, {"explanation", ""}};
  std::ofstream(output) << result.dump();
  if (perception::ReadAlpamayoPlan(output, session.frames[17]).waypoints.back()[0] != 32.)
    throw std::runtime_error("Alpamayo result was not read with its metric coordinates.");
  try {
    perception::ReadAlpamayoPlan(output, session.frames[16]);
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("An Alpamayo result from a different frame was accepted.");
}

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
  CheckAlpamayoPrefix();
  CheckLegacyBoreasPose();
  CheckMeasuredGround();
}

#include "perception/lidar_session.hpp"
#include "lidar_capture_index.hpp"

#include <lidar_viewer/lio_mapping.hpp>

#include <algorithm>
#include <charconv>
#include <iostream>
#include <set>
#include <stdexcept>

namespace perception {
namespace {
namespace mapping = lidar_viewer::mapping;

std::size_t FrameNumber(const std::string& value)
{
  std::size_t number{};
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, number);
  if (parsed.ec != std::errc{} || parsed.ptr != end || number == 0) {
    throw std::runtime_error("Mapping frame numbers must be positive integers");
  }
  return number;
}

mapping::Method MappingMethod(const std::string& name)
{
  for (const auto method : mapping::kMethods) {
    if (name == mapping::MethodName(method)) return method;
  }
  if (name == mapping::MethodName(mapping::Method::KissIcp)) return mapping::Method::KissIcp;
  if (name == mapping::MethodName(mapping::Method::RkoLio)) return mapping::Method::RkoLio;
  throw std::runtime_error("Choose one of the prepared-session methods: ICP, GICP, NDT, KISS-ICP, RKO-LIO");
}

InputFormat ScanFormat(const SessionFrame& frame)
{
  const auto extension = frame.scan.extension().u8string();
  if (extension == ".pcd") return InputFormat::Pcd;
  if (extension == ".npy") return InputFormat::Numpy;
  if (extension == ".bin" && (frame.dataset == "local-lidar" || frame.dataset == "kitti" || frame.dataset == "kitti-raw" || frame.dataset == "kitti-odometry" ||
                              frame.dataset == "boreas-objects-v1" || frame.dataset == "parkocc" || frame.dataset == "a2d2-preview" ||
                              frame.dataset == "k-radar-frame")) {
    return InputFormat::KittiXyzi;
  }
  if (extension == ".bin" && (frame.dataset == "nuscenes" || frame.dataset == "argoverse2")) return InputFormat::NuScenesXyzir;
  throw std::runtime_error("Unsupported scan format for frame " + frame.token);
}
}

FrameHandle MakeLidarFrame(const SessionFrame& frame)
{
  if (!std::filesystem::exists(frame.scan)) {
    throw std::runtime_error("LiDAR scan is missing: " + frame.scan.u8string());
  }
  FrameHandle input;
  if (frame.capture) {
    auto& capture = *frame.capture;
    std::call_once(capture.indexed, [&] { capture.scans = ResolveNativeLidarInput(capture.input); });
    if (frame.capture_index >= capture.scans.size())
      throw std::runtime_error("LiDAR capture scan is missing: " + frame.token);
    input = capture.scans[frame.capture_index];
    if (input.path.lexically_normal() != frame.scan.lexically_normal() ||
        (frame.timestamp_ns && *frame.timestamp_ns != LidarInputStamp(input)))
      throw std::runtime_error("LiDAR source changed. Add the recording again from Recordings.");
  } else {
    input.path = frame.scan;
    input.format = ScanFormat(frame);
  }
  if (!input.scan_timestamp_ns) input.scan_timestamp_ns = frame.timestamp_ns;
  if (!frame.capture) input.bag_timestamp_ns = frame.timestamp_ns.value_or(0);
  input.label = frame.token;
  return input;
}

std::vector<FrameHandle> MakeLidarFrames(const std::vector<const SessionFrame*>& frames,
                                         std::size_t begin, std::size_t end)
{
  std::vector<FrameHandle> inputs;
  inputs.reserve(end - begin);
  std::optional<std::int64_t> previous;
  const auto& domain = frames.at(begin)->timestamp_domain;
  for (std::size_t index = begin; index < end; ++index) {
    const auto& frame = *frames.at(index);
    if (!frame.timestamp_ns || domain.empty() || frame.timestamp_domain != domain ||
        (previous && *previous >= *frame.timestamp_ns)) {
      throw std::runtime_error("A LiDAR sequence requires ordered scan timestamps in one clock domain");
    }
    previous = frame.timestamp_ns;
    inputs.push_back(MakeLidarFrame(frame));
  }
  return inputs;
}

int MapPreparedSession(const std::vector<std::string>& args)
{
  if (args.size() < 3) throw std::runtime_error("--map-session needs a prepared recording directory or frames.jsonl");
  std::filesystem::path output;
  std::string scene;
  std::size_t first = 1, last = 0;
  std::vector<mapping::Method> methods;
  for (std::size_t index = 3; index < args.size(); index += 2) {
    const auto& option = args[index];
    if (index + 1 >= args.size()) throw std::runtime_error("Missing value for " + option);
    const auto& value = args[index + 1];
    if (option == "--output") output = std::filesystem::u8path(value);
    else if (option == "--scene") scene = value;
    else if (option == "--first") first = FrameNumber(value);
    else if (option == "--last") last = FrameNumber(value);
    else if (option == "--method") {
      const auto method = MappingMethod(value);
      if (std::find(methods.begin(), methods.end(), method) != methods.end()) {
        throw std::runtime_error("Repeated mapping method: " + value);
      }
      methods.push_back(method);
    } else throw std::runtime_error("Unknown prepared-session mapping option: " + option);
  }
  if (output.empty()) throw std::runtime_error("Provide --output for the exported maps");
  if (methods.empty()) methods.assign(mapping::kMethods.begin(), mapping::kMethods.end());

  const auto recording = ReadPreparedSession(std::filesystem::u8path(args[2]));
  std::vector<const SessionFrame*> selected;
  std::set<std::string> scenes;
  for (const auto& frame : recording.frames) {
    if (!scene.empty() && frame.scene != scene) continue;
    scenes.insert(frame.scene);
    selected.push_back(&frame);
  }
  if (scenes.size() != 1) throw std::runtime_error("Select one recorded scene for mapping with --scene");
  if (last == 0) last = selected.size();
  if (first >= last || last > selected.size()) throw std::runtime_error("Select a range containing at least two recorded scans");

  auto frames = MakeLidarFrames(selected, first - 1, last);
  mapping::LioInput lio;
  if (std::find(methods.begin(), methods.end(), mapping::Method::RkoLio) != methods.end()) {
    if (!AttachPreparedMotion(recording, *selected.front(), frames)) {
      throw std::runtime_error("RKO-LIO needs raw IMU, per-point timestamps and calibration for this scene");
    }
    lio.rko_worker = mapping::FindLioWorker(mapping::Method::RkoLio);
    lio.before_range = first - 1;
    lio.scan_paths.reserve(last);
    for (std::size_t index = 0; index < last; ++index) lio.scan_paths.push_back(selected[index]->scan);
    const auto& imu = *frames.front().imu_timeline;
    std::cout << imu.topic << ": " << imu.received_timestamps.size() << " IMU samples\n";
  }
  std::filesystem::create_directories(output);
  mapping::Progress progress;
  const auto result = mapping::RunComparison(frames, first - 1, {}, methods, lio, progress);
  bool succeeded = true;
  for (const auto& method : result.methods) {
    if (method.map.empty()) {
      std::cerr << mapping::MethodName(method.method) << " produced no map.\n";
      succeeded = false;
      continue;
    }
    const auto directory = mapping::Export(method, output);
    std::cout << mapping::MethodName(method.method) << ": " << directory.u8string() << '\n';
  }
  if (!result.first_read_error.empty()) std::cerr << result.first_read_error << '\n';
  if (!result.odometry_error.empty()) std::cerr << result.odometry_error << '\n';
  return succeeded && result.first_read_error.empty() && result.odometry_error.empty() ? 0 : 1;
}
}

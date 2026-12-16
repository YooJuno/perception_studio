#include "perception/mapping_review.hpp"
#include "content_digest.hpp"

#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace perception {
namespace {
using Json = nlohmann::json;

double ErrorValue(const Json& value)
{
  const auto metric = value.get<double>();
  if (!std::isfinite(metric) || metric < 0) throw std::runtime_error("Invalid metric in mapping report");
  return metric;
}

std::optional<double> OptionalRmse(const Json& model, const char* key)
{
  const auto value = model.find(key);
  if (value == model.end() || value->is_null()) return std::nullopt;
  return ErrorValue(value->at("rmse"));
}

std::optional<std::size_t> OptionalCount(const Json& document, const char* key)
{
  const auto value = document.find(key);
  if (value == document.end()) return std::nullopt;
  if (!value->is_number_integer() || value->get<std::int64_t>() < 0) {
    throw std::runtime_error("Invalid count in mapping report");
  }
  return value->get<std::size_t>();
}

std::filesystem::path Python()
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  return configured && *configured ? std::filesystem::path(configured) : std::filesystem::u8path(PERCEPTION_PYTHON);
}

std::string FormatDistance(double meters)
{
  std::ostringstream distance;
  distance.imbue(std::locale::classic());
  distance << std::setprecision(std::numeric_limits<double>::max_digits10) << meters;
  return distance.str();
}

std::filesystem::path StartWorker(lidar_viewer::TrainingJob& job, std::vector<std::string> arguments,
                                  const std::filesystem::path& runs, bool comparison)
{
  namespace fs = std::filesystem;
  fs::create_directories(runs);
  std::size_t index = 1;
  auto run = fs::absolute(runs) / "run1";
  while (!fs::create_directory(run)) run.replace_filename("run" + std::to_string(++index));
  auto output = run / (comparison ? "comparison" : "evaluation");
  arguments.insert(arguments.end(), {"--output", output.u8string()});
  job.StartCommand(arguments, run / "worker.log");
  if (comparison) output /= "evaluation";
  return output / "summary.json";
}
}

MappingReview ReadMappingReview(const std::filesystem::path& path, const PreparedSession& session)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open mapping report: " + path.u8string());
  const auto document = Json::parse(input);
  if (const auto hash = document.find("recording_sha256"); hash != document.end()) {
    std::ifstream original(session.manifest,std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(original),{}};
    if (!original || *hash != ContentSha256(bytes))
      throw std::runtime_error("The recording has changed since this odometry comparison");
  }
  const auto& count = document.at("common_frames");
  if (!count.is_number_integer() || count.get<std::int64_t>() <= 0) {
    throw std::runtime_error("Invalid common frame count in mapping report");
  }
  MappingReview review{document.at("scene").get<std::string>(), count.get<std::size_t>(), std::nullopt,
                       OptionalCount(document, "rpe_pairs"), {},{},{}};
  if (const auto times = document.find("mapping_seconds"); times != document.end())
    for (const auto& [method,time] : times->items()) review.mapping_seconds[method] = ErrorValue(time);
  if (const auto failures = document.find("failures"); failures != document.end())
    review.failures = failures->get<std::map<std::string,std::string>>();
  if (const auto distance = document.find("rpe_distance_m"); distance != document.end()) {
    review.rpe_distance_m = ErrorValue(*distance);
    if (*review.rpe_distance_m == 0.) throw std::runtime_error("Invalid RPE distance in mapping report");
  }
  const auto domain = document.value("timestamp_domain", "");
  std::unordered_map<std::string_view, std::size_t> candidates;
  for (std::size_t index = 0; index < session.frames.size(); ++index) {
    const auto& frame = session.frames[index];
    if (frame.scene == review.scene && (domain.empty() || frame.timestamp_domain == domain)) {
      candidates.emplace(frame.token, index);
    }
  }
  if (candidates.empty()) throw std::runtime_error("The mapping report scene is not in this session");
  if (review.common_frames > candidates.size()) throw std::runtime_error("Invalid matched frame count in mapping report");

  const auto& models = document.at("models");
  if (!models.is_object() || models.empty()) throw std::runtime_error("The mapping report has no methods");
  for (const auto& [name, model] : models.items()) {
    MappingReviewMethod method{name, ErrorValue(model.at("ape_se3_m").at("rmse")),
      OptionalCount(model, "accepted_frames"), OptionalRmse(model, "rpe_translation_m"),
      OptionalRmse(model, "rpe_rotation_deg"), {},{}};
    if (review.mapping_seconds.count(name) && model.contains("trajectory_csv") &&
        name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos) {
      const auto folder = std::filesystem::u8path(model.at("trajectory_csv").get<std::string>()).parent_path().filename();
      if (folder != "." && folder != "..") {
        const auto map = path.parent_path().parent_path() / "maps" / folder / "map.pcd";
        if (std::filesystem::is_regular_file(map)) method.map = map;
      }
    }
    if (method.accepted && (*method.accepted < review.common_frames || *method.accepted > candidates.size())) {
      throw std::runtime_error("Invalid accepted frame count in mapping report");
    }
    if (review.rpe_pairs && (method.movement_rmse_m.has_value() != (*review.rpe_pairs > 0) ||
                             method.rotation_rmse_deg.has_value() != (*review.rpe_pairs > 0))) {
      throw std::runtime_error("Relative pose metrics do not match the reported pair count");
    }
    const auto& rows = model.at("worst_frames");
    if (!rows.is_array() || rows.empty()) throw std::runtime_error("The mapping report has no scored frames");
    for (const auto& row : rows) {
      const auto& id = row.at("frame_id").get_ref<const std::string&>();
      const auto frame = candidates.find(id);
      const auto& stamp = row.at("timestamp_ns");
      if (frame == candidates.end() || !stamp.is_number_integer() ||
          session.frames[frame->second].timestamp_ns != stamp.get<std::int64_t>()) {
        throw std::runtime_error("A mapping report frame does not match this session and timestamp");
      }
      MappingReviewFrame entry{frame->second, ErrorValue(row.at("ape_se3_m")), std::nullopt};
      if (const auto overlap = row.find("overlap"); overlap != row.end() && !overlap->is_null()) {
        entry.overlap = ErrorValue(*overlap);
        if (*entry.overlap > 1) throw std::runtime_error("Invalid overlap in mapping report");
      }
      method.frames.push_back(entry);
    }
    review.methods.push_back(std::move(method));
  }
  return review;
}

std::string MappingTrajectoryName(const std::filesystem::path& path)
{
  if (path.filename() == "trajectory.csv" && path.has_parent_path()) {
    auto directory = path.parent_path().filename().u8string();
    constexpr std::string_view prefix = "Mapping-";
    if (directory.compare(0, prefix.size(), prefix) == 0) directory.erase(0, prefix.size());
    if (!directory.empty()) return directory;
  }
  return path.stem().u8string();
}

std::filesystem::path StartMappingEvaluation(lidar_viewer::TrainingJob& job, const PreparedSession& session,
                                             std::string_view scene, double distance_m,
                                             const std::vector<std::filesystem::path>& trajectories,
                                             const std::filesystem::path& runs)
{
  namespace fs = std::filesystem;
  if (job.Running()) throw std::runtime_error("An odometry evaluation is already running");
  if (trajectories.empty() || !std::isfinite(distance_m) || distance_m <= 0.) {
    throw std::runtime_error("Choose trajectory files and a positive RPE distance");
  }
  if (runs.empty() || std::none_of(session.frames.begin(), session.frames.end(), [&](const SessionFrame& frame) {
        return frame.scene == scene;
      })) {
    throw std::runtime_error("Select a prepared scene and an evaluation output folder");
  }
  std::vector<std::string> arguments{Python().u8string(), "-u",
    (fs::u8path(PERCEPTION_TOOLS) / "mapping_evaluation.py").u8string(), session.manifest.u8string(),
    "--scene=" + std::string(scene), "--rpe-distance-m", FormatDistance(distance_m)};
  std::set<fs::path> files;
  std::set<std::string> names;
  for (const auto& trajectory : trajectories) {
    const auto path = fs::canonical(trajectory);
    if (path.extension() != ".csv" || !fs::is_regular_file(path) || !files.insert(path).second) {
      throw std::runtime_error("Choose distinct trajectory CSV files");
    }
    auto base = MappingTrajectoryName(path);
    for (auto& c : base) {
      if ((c < 'A' || c > 'Z') && (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '-') c = '_';
    }
    if (base.empty()) base = "Trajectory";
    if (base.size() > 80) base.resize(80);
    auto name = base;
    std::size_t suffix = 1;
    while (!names.insert(name).second) name = base + "-" + std::to_string(++suffix);
    arguments.push_back("--trajectory=" + name + "=" + path.u8string());
  }
  return StartWorker(job,std::move(arguments),runs,false);
}

std::filesystem::path StartMappingComparison(lidar_viewer::TrainingJob& job, const PreparedSession& session,
                                             std::string_view scene, double distance_m,
                                             const std::vector<std::string>& methods,
                                             const std::filesystem::path& runs)
{
  namespace fs = std::filesystem;
  if (job.Running()) throw std::runtime_error("An odometry evaluation is already running");
  if (methods.empty() || runs.empty() || !std::isfinite(distance_m) || distance_m <= 0.)
    throw std::runtime_error("Select odometry methods and a positive RPE distance");
  std::vector<std::string> arguments{Python().u8string(),"-u",
    (fs::u8path(PERCEPTION_TOOLS) / "compare_prepared_odometry.py").u8string(),session.manifest.u8string(),
    "--scene="+std::string(scene),"--rpe-distance-m",FormatDistance(distance_m),
    "--runner",lidar_viewer::ExecutablePath().u8string(),"--runtime",(runs.parent_path() / "odometry-runtime").u8string()};
  for (const auto& method : methods) arguments.push_back("--method="+method);
  return StartWorker(job,std::move(arguments),runs,true);
}
}

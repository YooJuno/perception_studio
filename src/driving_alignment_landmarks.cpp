#include "driving_alignment_landmarks.hpp"

#include "pinhole_camera.hpp"

#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
constexpr std::size_t MaximumLandmarks = 2'000;

void Validate(const DrivingAlignmentLandmark& mark)
{
  const auto [w, h] = mark.image_size;
  const auto [x, y] = mark.pixel;
  if (mark.token.empty() || mark.channel.empty() || !mark.image.is_absolute() ||
      w <= 0 || h <= 0 || !(x >= 0. && x < w && y >= 0. && y < h) ||
      !std::all_of(mark.lidar_xyz.begin(), mark.lidar_xyz.end(), [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("A calibration landmark has invalid coordinates or recording metadata.");
}

std::optional<double> Residual(const DrivingSceneData& scene, const DrivingAlignmentLandmark& mark)
{
  const auto* view = DrivingAlignmentCamera(scene, mark);
  if (!view) return {};
  const auto& geometry = *view->geometry;
  const PinholeCamera projection(geometry, geometry.camera_from_lidar);
  if (const auto projected = projection.Project(Eigen::Map<const Eigen::Vector3d>(mark.lidar_xyz.data())))
    return std::hypot(projected->x - mark.pixel[0], projected->y - mark.pixel[1]);
  return {};
}

double Percentile(const std::vector<double>& ordered, double fraction)
{
  const double rank = (ordered.size() - 1) * fraction;
  const auto low = static_cast<std::size_t>(rank);
  const auto high = std::min(low + 1, ordered.size() - 1);
  return ordered[low] + (rank - low) * (ordered[high] - ordered[low]);
}
}

std::vector<DrivingAlignmentLandmark> ReadDrivingAlignmentLandmarks(const fs::path& file)
{
  if (!fs::exists(file)) return {};
  if (!fs::is_regular_file(file) || fs::file_size(file) > 4 * 1024 * 1024)
    throw std::runtime_error("Cannot read saved calibration landmarks.");
  std::ifstream input(file, std::ios::binary);
  const auto document = Json::parse(input);
  const auto& rows = document.at("landmarks");
  if (document.at("type") != "DrivingAlignmentLandmarks" || document.at("schema_version") != 1 ||
      !rows.is_array() || rows.size() > MaximumLandmarks)
    throw std::runtime_error("Unsupported calibration landmark file.");
  std::vector<DrivingAlignmentLandmark> result;
  result.reserve(rows.size());
  for (const auto& row : rows) {
    auto& mark = result.emplace_back(DrivingAlignmentLandmark{
      row.at("frame").get<std::size_t>(), row.at("scan_index").get<std::size_t>(),
      row.at("token").get<std::string>(), row.at("camera").get<std::string>(),
      fs::u8path(row.at("image").get<std::string>()), row.at("image_size").get<std::array<int, 2>>(),
      row.at("lidar_xyz_m").get<std::array<double, 3>>(), row.at("observed_pixel").get<std::array<double, 2>>()});
    Validate(mark);
  }
  return result;
}

void SaveDrivingAlignmentLandmarks(const fs::path& file, const std::vector<DrivingAlignmentLandmark>& landmarks)
{
  if (landmarks.size() > MaximumLandmarks) throw std::runtime_error("This scene already has 2,000 calibration landmarks.");
  auto rows = Json::array();
  for (const auto& mark : landmarks) {
    Validate(mark);
    rows.push_back(Json{{"frame", mark.frame}, {"scan_index", mark.scan_index}, {"token", mark.token},
        {"camera", mark.channel}, {"image", mark.image.u8string()}, {"image_size", mark.image_size},
        {"lidar_xyz_m", mark.lidar_xyz}, {"observed_pixel", mark.pixel}});
  }
  const auto text = Json{{"type", "DrivingAlignmentLandmarks"}, {"schema_version", 1},
                         {"landmarks", std::move(rows)}}.dump(2) + "\n";
  if (text.size() > 4 * 1024 * 1024) throw std::runtime_error("Calibration landmark file exceeds 4 MiB.");
  fs::create_directories(file.parent_path());
  lidar_viewer::settings::AtomicWriteText(file, text);
}

bool SameDrivingAlignmentReturn(const DrivingAlignmentLandmark& a, const DrivingAlignmentLandmark& b)
{
  return a.frame == b.frame && a.token == b.token && a.channel == b.channel &&
         a.scan_index == b.scan_index && a.image == b.image && a.image_size == b.image_size;
}

bool DrivingAlignmentLandmark::operator==(const DrivingAlignmentLandmark& other) const
{
  return SameDrivingAlignmentReturn(*this, other) && lidar_xyz == other.lidar_xyz && pixel == other.pixel;
}

const SessionCamera* DrivingAlignmentCamera(const DrivingSceneData& scene, const DrivingAlignmentLandmark& mark)
{
  if (!scene.recording || mark.frame >= scene.frames.size()) return nullptr;
  const auto& frame = scene.recording->frames.at(scene.frames[mark.frame]);
  if (frame.token != mark.token) return nullptr;
  const auto view = std::find_if(frame.cameras.begin(), frame.cameras.end(), [&](const auto& camera) {
    return camera.channel == mark.channel && camera.image == mark.image &&
           camera.geometry && camera.geometry->image_size == mark.image_size;
  });
  return view != frame.cameras.end() ? &*view : nullptr;
}

std::vector<DrivingAlignmentResidual> MeasureDrivingAlignmentLandmarks(const DrivingSceneData& source,
    const DrivingSceneData& active, const std::vector<DrivingAlignmentLandmark>& landmarks)
{
  std::vector<DrivingAlignmentResidual> result;
  result.reserve(landmarks.size());
  for (const auto& mark : landmarks) result.push_back({Residual(source, mark), Residual(active, mark)});
  return result;
}

DrivingAlignmentSummary SummarizeDrivingAlignment(const std::vector<DrivingAlignmentResidual>& residuals)
{
  std::vector<double> source, active;
  for (const auto& row : residuals) {
    if (!row.source_px || !row.active_px) continue;
    source.push_back(*row.source_px);
    active.push_back(*row.active_px);
  }
  if (source.empty()) return {};
  std::sort(source.begin(), source.end());
  std::sort(active.begin(), active.end());
  return {source.size(), Percentile(source, .5), Percentile(active, .5),
          Percentile(source, .95), Percentile(active, .95)};
}
}

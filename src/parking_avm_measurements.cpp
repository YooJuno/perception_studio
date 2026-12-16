#include "parking_avm_measurements.hpp"

#include "content_digest.hpp"
#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace perception::surround {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr int kPairCount = 4;

bool IsId(const std::string& text)
{
  return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

bool IsMeasurement(const AvmMeasurement& value)
{
  return value.frame >= 0 && value.pair >= 0 && value.pair < kPairCount &&
         (value.frameDigest.empty() || IsId(value.frameDigest)) &&
         std::isfinite(value.exposureGap) && (value.exposureGap == -1 || value.exposureGap >= 0) &&
         std::all_of(value.points.begin(), value.points.end(), [](const AvmPoint& p) {
           return p[0] >= 0 && p[0] < 4096.f && p[1] >= 0 && p[1] < 4096.f;
         });
}
}

double AvmMeasurement::Distance() const
{
  return std::hypot(double(points[1][0])-points[0][0], double(points[1][1])-points[0][1]);
}

fs::path AvmMeasurementsPath(const fs::path& root, const Json& report)
{
  return root / ContentSha256(Json::array({report.at("source"), report.at("input_digest")}).dump());
}

Json AvmMeasurementJson(const AvmMeasurement& value, const Json& report)
{
  return {{"manifest_sha256",report.at("input_digest")}, {"frame",value.frame}, {"pair",value.pair},
          {"cameras",report.at("pairs").at(value.pair).at("cameras")}, {"canvas_px",value.points},
          {"frame_source_sha256",value.frameDigest},
          {"exposure_gap_ms",value.exposureGap >= 0 ? Json(value.exposureGap) : Json(nullptr)},
          {"delta_px",{value.points[1][0]-value.points[0][0], value.points[1][1]-value.points[0][1]}}};
}

std::string SaveAvmMeasurement(const fs::path& folder, const AvmMeasurement& value, const Json& report)
{
  if (!IsMeasurement(value) || value.frame >= report.at("frame_count").get<int>())
    throw std::invalid_argument("Invalid camera alignment measurement");
  auto row = AvmMeasurementJson(value, report);
  row["schema_version"] = 1;
  const auto text = row.dump();
  const auto id = ContentSha256(text);
  fs::create_directories(folder);
  lidar_viewer::settings::AtomicWriteText(folder / (id + ".json"), text + "\n");
  return id;
}

std::vector<AvmMeasurement> LoadAvmMeasurements(const fs::path& folder)
{
  std::vector<AvmMeasurement> rows;
  if (!fs::exists(folder)) return rows;
  for (const auto& file : fs::directory_iterator(folder)) {
    const auto& path = file.path();
    const auto id = path.stem().string();
    if (path.extension() != ".json" || !IsId(id) || file.is_symlink() || !file.is_regular_file() ||
        file.file_size() > 4096) continue;
    try {
      std::ifstream input(path, std::ios::binary);
      if (!input) continue;
      const auto doc = Json::parse(input);
      if (doc.at("schema_version") != 1 || ContentSha256(doc.dump()) != id) continue;
      AvmMeasurement value{id, doc.at("frame").get<int>(), doc.at("pair").get<int>(),
                           doc.at("canvas_px").get<decltype(AvmMeasurement::points)>(),
                           doc.at("frame_source_sha256").get<std::string>(),
                           doc.at("exposure_gap_ms").is_null() ? -1 : doc.at("exposure_gap_ms").get<double>()};
      if (IsMeasurement(value)) rows.push_back(std::move(value));
    } catch (const Json::exception&) {
      continue;
    }
  }
  std::sort(rows.begin(), rows.end(), [](const AvmMeasurement& a, const AvmMeasurement& b) {
    return std::tie(a.frame,a.pair,a.id) < std::tie(b.frame,b.pair,b.id);
  });
  return rows;
}

void RemoveAvmMeasurement(const fs::path& folder, const AvmMeasurement& value)
{
  if (!IsId(value.id)) throw std::invalid_argument("Invalid measurement ID");
  fs::remove(folder / (value.id + ".json"));
}

std::string AvmMeasurementsCsv(const std::vector<AvmMeasurement>& measurements, const Json& report)
{
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "frame,camera_a,camera_b,a_x_px,a_y_px,b_x_px,b_y_px,dx_px,dy_px,offset_px,exposure_gap_ms\n"
      << std::fixed << std::setprecision(3);
  for (const auto& row : measurements) {
    const auto& cameras = report.at("pairs").at(row.pair).at("cameras");
    const auto& [a,b] = row.points;
    out << row.frame+1 << ',' << cameras.at(0).get_ref<const std::string&>() << ','
        << cameras.at(1).get_ref<const std::string&>() << ',' << a[0] << ',' << a[1] << ',' << b[0] << ',' << b[1]
        << ',' << b[0]-a[0] << ',' << b[1]-a[1] << ',' << row.Distance() << ',';
    if (row.exposureGap >= 0) out << row.exposureGap;
    out << '\n';
  }
  return out.str();
}
}

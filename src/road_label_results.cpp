#include "road_label_results.hpp"

#include <Eigen/Core>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <openssl/evp.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace perception {
using nlohmann::json;
namespace fs = std::filesystem;

struct RoadLabelReport {
  fs::path root;
  json report;
  std::string_view dataset;
};

namespace {
constexpr char ReportType[] = "NuScenesRoadLabels";
constexpr char ArgoverseReportType[] = "Argoverse2RoadLabels";
constexpr char ArchiveHash[] = "9dbc80a095b6b28d9b79fc9a43471a750dc92ca78c6d0db288fd92b34be5a144";
constexpr int GridSize = 320;

std::string HexDigest(const std::array<unsigned char, 32>& bytes)
{
  constexpr char hex[] = "0123456789abcdef";
  std::string encoded;
  for (const auto byte : bytes) {
    encoded += hex[byte >> 4];
    encoded += hex[byte & 15];
  }
  return encoded;
}

std::string FileDigest(const fs::path& path)
{
  std::ifstream input(path, std::ios::binary);
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!input || !context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1)
    throw std::runtime_error("Cannot open a file for road label verification.");
  std::array<char, 64 * 1024> chunk;
  while (input.read(chunk.data(), chunk.size()) || input.gcount() > 0) {
    if (EVP_DigestUpdate(context.get(), chunk.data(), static_cast<std::size_t>(input.gcount())) != 1)
      throw std::runtime_error("Cannot compute the recording digest.");
  }
  std::array<unsigned char, 32> bytes;
  unsigned int length{};
  if (input.bad() || EVP_DigestFinal_ex(context.get(), bytes.data(), &length) != 1 || length != bytes.size())
    throw std::runtime_error("Cannot verify the recording digest.");
  return HexDigest(bytes);
}

bool RoadRecordingMatches(const json& report, const fs::path& path)
{
  const auto binding = report.find("prepared_scene");
  if (binding == report.end()) return report.at("prepared_sha256") == FileDigest(path);
  const auto scene = binding->at("scene").get<std::string>();
  const auto& frames = report.at("frames");
  if (scene.empty() || !std::all_of(frames.begin(), frames.end(), [&](const auto& frame) {
        return frame.at("scene") == scene;
      })) return false;
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("Cannot open the recording for road label verification.");
  std::string row, records;
  while (std::getline(input, row)) {
    if (row.find_first_not_of(" \t\r") == std::string::npos || json::parse(row).at("scene") != scene) continue;
    if (!row.empty() && row.back() == '\r') row.pop_back();
    records += row;
    records += '\n';
  }
  if (input.bad() || records.empty()) return false;
  std::array<unsigned char, 32> digest;
  unsigned int length{};
  if (EVP_Digest(records.data(), records.size(), digest.data(), &length, EVP_sha256(), nullptr) != 1 || length != digest.size())
    throw std::runtime_error("Cannot verify the selected recording scene.");
  return binding->at("sha256") == HexDigest(digest);
}

const json* FindFrameRow(const RoadLabelReport& report, const SessionFrame& frame)
{
  const auto& frames = report.report.at("frames");
  const auto match = frames.find(frame.token);
  if (match == frames.end()) return nullptr;
  if (frame.dataset != report.dataset || !frame.timestamp_ns ||
      match->at("scene") != frame.scene || match->at("timestamp_ns") != *frame.timestamp_ns)
    throw std::runtime_error("The road labels do not match this frame.");
  const bool valid_token = report.dataset == "nuscenes"
    ? frame.token.size() == 32 && frame.token.find_first_not_of("0123456789abcdef") == std::string::npos
    : frame.token == std::to_string(*frame.timestamp_ns);
  if (!valid_token) throw std::runtime_error("Invalid LiDAR token for road labels.");
  const auto relative = fs::path("bev") / (frame.token + ".png");
  if (match->at("bev_drivable") != relative.generic_u8string())
    throw std::runtime_error("The road label mask path does not match this frame.");
  return &*match;
}

void ReadSegments(const json& entries, RoadLayer layer, bool occluded, const std::array<int, 2>& size,
                  std::vector<RoadLabelSegment>& output)
{
  if (!entries.is_array() || entries.size() > 100'000) throw std::runtime_error("Invalid road label segment list.");
  for (const auto& bounds : entries) {
    if (!bounds.is_array() || bounds.size() != 4) throw std::runtime_error("Invalid road label coordinates.");
    RoadLabelSegment segment{{}, layer, occluded};
    for (std::size_t i = 0; i < segment.pixels.size(); ++i) {
      const auto& coordinate = bounds[i];
      if (!coordinate.is_number_integer() || coordinate < 0 || coordinate >= size[i % 2])
        throw std::runtime_error("Road label coordinates are outside the calibrated image.");
      segment.pixels[i] = coordinate.get<int>();
    }
    output.push_back(segment);
  }
}

void ReadBevVectors(const json& entries, RoadLayer layer, std::vector<RoadBevSegment>& output)
{
  if (!entries.is_array() || entries.size() > 100'000) throw std::runtime_error("Invalid BEV vectors.");
  for (const auto& entry : entries) {
    if (!entry.is_array() || entry.size() != 4) throw std::runtime_error("Invalid BEV vector coordinates.");
    RoadBevSegment segment{{}, layer};
    for (std::size_t i = 0; i < segment.meters.size(); ++i) {
      const auto& coordinate = entry[i];
      if (!coordinate.is_number() || coordinate < -40 || coordinate > 40)
        throw std::runtime_error("BEV vectors are outside the road label grid.");
      segment.meters[i] = coordinate.get<float>();
    }
    output.push_back(segment);
  }
}

void CheckBevPose(const json& pose)
{
  if (!pose.is_array() || pose.size() != 3 || std::any_of(pose.begin(), pose.end(), [](const auto& row) {
        return !row.is_array() || row.size() != 3;
      })) throw std::runtime_error("Invalid BEV ego-to-world matrix dimensions.");
  const auto matrix = pose.get<std::array<std::array<double, 3>, 3>>();
  const Eigen::Vector2d forward(matrix[0][0], matrix[1][0]), left(matrix[0][1], matrix[1][1]);
  if (matrix[2] != std::array<double, 3>{0., 0., 1.} || !std::isfinite(matrix[0][2]) || !std::isfinite(matrix[1][2]) ||
      !forward.allFinite() || std::abs(forward.squaredNorm() - 1.) > 1e-6 ||
      !left.isApprox(Eigen::Vector2d(-forward.y(), forward.x()), 1e-6))
    throw std::runtime_error("Invalid ego-to-world transform in the BEV road labels.");
}

std::string CopyBevMask(const fs::path& source, const fs::path& destination, const json& row)
{
  // Validate the PNG header before decoding so the decoder only allocates the expected raster.
  constexpr std::array<unsigned char, 26> header{137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13,
    'I', 'H', 'D', 'R', 0, 0, GridSize >> 8, GridSize & 255, 0, 0, GridSize >> 8, GridSize & 255, 8, 0};
  if (!fs::is_regular_file(source)) throw std::runtime_error("The BEV drivable mask is missing.");
  const auto size = fs::file_size(source);
  if (size < header.size() || size > 1024 * 1024) throw std::runtime_error("Invalid BEV drivable mask size.");
  std::ifstream input(source, std::ios::binary);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(size));
  if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
      input.peek() != std::char_traits<char>::eof() || !std::equal(header.begin(), header.end(), bytes.begin()))
    throw std::runtime_error("Expected an 8-bit grayscale BEV mask with the calibrated grid size.");
  const auto mask = cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
  cv::Mat non_binary;
  if (mask.rows != GridSize || mask.cols != GridSize || mask.type() != CV_8UC1)
    throw std::runtime_error("Could not decode the BEV drivable mask.");
  cv::inRange(mask, cv::Scalar(1), cv::Scalar(254), non_binary);
  if (cv::countNonZero(non_binary) || row.at("drivable_cells") != cv::countNonZero(mask))
    throw std::runtime_error("The BEV mask cells differ from the road label report.");
  std::ofstream output(destination, std::ios::binary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  output.close();
  const auto digest = FileDigest(destination);
  if (row.contains("bev_sha256") && row.at("bev_sha256") != digest)
    throw std::runtime_error("The BEV mask digest differs from the road label report.");
  return digest;
}
}

bool IsRoadLabelReport(const fs::path& file)
{
  std::ifstream input(file, std::ios::binary);
  std::array<char, 256> header;
  input.read(header.data(), header.size());
  const std::string_view prefix(header.data(), static_cast<std::size_t>(input.gcount()));
  return prefix.find("\"type\"") != prefix.npos &&
         (prefix.find(ReportType) != prefix.npos || prefix.find(ArgoverseReportType) != prefix.npos);
}

std::shared_ptr<const RoadLabelReport> ReadRoadLabelReport(const fs::path& file, const PreparedSession& session)
{
  std::error_code error;
  const auto size = fs::file_size(file, error);
  if (error || size == 0 || size > 256 * 1024 * 1024)
    throw std::runtime_error("The road label report is unreadable or too large.");
  std::ifstream input(file, std::ios::binary);
  auto document = json::parse(input);
  if (!document.is_object() || document.at("schema_version") != 1 ||
      document.at("bev").at("shape") != json::array({GridSize, GridSize}) ||
      document.at("bev").at("cell_m") != .25 ||
      !document.at("frames").is_object() || document.at("frames").empty())
    throw std::runtime_error("Unsupported road label report.");
  const auto& type = document.at("type");
  const auto& map = document.at("map");
  std::string_view dataset;
  if (type == ReportType && map.at("archive_sha256") == ArchiveHash) dataset = "nuscenes";
  else if (type == ArgoverseReportType) {
    dataset = "argoverse2";
    const auto& log = map.at("log_id");
    const auto& hashes = map.at("files_sha256");
    if (!hashes.is_object() || hashes.size() != 3 ||
        !std::all_of(hashes.begin(),hashes.end(),[](const auto& row) {
          const auto& hash = row.template get_ref<const std::string&>();
          return hash.size() == 64 && hash.find_first_not_of("0123456789abcdef") == std::string::npos;
        }) || !std::all_of(document.at("frames").begin(),document.at("frames").end(),[&](const auto& row) {
          return row.at("scene") == log;
        })) throw std::runtime_error("Invalid Argoverse 2 map provenance.");
  } else throw std::runtime_error("Unsupported road label map source.");
  if (!RoadRecordingMatches(document, session.manifest))
    throw std::runtime_error("The road labels belong to a different recording.");
  return std::make_shared<RoadLabelReport>(RoadLabelReport{file.parent_path(), std::move(document),dataset});
}

std::optional<RoadLabelFrame> FindRoadLabels(const RoadLabelReport& report, const SessionFrame& frame,
                                            const SessionCamera& camera)
{
  const auto* match = FindFrameRow(report, frame);
  if (!match || !camera.geometry) return std::nullopt;
  const auto& cameras = match->at("cameras");
  const auto image = cameras.find(camera.channel);
  if (image == cameras.end()) return std::nullopt;
  const auto& size = camera.geometry->image_size;
  const auto relative = fs::path("bev") / (frame.token + ".png");
  if (image->at("image_size") != size) throw std::runtime_error("The road label dimensions do not match this camera.");

  RoadLabelFrame result;
  result.bev_mask = report.root / relative;
  const auto& layers = image->at("layers");
  const auto vectors = match->find("bev_vectors_xy_m");
  constexpr std::pair<const char*, RoadLayer> names[]{{"drivable_boundary", RoadLayer::DrivableBoundary},
    {"road_divider", RoadLayer::RoadDivider}, {"lane_divider", RoadLayer::LaneDivider}, {"ped_crossing", RoadLayer::Crossing}};
  for (const auto& [name, layer] : names) {
    const auto& entries = layers.at(name);
    ReadSegments(entries.at("depth_occluded"), layer, true, size, result.segments);
    ReadSegments(entries.at("projected"), layer, false, size, result.segments);
    if (vectors != match->end()) ReadBevVectors(vectors->at(name), layer, result.bev_vectors);
  }
  return result;
}

std::string ExportRoadLabelSubset(const RoadLabelReport& source, const PreparedSession& exported, const fs::path& file,
                                  const fs::path& source_manifest)
{
  const auto& report = source.report;
  const auto& bev = report.at("bev");
  if (bev.at("origin_ego_xy_m") != json::array({-40, -40}) ||
      bev.at("vector_order") != json::array({"x0", "y0", "x1", "y1"}))
    throw std::runtime_error("The road label report does not contain the BEV coordinates needed for training.");
  fs::create_directories(file.parent_path() / "bev");
  auto rows = json::object();
  for (const auto& frame : exported.frames) {
    const auto* row = FindFrameRow(source, frame);
    if (!row || !row->contains("bev_vectors_xy_m"))
      throw std::runtime_error("The road label report does not cover selected frame " + frame.token + ".");
    const auto& cameras = row->at("cameras");
    if (!cameras.is_object() || cameras.size() != frame.cameras.size())
      throw std::runtime_error("Road labels do not cover all exported camera channels for " + frame.token + ".");
    for (const auto& camera : frame.cameras) {
      if (!FindRoadLabels(source, frame, camera))
        throw std::runtime_error("Road labels are missing for " + frame.token + " / " + camera.channel + ".");
    }
    CheckBevPose(row->at("world_xy_from_bev"));
    const auto mask = fs::u8path(row->at("bev_drivable").get<std::string>());
    rows[frame.token] = *row;
    rows[frame.token]["bev_sha256"] = CopyBevMask(source.root / mask, file.parent_path() / mask, *row);
  }
  if (!RoadRecordingMatches(report, source_manifest))
    throw std::runtime_error("The prepared recording changed during the road label export.");
  nlohmann::ordered_json subset{{"type", report.at("type")}, {"schema_version", 1},
    {"prepared_sha256", FileDigest(exported.manifest)}, {"source_prepared_sha256", report.at("prepared_sha256")},
    {"map", report.at("map")}, {"bev", bev}, {"visibility", report.at("visibility")}, {"frames", std::move(rows)}};
  if (report.contains("prepared_scene")) subset["source_prepared_scene"] = report.at("prepared_scene");
  if (report.contains("geometry_source")) subset["geometry_source"] = report.at("geometry_source");
  std::ofstream output(file, std::ios::binary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output << subset.dump() << '\n';
  output.close();
  return FileDigest(file);
}
}

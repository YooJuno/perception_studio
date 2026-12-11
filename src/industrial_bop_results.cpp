#include "industrial_segmentation.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace perception::industrial {
namespace {
std::vector<std::string> CsvFields(const std::string& row)
{
  std::vector<std::string> result(1);
  bool quoted = false;
  for (const char c : row) {
    if (c == '"') quoted = !quoted;
    else if (c == ',' && !quoted) result.emplace_back();
    else if (c != '\r') result.back().push_back(c);
  }
  if (quoted) throw std::runtime_error("Unclosed quote in BOP result");
  return result;
}

template<std::size_t Size>
std::array<double, Size> Numbers(const std::string& data)
{
  std::istringstream stream(data);
  stream.imbue(std::locale::classic());
  std::array<double, Size> result{};
  for (auto& value : result) {
    if (!(stream >> value) || !std::isfinite(value)) throw std::runtime_error("Invalid numeric field in BOP result");
  }
  if (!(stream >> std::ws).eof()) throw std::runtime_error("Unexpected value in BOP result");
  return result;
}

int Id(const std::string& field)
{
  const auto value = Numbers<1>(field)[0];
  if (value < 0 || value > 999999 || value != std::floor(value)) throw std::runtime_error("Invalid BOP result ID");
  return static_cast<int>(value);
}
}

Pose BopInputPose(const Eigen::Matrix3d& basis, const Eigen::Vector3d& position_mm)
{
  // Publishers can serialize rotations at reduced precision. Remove small
  // scale and shear while rejecting axes that cannot represent a rotation.
  if (!basis.allFinite() || !position_mm.allFinite() || basis.determinant() <= 0 ||
      (basis.transpose() * basis - Eigen::Matrix3d::Identity()).norm() > .02) {
    throw std::runtime_error("Invalid BOP rotation");
  }
  const Eigen::JacobiSVD<Eigen::Matrix3d> svd(basis, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Pose pose = Pose::Identity();
  pose.linear() = svd.matrixU() * svd.matrixV().transpose();
  pose.translation() = .001 * position_mm;
  return pose;
}

std::vector<BopPrediction> BopPredictions(const std::filesystem::path& file, int scene, int image, int object)
{
  std::ifstream input(file);
  if (!input) throw std::runtime_error("Cannot open " + file.u8string());
  std::string line;
  const std::vector<std::string> expected{"scene_id", "im_id", "obj_id", "score", "R", "t", "time"};
  if (!std::getline(input, line)) throw std::runtime_error("Empty BOP result");
  if (line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
  if (CsvFields(line) != expected) throw std::runtime_error("Expected the BOP 6D pose CSV header");
  std::vector<BopPrediction> predictions;
  while (std::getline(input, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    const auto fields = CsvFields(line);
    if (fields.size() != expected.size()) throw std::runtime_error("Invalid BOP result row");
    if (Id(fields[0]) != scene || Id(fields[1]) != image || Id(fields[2]) != object) continue;
    const auto rotation = Numbers<9>(fields[4]);
    const auto translation = Numbers<3>(fields[5]);
    Eigen::Matrix3d basis;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) basis(i,j) = rotation[3*i+j];
    const Eigen::Vector3d position(translation[0], translation[1], translation[2]);
    predictions.push_back({BopInputPose(basis, position),
                           Numbers<1>(fields[3])[0], Numbers<1>(fields[6])[0]});
  }
  std::stable_sort(predictions.begin(), predictions.end(),
                   [](const auto& a, const auto& b) { return a.score > b.score; });
  return predictions;
}
}

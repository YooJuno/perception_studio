#include "grasp_validation.hpp"
#include "content_digest.hpp"

#include <cmath>
#include <fstream>
#include <map>
#include <set>

namespace perception {
using nlohmann::json;

json ReadGraspJson(const std::filesystem::path& file, const std::string& expected, std::string* digest)
{
  if (std::filesystem::is_symlink(file) || !std::filesystem::is_regular_file(file) ||
      std::filesystem::file_size(file) > 16'000'000) throw std::runtime_error("Choose a grasp review report under 16 MB");
  std::ifstream stream(file, std::ios::binary);
  std::string data(std::filesystem::file_size(file), '\0');
  if (!stream.read(data.data(), static_cast<std::streamsize>(data.size())) ||
      (!expected.empty() && expected != ContentSha256(data))) throw std::runtime_error("Grasp study report changed");
  if (digest) *digest = ContentSha256(data);
  return json::parse(data);
}

const json& GraspView(const json& report, const json& fold, const char* role)
{
  for (const auto& view : report.at("views"))
    if (view.at("id") == fold.at(role) && view.at("model") == fold.at("model")) return view;
  throw std::runtime_error("Missing camera in grasp comparison");
}

namespace {
void Require(bool valid)
{
  if (!valid) throw std::runtime_error("Inconsistent grasp sensor validation");
}

void ValidateSummary(const json& summary, std::size_t expected)
{
  for (auto method : kGraspMethods) {
    std::size_t total = 0;
    for (auto key : kGraspResults) {
      const auto& count = summary.at(method).at(key);
      Require(count.is_number_unsigned() && count <= expected);
      total += count.get<std::size_t>();
    }
    Require(total == expected);
  }
}

void ValidateEvidence(const json& row)
{
  Require(row.at("target_voxels").is_number_unsigned());
  for (auto field : {"left_finger", "right_finger", "palm", "approach", "occupied_fraction"})
    Require(row.at(field).is_number() && row.at(field) >= 0. && row.at(field) < 1e5);
  const auto* result = row.at("collision").get<bool>() ? "collision" :
                       row.at("empty").get<bool>() ? "empty" :
                       row.at("target_voxels") < 3 ? "insufficient_target" : "clear";
  Require(row.at("outcome") == result);
  const auto& jaw = row.at("jaw_uv");
  if (!jaw.is_null()) {
    Require(jaw.is_array() && jaw.size() == 4);
    for (const auto& xy : jaw) {
      Require(xy.is_array() && xy.size() == 2);
      for (const auto& v : xy) Require(v.is_number() && std::abs(v.get<double>()) < 1e6);
    }
  }
}
}

void ValidateGraspFolds(const json& report)
{
  if (!report.contains("sensor_validation")) return;
  const auto& validation = report.at("sensor_validation");
  const auto& folds = validation.at("folds");
  Require(validation.at("protocol") == "XYZ-IBD sensor holdout v1" && validation.at("minimum_target_voxels") == 3 &&
          validation.at("target_voxel_m") == .005 && folds.is_array() && !folds.empty() && folds.size() <= 96 &&
          report.at("instance").is_number_unsigned() && report.at("instance") < 21);
  ValidateSummary(validation.at("summary"), folds.size());
  auto remaining = validation.at("summary");
  std::set<std::array<std::string, 3>> seen;
  std::map<std::array<std::string, 3>, json> baseline;
  std::set<unsigned> captures;
  for (const auto& fold : folds) {
    Require(fold.at("capture").is_number_unsigned() && fold.at("capture") < 1'000'000);
    captures.insert(fold.at("capture").get<unsigned>());
    Require(seen.insert(std::array<std::string, 3>{fold.at("model"), fold.at("source"), fold.at("support")}).second);
    std::set<std::string> sensors, depths;
    for (auto role : kGraspRoles) {
      const auto& view = GraspView(report, fold, role);
      const auto sensor = view.at("sensor").get<std::string>();
      Require(view.at("capture") == fold.at("capture") && sensors.insert(sensor).second &&
              view.at("id") == "xyzibd-" + fold.at("capture").dump() + "-" + sensor &&
              depths.insert(view.at("input_sha256").at("depth").get<std::string>()).second);
    }
    Require(sensors == std::set<std::string>{"photoneo", "realsense", "xyz"});
    const auto& proposals = GraspView(report, fold, "source").at("proposals");
    const auto validate = [&](const json& choice, int i, bool retry = false) {
      const auto method = kGraspMethods[i];
      const auto result = choice.at("outcome").get<std::string>();
      if (i < 2) {
        // Swapping the support and test cameras cannot change either single-view pick.
        const std::array<std::string,3> key{fold.at("model"), fold.at("source"), method};
        auto pick = choice;
        pick.erase("outcome");
        pick.erase("evidence");
        const auto [it, added] = baseline.emplace(key, pick);
        Require(added || it->second == pick);
      }
      if (!retry) {
        auto& n = remaining.at(method).at(result);
        Require(n > 0);
        n = n.get<std::size_t>() - 1;
      }
      if (result == "no_selection") {
        Require(!retry && choice.size() == 1);
        return;
      }
      Require(choice.at("candidate").is_number_unsigned() && choice.at("candidate") < proposals.size() &&
              choice.at("width_m").is_number() && choice.at("width_m") > 0. && choice.at("width_m") <= .1 &&
              choice.at("insertion_m").is_number() && choice.at("insertion_m") >= .01 && choice.at("insertion_m") <= .04);
      const auto& evidence = choice.at("evidence");
      for (auto role : kGraspRoles) ValidateEvidence(evidence.at(role));
      const auto& candidate = proposals.at(choice.at("candidate").get<std::size_t>());
      const auto extra = choice.at("width_m").get<double>() - candidate.at("width_m").get<double>();
      Require(std::abs(extra) < 1.e-8 || ((i % 2) && (std::abs(extra - .01) < 1.e-8 || std::abs(extra - .02) < 1.e-8)));
      const auto insertion = choice.at("insertion_m").get<double>();
      Require(insertion == .01 || insertion == .02 || insertion == .03 || insertion == .04);
      if (i == 0) Require(candidate.at("insertion_m") == choice.at("insertion_m"));
      const auto passes = [&](const char* role) {
        return !evidence.at(role).at("collision").get<bool>() && !evidence.at(role).at("empty").get<bool>();
      };
      Require(passes("source") && (i < 2 || passes("support")));
      Require(result == evidence.at("test").at("outcome"));
    };
    for (int i = 0; i < 4; ++i) validate(fold.at("policies").at(kGraspMethods[i]), i);
    if (fold.contains("arm_alternatives")) {
      const auto& others = fold.at("arm_alternatives");
      const auto& first = fold.at("policies").at("paired_opening");
      Require(others.is_array() && others.size() <= 79 && (others.empty() || first.contains("candidate")));
      std::set<std::pair<unsigned, double>> poses;
      const auto add = [&](const json& p) {
        Require(poses.emplace(p.at("candidate").get<unsigned>(), p.at("insertion_m").get<double>()).second);
      };
      if (!others.empty()) add(first);
      for (const auto& choice : others) {
        validate(choice, 3, true);
        add(choice);
      }
    }
  }
  Require(captures.size() * 12 == folds.size());
  ValidateSummary(remaining, 0);
}

void ValidateGraspStudy(const json& study)
{
  const auto& parts = study.at("parts");
  const auto& captures = study.at("captures");
  Require(study.at("schema_version") == 1 && study.at("scene") == 30 && parts.is_array() && parts.size() == 21 &&
          captures.is_array() && !captures.empty() && captures.size() <= 8);
  const auto per_part = captures.size() * 12;
  ValidateSummary(study.at("summary"), per_part * parts.size());
  auto remaining = study.at("summary");
  for (std::size_t i = 0; i < parts.size(); ++i) {
    const auto& part = parts.at(i);
    Require(part.at("instance") == i && part.at("sha256").get<std::string>().size() == 64);
    ValidateSummary(part.at("summary"), per_part);
    for (auto method : kGraspMethods)
      for (auto key : kGraspResults) {
        auto& n = remaining.at(method).at(key);
        const auto count = part.at("summary").at(method).at(key).get<std::size_t>();
        Require(n >= count);
        n = n.get<std::size_t>() - count;
      }
  }
  ValidateSummary(remaining, 0);
}
}

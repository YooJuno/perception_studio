#include "grasp_validation.hpp"

#include <stdexcept>

using namespace perception;
using nlohmann::json;

namespace {
void Reject(const json& data)
{
  try { ValidateGraspFolds(data); }
  catch (const std::exception&) { return; }
  throw std::runtime_error("Accepted an inconsistent camera split");
}

json Example()
{
  json report = {{"instance", 0u}, {"views", json::array()}};
  auto& validation = report["sensor_validation"];
  validation = {{"protocol", "XYZ-IBD sensor holdout v1"}, {"minimum_target_voxels", 3u}, {"target_voxel_m", .005}};
  for (auto method : kGraspMethods)
    for (auto key : kGraspResults) validation["summary"][method][key] = std::string(key) == "no_selection" ? 12u : 0u;
  const std::string sensors[]{"photoneo", "realsense", "xyz"};
  for (auto model : {"ggcnn", "ggcnn2"}) {
    for (int i = 0; i < 3; ++i) {
      const auto id = [&](int a) { return "xyzibd-0-" + sensors[a % 3]; };
      report["views"].push_back({{"id", id(i)}, {"model", model}, {"capture", 0u}, {"sensor", sensors[i]},
                                  {"input_sha256", {{"depth", id(i)}}}, {"proposals", json::array()}});
      for (int j : {1, 2}) {
        json fold = {{"source", id(i)}, {"support", id(i+j)}, {"test", id(i+3-j)}, {"capture", 0u}, {"model", model}};
        for (auto method : kGraspMethods) fold["policies"][method] = {{"outcome", "no_selection"}};
        validation["folds"].push_back(fold);
      }
    }
  }
  return report;
}
}

int main(int argc, char** argv)
{
  const auto fixture = Example();
  ValidateGraspFolds(fixture);
  auto wrong = fixture;
  auto& folds = wrong["sensor_validation"]["folds"];
  folds[0]["test"] = folds[0]["support"];
  Reject(wrong);
  wrong = fixture;
  wrong["views"][1]["input_sha256"] = fixture["views"][0]["input_sha256"];
  Reject(wrong);
  wrong = fixture;
  wrong["sensor_validation"]["summary"]["source"]["clear"] = 1u;
  Reject(wrong);
  wrong = fixture;
  wrong["sensor_validation"]["folds"][0]["arm_alternatives"] = json::array({{{"candidate", 1u}}});
  Reject(wrong);
  if (argc == 2) {
    const auto file = std::filesystem::u8path(argv[1]);
    const auto study = ReadGraspJson(file);
    ValidateGraspStudy(study);
    for (const auto& part : study.at("parts")) {
      const auto path = file.parent_path() / ("part-" + part.at("instance").dump()) / "report.json";
      const auto data = ReadGraspJson(path, part.at("sha256").get<std::string>());
      ValidateGraspFolds(data);
      if (data.at("sensor_validation").at("summary") != part.at("summary")) throw std::runtime_error("Part summary mismatch");
      auto altered = data;
      for (auto& fold : altered.at("sensor_validation").at("folds")) {
        if (fold.contains("arm_alternatives") && !fold.at("arm_alternatives").empty()) {
          fold.at("arm_alternatives").push_back(fold.at("policies").at("paired_opening"));
          Reject(altered);
          break;
        }
      }
      altered = data;
      for (auto& fold : altered.at("sensor_validation").at("folds")) {
        auto& choice = fold.at("policies").at("source");
        if (choice.contains("candidate")) {
          choice.at("evidence").at("test").at("outcome") = "tampered";
          Reject(altered);
          break;
        }
      }
    }
  }
}

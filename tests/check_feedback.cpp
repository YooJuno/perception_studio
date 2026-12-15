#include "feedback_review.hpp"

using namespace perception::feedback;

int main()
{
  Json row{
    {"scene", "drive"}, {"common_s", .5}, {"horizon_s", 1.},
    {"reference", Json::array({Json::array({0.}), Json::array({.5}), Json::array({1.})})},
  };
  for (int i = 0; i < 4; ++i) {
    Json first{{"error_m", 0.}, {"support", nullptr}, {"plan", Json::array()}};
    if (i >= 2) {
      first["support"] = 1.;
      first["camera_delta_m"] = first["lidar_delta_m"] = 0.;
    }
    Json trace = Json::array({first, Json{{"error_m", .2}, {"support", nullptr}}});
    if (i) trace.push_back(Json{{"error_m", .5}, {"support", nullptr}});
    trace.back()["outcome"] = i ? "complete" : "pose limit";
    row["traces"].push_back(trace);
    row["summaries"].push_back(Json{{"seconds", i ? 1. : .5}, {"ade_m", .2}, {"outcome", trace.back()["outcome"]},
                                     {"policy_p95_ms", 1.}, {"jerk_rms", nullptr}, {"progress", nullptr}});
  }
  Json data{{"type", "SensorFeedback"}, {"schema_version", 1}, {"traffic", "recorded"},
            {"dataset", "kitti-raw"}, {"annotated_boxes", false}, {"skipped_scenes", Json::array()},
            {"policies", {"motion", "logged", "fusion", "blend"}}, {"segments", Json::array({row})}};
  auto result = Parse(data, "drive/report.json");
  if (result.Image() != fs::path("drive") / "0-2-0.jpg" || result.segments.at(0).common != .5 ||
      result.segments.at(0).policies[2].frames.at(0).camera_delta != 0.)
    throw std::runtime_error("Wrong sensor feedback selection");
  auto reject = [&](const char* field, Json value) {
    auto invalid = data;
    invalid[Json::json_pointer(field)] = value;
    try { Parse(invalid, "report.json"); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error(std::string("Accepted invalid field ") + field);
  };
  reject("/segments/0/reference/1/0", 0.);
  reject("/segments/0/common_s", 1.);
  reject("/segments/0/summaries/0/ade_m", .1);
  reject("/segments/0/traces/2/0/lidar_delta_m", -1.);
  reject("/annotated_boxes", true);
  reject("/dataset", "unknown");
  data["schema_version"] = 2;
  data["policies"].push_back("neural");
  data["segments"][0]["traces"].push_back(row["traces"][2]);
  data["segments"][0]["summaries"].push_back(row["summaries"][2]);
  data["network"] = Json{{"frames", 10}, {"epochs", 10}, {"ade_m", 1.}, {"fde_m", 2.},
                         {"ridge_ade_m", .8}, {"ridge_fde_m", 1.7}, {"device", "cpu"}};
  for (const auto name : {"drive", "test"}) {
    data["network"]["folds"].push_back(Json{{"test_scene", name}, {"training_frames", 5}, {"test_frames", 5},
      {"training_scenes", Json::array({std::string(name) == "test" ? "drive" : "test"})}, {"ade_m", 1.}, {"fde_m", 2.}});
  }
  data["segments"][0]["summaries"][4]["ade_m"] = .5;
  data["segments"][0]["traces"][4][1]["error_m"] = .5;
  result = Parse(data, "drive/report.json");
  if (result.Image() != fs::path("drive") / "0-4-0.jpg" || result.LargestDifference(false) != 0 ||
      result.LargestDifference(true) != -1)
    throw std::runtime_error("Wrong fusion network selection");
  reject("/network/folds/0/training_scenes/0", "drive");
  reject("/network/folds/0/test_frames", 6);
  reject("/network/ade_m", 0.);
  reject("/segments/0/scene", "untrained");
  reject("/policies/4", "unexpected");
  for (auto& fold : data["network"]["folds"])
    for (const auto name : {"camera", "lidar", "both"})
      fold["input_check"][name] = Json{{"ade_m", 1.}, {"fde_m", 2.}};
  data["network"]["folds"][1]["input_check"]["lidar"]["ade_m"] = 2.;
  result = Parse(data, "drive/report.json");
  if (!result.network->checks || result.network->checks->at(1).ade != 1.5)
    throw std::runtime_error("Wrong aggregate input sensitivity");
  reject("/network/folds/0/input_check/camera/ade_m", -1.);
}

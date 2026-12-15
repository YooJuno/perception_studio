#pragma once

#include <lidar_viewer/data_io.hpp>

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string_view>
#include <vector>

namespace perception::industrial {
using Json = nlohmann::json;
using Pose = Eigen::Isometry3d;

struct Result {
  Json report;
  std::vector<Vec3> observed;
  std::vector<Vec3> aligned_model;
  std::vector<Vec3> baseline_model{};
};

struct Calibration {
  Pose camera;
  bool fixed_camera;
  bool accepted;
  Json report;
};

struct ObjectFit {
  Pose camera_from_object;
  bool accepted;
  Result result;
};

struct TcpSymmetryRange {
  double max_translation_m{};
  double max_rotation_deg{};
  Pose alternate = Pose::Identity();
};

Json ReadJson(const std::filesystem::path& file);
void SaveReport(const std::filesystem::path& file, const Json& report);
Pose ReadPose(const Json& data, const std::string& name);
Json WritePose(const Pose& pose);
double PoseRotationDifferenceDegrees(const Pose& first, const Pose& second);
TcpSymmetryRange BopTcpSymmetryRange(const Json& model_info, const Pose& object_tcp);
bool IsFoundationPoseInference(const Json& inference);
std::filesystem::path Asset(const std::filesystem::path& root, const Json& value);
std::filesystem::path ModelRuntimePython(const std::filesystem::path& directory);
double Positive(const Json& value, const char* field);
std::optional<double> CaptureSkewMilliseconds(const Json& row);
Calibration Calibrate(const Json& config, const std::filesystem::path& root);
ObjectFit FitObject(const Json& config, const std::filesystem::path& root);
Result RunJob(const std::filesystem::path& file);
Result ApplyFoundationPoseGuidance(Result pose, const std::filesystem::path& setup);

struct DatasetView {
  std::filesystem::path scene;
  std::string sensor;
  std::vector<int> images;
};

struct Dataset {
  std::filesystem::path root;
  std::vector<DatasetView> views;
};

struct Instance {
  int id;
  int model;
  double visibility;
};

Dataset OpenBop(const std::filesystem::path& root);
std::vector<Instance> BopInstances(const DatasetView& view, int image);
Result FitBop(const Dataset& dataset, std::size_t view, int image, int instance);

void OpenWindow();
void DrawWindow();
void OpenJob(const std::filesystem::path& file);
void OpenDataset(const std::filesystem::path& folder, bool fit_first = false);
void OpenAutomaticDataset(const std::filesystem::path& folder, std::string_view method);
void ReleaseMaskPreview();
void WaitForIndustrialTasks();
void ReleaseStudyPreview();
std::optional<int> RunCommand(const std::vector<std::string>& arguments);
}

#include "driving_lidar_library.hpp"

#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace perception {
namespace lv = lidar_viewer;

void DrivingLidarLibrary::StartExample(const lv::ExampleDefinition& item)
{
  if (Pending()) return;
  error_.clear();
  auto example = std::make_unique<lv::ExampleDataset>(item.kind);
  example->Start(item.HasLivoxMotion());
  example_ = std::move(example);
}

void DrivingLidarLibrary::ChooseBag(const std::filesystem::path& path)
{
  bag_ = path;
  topics_.clear();
  imu_topic_.fill(0);
  error_.clear();
  if (!RosbagInputAvailable()) {
    error_ = "This build does not include ROS 2 bag support.";
    return;
  }
  topics_request_ = std::async(std::launch::async, ReadBagPointTopics, path);
}

void DrivingLidarLibrary::Close()
{
  bag_.clear();
  ready_.reset();
  error_.clear();
}

bool DrivingLidarLibrary::Pending() const
{
  return topics_request_.valid() || example_ || ready_;
}

std::optional<LidarInput> DrivingLidarLibrary::TakeRecording()
{
  if (example_ && !example_->Progress().Active()) {
    const auto progress = example_->Progress();
    if (progress.stage == lv::ExampleStage::Ready)
      ready_ = LidarInput{example_->Directory(), {}, {}};
    example_.reset();
    if (progress.stage == lv::ExampleStage::Failed)
      throw std::runtime_error(progress.error.empty() ? "Could not download the LiDAR recording." : progress.error);
  }
  if (topics_request_.valid() && topics_request_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    try {
      topics_ = topics_request_.get();
      if (!topics_.empty()) {
        const auto preferred = std::find_if(topics_.begin(), topics_.end(), [](const auto& topic) { return topic.name == "/b2/points"; });
        topic_ = preferred == topics_.end() ? 0 : static_cast<std::size_t>(preferred - topics_.begin());
      } else error_ = "No supported point cloud topics were found.";
    } catch (const std::exception& error) { error_ = error.what(); }
  }
  auto recording = std::exchange(ready_, {});
  if (recording) bag_.clear();
  return recording;
}

void DrivingLidarLibrary::Draw()
{
  if (ImGui::SmallButton("Back to datasets")) {
    Close();
    return;
  }
  ImGui::Separator();
  if (!error_.empty()) ImGui::TextWrapped("%s", error_.c_str());
  ImGui::TextUnformatted(bag_.filename().u8string().c_str());
  if (topics_request_.valid()) ImGui::TextDisabled("Reading point cloud topics…");
  if (topics_.empty()) return;
  ImGui::SetNextItemWidth(std::min(350.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::BeginCombo("Point cloud topic", topics_[topic_].name.c_str())) {
    for (std::size_t index = 0; index < topics_.size(); ++index) {
      if (ImGui::Selectable(topics_[index].name.c_str(), index == topic_)) topic_ = index;
    }
    ImGui::EndCombo();
  }
  ImGui::SetNextItemWidth(std::min(350.f, ImGui::GetContentRegionAvail().x));
  ImGui::InputTextWithHint("IMU topic", "Auto-detect", imu_topic_.data(), imu_topic_.size());
  if (ImGui::Button("Open in Scene")) {
    ready_ = LidarInput{bag_, topics_[topic_].name, imu_topic_.data()};
  }
}

std::optional<lv::ExampleProgress> DrivingLidarLibrary::ExampleProgress() const
{
  if (example_) return example_->Progress();
  return {};
}

void DrivingLidarLibrary::CancelExample()
{
  if (example_) example_->Cancel();
}
}

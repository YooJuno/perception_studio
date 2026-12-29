#include "driving_lidar_library.hpp"

#include <imgui.h>
#include <algorithm>
#include <chrono>
#include <utility>

namespace perception {
namespace lv = lidar_viewer;

void DrivingLidarLibrary::OpenExamples(bool motion_only)
{
  page_ = Page::Examples;
  motion_only_ = motion_only;
  search_.fill(0);
  error_.clear();
  if (!example_ && selection_ && motion_only && !lv::DrivingExample(*selection_).HasLivoxMotion()) selection_.reset();
}

void DrivingLidarLibrary::ChooseBag(const std::filesystem::path& path)
{
  page_ = Page::Bag;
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
  page_ = Page::None;
  ready_.reset();
  if (example_) example_->Cancel();
}

bool DrivingLidarLibrary::Pending() const
{
  return topics_request_.valid() || example_ || ready_;
}

std::optional<LidarInput> DrivingLidarLibrary::TakeRecording()
{
  if (example_ && !example_->Progress().Active()) {
    const auto progress = example_->Progress();
    if (page_ == Page::Examples && progress.stage == lv::ExampleStage::Ready)
      ready_ = LidarInput{example_->Directory(), {}, {}};
    else if (progress.stage == lv::ExampleStage::Failed) error_ = progress.error;
    example_.reset();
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
  if (recording) page_ = Page::None;
  return recording;
}

void DrivingLidarLibrary::Draw()
{
  if (ImGui::SmallButton("Back to recordings")) {
    Close();
    return;
  }
  ImGui::Separator();
  if (!error_.empty()) ImGui::TextWrapped("%s", error_.c_str());
  if (page_ == Page::Bag) DrawBag();
  else if (page_ == Page::Examples) DrawExamples();
}

void DrivingLidarLibrary::DrawBag()
{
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

void DrivingLidarLibrary::DrawExamples()
{
  ImGui::SetNextItemWidth(std::min(320.f, ImGui::GetContentRegionAvail().x));
  ImGui::InputTextWithHint("##ExampleSearch", "Search LiDAR recordings", search_.data(), search_.size());
  ImGui::SameLine();
  if (ImGui::Checkbox("LiDAR + IMU", &motion_only_) && motion_only_ && selection_ &&
      !lv::DrivingExample(*selection_).HasLivoxMotion()) selection_.reset();
  const ImGuiTextFilter filter(search_.data());
  ImGui::BeginDisabled(bool(example_));
  if (ImGui::BeginChild("##LidarExampleList", {0.f, std::max(100.f, ImGui::GetContentRegionAvail().y - 146.f)},
                        ImGuiChildFlags_Borders)) {
    for (const auto& item : lv::DrivingExamples()) {
      if (motion_only_ && !item.HasLivoxMotion()) continue;
      const auto text = std::string(item.title) + " " + item.sensor + " " + item.dataset;
      if (!filter.PassFilter(text.c_str())) continue;
      ImGui::PushID(item.id);
      if (ImGui::Selectable(item.title, selection_ == item.kind)) selection_ = item.kind;
      ImGui::SetItemTooltip("%s · %s", item.dataset, item.sensor);
      ImGui::PopID();
    }
  }
  ImGui::EndChild();
  if (selection_) {
    const auto& item = lv::DrivingExample(*selection_);
    ImGui::TextUnformatted(item.title);
    ImGui::TextDisabled("%s · %.1f MB", item.sensor, static_cast<double>(item.TotalBytes()) / 1.e6);
    if (ImGui::Button("Open recording")) {
      try {
        error_.clear();
        example_ = std::make_unique<lv::ExampleDataset>(item.kind);
        example_->Start(item.HasLivoxMotion());
      } catch (const std::exception& error) {
        example_.reset();
        error_ = error.what();
      }
    }
    ImGui::SetItemTooltip("Download any missing files and open the recording in Scene.");
  }
  ImGui::EndDisabled();
  if (example_) {
    const auto progress = example_->Progress();
    const auto bytes = example_->Definition().TotalBytes();
    const auto fraction = bytes ? std::min(1.f, static_cast<float>(progress.bytes) / static_cast<float>(bytes)) : 0.f;
    ImGui::ProgressBar(fraction, {-1.f, 0.f}, progress.stage == lv::ExampleStage::Preparing ? "Preparing scans…" : nullptr);
    if (ImGui::SmallButton("Cancel")) example_->Cancel();
  }
}
}

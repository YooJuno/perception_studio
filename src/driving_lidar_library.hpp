#pragma once

#include "perception/lidar_input.hpp"
#include <lidar_viewer/bag_io.hpp>
#include <lidar_viewer/example_dataset.hpp>

#include <array>
#include <future>
#include <memory>

namespace perception {
class DrivingLidarLibrary {
public:
  void StartExample(const lidar_viewer::ExampleDefinition& item);
  void ChooseBag(const std::filesystem::path& path);
  bool ChoosingBag() const { return !bag_.empty(); }
  void Close();
  bool Pending() const;
  std::optional<LidarInput> TakeRecording();
  void Draw();
  void DrawProgress();
  std::optional<lidar_viewer::ExampleProgress> ExampleProgress() const;
  void CancelExample();

private:
  std::array<char, 256> imu_topic_{};
  std::unique_ptr<lidar_viewer::ExampleDataset> example_;
  std::filesystem::path bag_;
  std::future<std::vector<BagPointTopic>> topics_request_;
  std::vector<BagPointTopic> topics_;
  std::size_t topic_{};
  std::optional<LidarInput> ready_;
  std::string error_;
};
}

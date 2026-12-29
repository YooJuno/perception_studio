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
  void OpenExamples(bool motion_only);
  void ChooseBag(const std::filesystem::path& path);
  bool Open() const { return page_ != Page::None; }
  void Close();
  bool Pending() const;
  std::optional<LidarInput> TakeRecording();
  void Draw();

private:
  enum class Page { None, Examples, Bag };
  void DrawExamples();
  void DrawBag();
  Page page_{};
  bool motion_only_{};
  std::array<char, 128> search_{};
  std::array<char, 256> imu_topic_{};
  std::optional<lidar_viewer::ExampleKind> selection_;
  std::unique_ptr<lidar_viewer::ExampleDataset> example_;
  std::filesystem::path bag_;
  std::future<std::vector<BagPointTopic>> topics_request_;
  std::vector<BagPointTopic> topics_;
  std::size_t topic_{};
  std::optional<LidarInput> ready_;
  std::string error_;
};
}

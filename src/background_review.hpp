#pragma once

#include "mapping_canvas.hpp"
#include <nlohmann/json_fwd.hpp>

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace perception {
std::vector<Vec3> ReadBenchmarkCloud(const std::filesystem::path& folder, const std::filesystem::path& file);

class BackgroundReview {
public:
  BackgroundReview(const std::filesystem::path& root, const nlohmann::json& data);
  void Draw();
  bool IsRevisit() const { return revisit_; }
  bool JulySource() const { return july_; }

private:
  struct Counts {
    std::size_t recovered{}, confirmed{}, contradicted{}, unverified{};
  };
  struct Result {
    std::size_t targets{};
    std::array<Counts, 4> counts{};
  };
  struct Case {
    std::string scan;
    Result result;
    std::array<std::filesystem::path, 3> layers;
    std::array<std::array<std::filesystem::path, 4>, 4> evidence;
  };
  std::filesystem::path folder_;
  std::string dataset_;
  Result total_;
  std::vector<Case> cases_;
  std::array<std::vector<Vec3>, 3> scene_;
  std::vector<Vec3> focus_;
  std::array<std::vector<Vec3>, 4> checks_;
  lidar_viewer::mapping_ui::MapView camera_;
  int index_{}, method_{3};
  bool show_all_{true}, revisit_{}, july_{};
  std::array<bool, 6> enabled_{true, false, true, true, false, true};
  void Select(int index, int method);
  void DrawMap();
};
}

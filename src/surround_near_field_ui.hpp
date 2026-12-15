#pragma once

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace perception::surround {
class NearFieldPanel {
public:
  void Prepare(const std::filesystem::path& path);
  void Draw(float side) const;
  void Controls();
private:
  struct Return { float x, y, z; bool road; int label; };
  struct Corridor {
    std::optional<float> first;
    float left{};
    int road_slices{};
  };
  float Height(const Return& point) const;
  Corridor Measure(float sign, float bumper) const;
  Corridor front_reading_, rear_reading_;
  std::filesystem::path source_;
  std::vector<Return> returns_;
  std::optional<std::array<float, 3>> plane_, reference_plane_;
  bool use_ground_ = true, show_reference_ = false;
  float width_ = 2.2f, length_ = 8.f, front_ = 3.6f, rear_ = 1.1f, minimum_ = .22f;
  std::string error_;
};
}

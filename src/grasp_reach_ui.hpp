#pragma once
#include "grasp_validation.hpp"
#include <array>
#include <vector>

namespace perception {
struct GraspReachView {
  std::array<float, 5> fixture{.50f, 0.f, 1.f, 0.f, .16f};
  std::vector<std::array<float, 6>> equipment;
  int edit_box{};
  nlohmann::json result;
  const nlohmann::json* selected{};
  int method = 3, filter = 0, index = 0, step = 5;
  bool use_retry{}, show_contact{true}, has_intervals{};
  bool Settings();
  void Load(nlohmann::json data);
  const nlohmann::json* Draw(bool has_source);
};
}

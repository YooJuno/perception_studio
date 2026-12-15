#pragma once
#include "grasp_validation.hpp"
#include <array>

namespace perception {
struct GraspReachView {
  std::array<float, 5> fixture{.50f, 0.f, 1.f, 0.f, .16f};
  nlohmann::json result;
  const nlohmann::json* selected{};
  int method = 3, filter = 0, index = 0, step = 5;
  bool use_retry{};
  bool Settings();
  void Load(nlohmann::json data);
  const nlohmann::json* Draw(bool has_source);
};
}

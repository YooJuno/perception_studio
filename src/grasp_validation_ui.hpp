#pragma once
#include "grasp_validation.hpp"
#include "scene.hpp"

namespace perception {
struct GraspFoldView {
  int method = 3, alternative = -1;
  const nlohmann::json& Pick(const nlohmann::json& fold) const;
  std::size_t index{};
  std::array<studio::render::Texture, 3> images{};
  std::array<std::string, 3> files{};
  bool aggregate = true;

  void Draw(const nlohmann::json& report, const nlohmann::json& study,
            studio::render::Texture (*upload)(const nlohmann::json&, unsigned));
};
}

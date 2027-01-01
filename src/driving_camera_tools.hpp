#pragma once

#include "image_viewport.hpp"
#include "perception/session.hpp"

#include <future>
#include <memory>
#include <nlohmann/json.hpp>

namespace perception {
class DrivingCameraTools {
public:
  void Reset();
  bool DrawControls(const SessionFrame& frame, const SessionCamera& camera, const SessionFrame* previous);
  bool Draw(const SessionFrame& frame, const SessionCamera& camera, const SessionFrame* previous,
            studio::render::Renderer* renderer, const studio::render::Texture& original, ImageViewport& viewport);

private:
  enum class Tool { Original, Detection, Segmentation, Flow, Quality, Stereo };
  struct Worker;
  struct Result {
    nlohmann::json metadata;
    std::vector<std::uint8_t> pixels;
  };
  void Submit(nlohmann::json request);

  Tool tool_ = Tool::Original;
  int detector_{};
  std::shared_ptr<Worker> worker_;
  std::future<Result> pending_;
  nlohmann::json submitted_, result_;
  studio::render::Texture processed_;
  bool installing_{};
};
}

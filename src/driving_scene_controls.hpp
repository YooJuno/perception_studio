#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace perception {

enum class PlaybackPanel { Camera, LiDAR, Map, Analysis, Review, ViewOptions, Calibration, Evaluation };

// The results on the scene and the controls being edited can belong to
// different panels. Don't lose a case just because the user changes sensors.
class ScenePanels {
public:
  std::optional<PlaybackPanel> Current() const { return current_; }
  bool Checking() const { return checking_; }
  bool AllowReviewLayers(bool playing) const { return checking_ && !playing; }

  void Open(PlaybackPanel panel)
  {
    current_ = panel;
    if (panel == PlaybackPanel::Review) checking_ = true;
    else if (panel != PlaybackPanel::Camera && panel != PlaybackPanel::LiDAR &&
             panel != PlaybackPanel::ViewOptions) checking_ = false;
  }

  void Close()
  {
    if (current_ == PlaybackPanel::Review) checking_ = false;
    current_.reset();
  }

  void EndChecks()
  {
    checking_ = false;
    if (current_ == PlaybackPanel::Review) current_.reset();
  }

private:
  std::optional<PlaybackPanel> current_;
  bool checking_{};
};

// The table stores incident IDs in recording order, with the filtered rows omitted.
inline std::optional<std::size_t> AdjacentIncident(const std::vector<std::size_t>& visible,
                                                   std::optional<std::size_t> selected, bool forward)
{
  if (visible.empty()) return {};
  if (!selected) return forward ? visible.front() : visible.back();
  if (forward) {
    const auto next = std::upper_bound(visible.begin(), visible.end(), *selected);
    if (next != visible.end()) return *next;
  } else {
    const auto current = std::lower_bound(visible.begin(), visible.end(), *selected);
    if (current != visible.begin()) return *(current - 1);
  }
  return {};
}

// Frame numbers shown by the transport start at one.
inline std::optional<std::size_t> SceneFramePosition(std::string_view text, std::size_t count)
{
  if (text.empty()) return {};
  std::size_t number{};
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, number);
  if (result.ec != std::errc{} || result.ptr != end || number == 0 || number > count) return {};
  return number - 1;
}
}

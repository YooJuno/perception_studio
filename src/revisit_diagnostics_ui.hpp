#pragma once

#include "perception/loop_review.hpp"

namespace perception {
struct RevisitBrowser {
  bool active{};
  int filter{}, position{};
  std::vector<std::size_t> visible;
  void Select(const RevisitSearch& info, int choice);
  const RevisitExample& Current(const RevisitSearch& info) const;
  bool Draw(const RevisitSearch& info, bool busy);
};
}

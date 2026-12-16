#pragma once

#include <array>

namespace perception {
struct SessionDetectorModel { const char* id; const char* name; };
inline constexpr std::array<SessionDetectorModel,6> SessionDetectorModels{{
  {"tiny", "CenterPoint tiny (fast)"}, {"short_range", "AWML ShortRange"}, {"base", "CenterPoint base"},
  {"transfusion", "TransFusion LiDAR"}, {"sigma", "CenterPoint Sigma"}, {"short_range_v4", "Autoware ShortRange v4.1"},
}};
}

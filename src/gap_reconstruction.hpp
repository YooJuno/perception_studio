#pragma once

#include "fusion_report_job.hpp"
#include "object_gaps.hpp"
#include "mapping_canvas.hpp"
#include <map>

namespace perception {
struct RebuiltGap {
  std::string status;
  ReviewBox box{};
  std::vector<Vec3> corners;
  std::vector<Vec3> original, predicted, reference;
  std::vector<std::array<bool,2>> reference_matches;
  int observed{}, original_hits{}, recovered_hits{}, instance{};
};

struct GapReconstruction {
  std::map<std::pair<std::size_t, std::size_t>, RebuiltGap> frames;
  FusionReportJob job;
  bool verified{}, show{}, original_pose{};
  std::string error;

  const RebuiltGap* Find(std::size_t track, std::size_t row) const;
  void Restore(const std::filesystem::path& folder, const GapIndex& index, const nlohmann::json& tracks,
               const std::string& digest);
  bool Controls(const std::filesystem::path& folder, const GapIndex& index, const nlohmann::json& tracks,
                const std::string& digest);
  void Load(const std::filesystem::path& file, const GapIndex& index, const nlohmann::json& tracks,
            const std::string& digest);
};
}

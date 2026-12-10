#include "perception/mapping_review.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace perception {
namespace {
using Json = nlohmann::json;

double ErrorValue(const Json& value)
{
  const auto metric = value.get<double>();
  if (!std::isfinite(metric) || metric < 0) throw std::runtime_error("Invalid metric in mapping report");
  return metric;
}
}

MappingReview ReadMappingReview(const std::filesystem::path& path, const PreparedSession& session)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open mapping report: " + path.u8string());
  const auto document = Json::parse(input);
  const auto& count = document.at("common_frames");
  if (!count.is_number_integer() || count.get<std::int64_t>() <= 0) {
    throw std::runtime_error("Invalid common frame count in mapping report");
  }
  MappingReview review{document.at("scene").get<std::string>(), document.at("common_frames").get<std::size_t>(), {}};
  const auto domain = document.value("timestamp_domain", "");
  std::unordered_map<std::string_view, std::size_t> candidates;
  for (std::size_t index = 0; index < session.frames.size(); ++index) {
    const auto& frame = session.frames[index];
    if (frame.scene == review.scene && (domain.empty() || frame.timestamp_domain == domain)) {
      candidates.emplace(frame.token, index);
    }
  }
  if (candidates.empty()) throw std::runtime_error("The mapping report scene is not in this session");

  const auto& models = document.at("models");
  if (!models.is_object() || models.empty()) throw std::runtime_error("The mapping report has no methods");
  for (const auto& [name, model] : models.items()) {
    MappingReviewMethod method{name, ErrorValue(model.at("ape_se3_m").at("rmse")), {}};
    const auto& rows = model.at("worst_frames");
    if (!rows.is_array() || rows.empty()) throw std::runtime_error("The mapping report has no scored frames");
    for (const auto& row : rows) {
      const auto& id = row.at("frame_id").get_ref<const std::string&>();
      const auto frame = candidates.find(id);
      const auto& stamp = row.at("timestamp_ns");
      if (frame == candidates.end() || !stamp.is_number_integer() ||
          session.frames[frame->second].timestamp_ns != stamp.get<std::int64_t>()) {
        throw std::runtime_error("A mapping report frame does not match this session and timestamp");
      }
      MappingReviewFrame entry{frame->second, ErrorValue(row.at("ape_se3_m")), std::nullopt};
      if (const auto overlap = row.find("overlap"); overlap != row.end() && !overlap->is_null()) {
        entry.overlap = ErrorValue(*overlap);
        if (*entry.overlap > 1) throw std::runtime_error("Invalid overlap in mapping report");
      }
      method.frames.push_back(entry);
    }
    review.methods.push_back(std::move(method));
  }
  return review;
}
}

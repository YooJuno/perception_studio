#include "perception/loop_review.hpp"
#include "perception/lidar_session.hpp"
#include "session_labels.hpp"

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;

double Metric(const Json& value)
{
  const auto number = value.get<double>();
  if (!std::isfinite(number) || number < 0) throw std::runtime_error("Invalid loop metric");
  return number;
}

FrameHandle ResolveEndpoint(const Json& endpoint, std::map<std::filesystem::path, PreparedSession>& sessions)
{
  const auto path = std::filesystem::absolute(
      std::filesystem::u8path(endpoint.at("recording").get<std::string>())).lexically_normal();
  auto session = sessions.find(path);
  if (session == sessions.end()) session = sessions.emplace(path, ReadPreparedSession(path)).first;
  const auto& frames = session->second.frames;
  const auto scene = endpoint.at("scene").get<std::string>();
  const auto token = endpoint.at("frame_id").get<std::string>();
  const auto domain = endpoint.at("timestamp_domain").get<std::string>();
  const auto& timestamp = endpoint.at("timestamp_ns");
  const auto frame = std::find_if(frames.begin(), frames.end(), [&](const auto& entry) {
    return entry.scene == scene && entry.token == token;
  });
  if (frame == frames.end() || !timestamp.is_number_integer() ||
      frame->timestamp_ns != timestamp.get<std::int64_t>() || frame->timestamp_domain != domain) {
    throw std::runtime_error("A loop endpoint does not match the source frame and timestamp");
  }
  return MakeLidarFrames({&*frame}, 0, 1).front();
}

lidar_viewer::mapping::Pose ReadRelativePose(const Json& source)
{
  Eigen::Matrix4d matrix;
  if (!source.is_array() || source.size() != 4) throw std::runtime_error("Expected a 4×4 loop transform");
  for (int row = 0; row < 4; ++row) {
    const auto& values = source.at(row);
    if (!values.is_array() || values.size() != 4) throw std::runtime_error("Expected a 4×4 loop transform");
    for (int column = 0; column < 4; ++column) matrix(row, column) = values.at(column).get<double>();
  }
  const Eigen::Matrix3d basis = matrix.topLeftCorner<3, 3>();
  const Eigen::Vector3f translation = matrix.topRightCorner<3, 1>().cast<float>();
  if (!matrix.allFinite() || !translation.allFinite() ||
      !matrix.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1), 1e-8) ||
      !(basis.transpose() * basis).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      std::abs(basis.determinant() - 1) > 1e-6) {
    throw std::runtime_error("Expected a rigid loop transform in metres");
  }
  const Eigen::Quaternionf rotation = Eigen::Quaterniond(basis).normalized().cast<float>();
  return {{translation.x(), translation.y(), translation.z()},
          {rotation.x(), rotation.y(), rotation.z(), rotation.w()}};
}
std::vector<LoopCandidate> ParseCandidates(const Json& document)
{
  if (document.value("type", "") != "LoopClosureReview" || document.value("schema_version", 0) != 1) {
    throw std::runtime_error("Expected a LoopClosureReview report");
  }
  const auto& candidates = document.at("candidates");
  if (!candidates.is_array()) throw std::runtime_error("Loop review candidates must be a list");
  std::map<std::filesystem::path, PreparedSession> sessions;
  std::vector<LoopCandidate> result;
  for (const auto& row : candidates) {
    const auto& check = row.at("reference_check");
    const auto status = check.at("status").get<std::string>();
    if (status != "consistent" && status != "inconsistent" && status != "unavailable") {
      throw std::runtime_error("Unknown reference check in loop review");
    }
    LoopCandidate candidate{
      ResolveEndpoint(row.at("anchor"), sessions), ResolveEndpoint(row.at("query"), sessions),
      ReadRelativePose(row.at("T_anchor_lidar_from_query_lidar")), Metric(row.at("score")),
      LoopReference::Unavailable, std::nullopt, std::nullopt, std::nullopt
    };
    if (status != "unavailable") {
      candidate.reference_status = status == "consistent" ? LoopReference::Consistent : LoopReference::Inconsistent;
      candidate.reference_distance_m = Metric(check.at("reference_distance_m"));
      candidate.translation_error_m = Metric(check.at("translation_error_m"));
      candidate.rotation_error_deg = Metric(check.at("rotation_error_deg"));
    }
    result.push_back(std::move(candidate));
  }
  return result;
}
}

LoopReviewDocument ReadLoopDecisions(const std::filesystem::path& path)
{
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot open loop review: " + path.u8string());
  auto document = Json::parse(file);
  LoopReviewDocument review;
  if (document.value("type", "") == "ReviewedLoopClosures") {
    if (document.value("schema_version", 0) != 1) throw std::runtime_error("Unknown loop revision format");
    review.source = std::filesystem::u8path(document.at("source_review").get<std::string>());
    review.revision = std::filesystem::absolute(path);
    review.original = document.at("original_review");
    review.candidates = ParseCandidates(review.original);
    const auto& decisions = document.at("decisions");
    if (!decisions.is_array() || decisions.size() != review.candidates.size()) {
      throw std::runtime_error("Loop revision requires one decision per candidate");
    }
    for (const auto& entry : decisions) {
      if (entry == "approved") review.decisions.push_back(LoopDecision::Approved);
      else if (entry == "rejected") review.decisions.push_back(LoopDecision::Rejected);
      else if (entry == "unreviewed") review.decisions.push_back(LoopDecision::Unreviewed);
      else throw std::runtime_error("Invalid loop decision");
    }
  } else {
    review.source = std::filesystem::absolute(path);
    review.candidates = ParseCandidates(document);
    review.original = std::move(document);
    review.decisions.resize(review.candidates.size(), LoopDecision::Unreviewed);
  }
  return review;
}

std::vector<LoopCandidate> ReadLoopReview(const std::filesystem::path& path)
{
  return ReadLoopDecisions(path).candidates;
}

std::filesystem::path ExportLoopDecisions(const LoopReviewDocument& review)
{
  Json decisions = Json::array();
  Json accepted = Json::array();
  const auto& source_candidates = review.original.at("candidates");
  if (review.decisions.size() != source_candidates.size()) throw std::runtime_error("Incomplete loop decisions");
  for (std::size_t index = 0; index < review.decisions.size(); ++index) {
    const auto decision = review.decisions[index];
    if (decision == LoopDecision::Approved) accepted.push_back(source_candidates.at(index));
    decisions.push_back(decision == LoopDecision::Approved ? "approved" :
                        decision == LoopDecision::Rejected ? "rejected" : "unreviewed");
  }
  return WriteVersionedReview(review.source.parent_path() / "loop-reviews" / review.source.stem(),
      "loops.json", {{"schema_version", 1}, {"type", "ReviewedLoopClosures"},
      {"source_review", review.source.u8string()}, {"original_review", review.original},
      {"decisions", std::move(decisions)}, {"approved_candidates", std::move(accepted)}});
}

LoopOverlay BuildLoopOverlay(const LoopCandidate& candidate)
{
  lidar_viewer::mapping::Options options;
  options.voxel_m = .25f;
  return {lidar_viewer::mapping::LoadScanOverlay(candidate.anchor, options, {}),
          lidar_viewer::mapping::LoadScanOverlay(candidate.query, options, candidate.anchor_from_query)};
}
}

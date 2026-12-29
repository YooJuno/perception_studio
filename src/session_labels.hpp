#pragma once

#include "perception/session.hpp"

#include <functional>
#include <nlohmann/json.hpp>
#include <memory>

namespace perception {
struct ReviewBox {
  std::string id;
  std::string label;
  std::array<double, 3> center;
  std::array<double, 3> size;
  std::array<double, 4> source_rotation;
  double yaw_deg{};
  enum class State { Pending, Accepted, Rejected } state{State::Pending};
  std::string reference_id;
};

struct ReviewCamera {
  SessionCamera stream;
  SessionCameraGeometry geometry;
  std::string transform_source;
};

struct SavedLabelRevision {
  std::size_t version;
  nlohmann::json document;
};

struct LabelReview {
  SessionFrame frame;
  std::filesystem::path directory;
  nlohmann::json original;
  std::vector<ReviewBox> boxes;
  std::vector<ReviewCamera> cameras;
  std::optional<SavedLabelRevision> revision;
  bool archived{};
};

struct BoxProjection {
  std::vector<std::array<double, 4>> edges;
  std::array<double, 4> bounds;
};

nlohmann::json ReadSessionLabelScene(const std::filesystem::path& scene, const SessionFrame& frame);
void RequireSameLabelFrame(const nlohmann::json& review, const SessionFrame& frame);
LabelReview LoadLabelReview(const SessionFrame& frame, const std::filesystem::path& root, bool restore_saved = true);
LabelReview NewTrackLabelReview(const SessionFrame& frame, std::string_view model);
std::size_t AddLabelReviewBox(LabelReview& review, ReviewBox box, std::string reference_id = {});
std::optional<std::size_t> FindCaseLabelRevision(const SessionFrame& frame, const std::filesystem::path& root,
                                                 std::string_view case_id);
bool ValidReviewBox(const ReviewBox& box);
std::array<double, 4> ReviewBoxOrientation(const ReviewBox& box);
std::optional<BoxProjection> ProjectReviewBox(const ReviewBox& box, const ReviewCamera& camera);
std::optional<double> ReviewBoxDepth(const ReviewBox& box, const SessionCameraGeometry& camera,
                                    double pixel_x, double pixel_y);
std::filesystem::path WriteVersionedReview(const std::filesystem::path& revisions,
                                           const char* filename, nlohmann::json data);
std::filesystem::path ExportLabelReview(const LabelReview& review, std::string_view case_id = {});
nlohmann::json LabelReviewSnapshot(const LabelReview& review);
void OpenLabelReview(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                     const std::filesystem::path& root, const std::filesystem::path& comparison = {});
void OpenProjectedLabelReview(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                              const std::filesystem::path& root, std::string_view camera, std::string_view object,
                              std::function<void(std::size_t,std::string_view)> resume_camera);
void OpenCaseLabelReview(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                         const std::filesystem::path& root, std::string case_id, std::function<void()> resume);
void DrawLabelReview();
void OpenSceneLabelEditor(std::shared_ptr<const PreparedSession> session, std::size_t frame,
                          const std::filesystem::path& root);
bool SceneLabelEditorOpen();
const std::vector<ReviewBox>* SceneLabelBoxes(const PreparedSession& session, std::size_t frame);
void DrawSceneLabelEditor(const PreparedSession& session, std::size_t frame);
void ReleaseLabelReviewImages();
}

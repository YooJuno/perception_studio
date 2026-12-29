#pragma once

#include "driving_data_catalog.hpp"

#include <lidar_viewer/training_job.hpp>
#include <array>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string_view>

namespace perception {
struct RoadSighting {
  std::size_t index{};
  std::string state;
};

struct RoadHistory {
  std::size_t id{}, confirmed{}, first{};
  bool signal{};
  std::string text;
  std::vector<RoadSighting> views;
};

struct RoadLink {
  std::size_t id{}, position{}, count{}, measured{};
  std::string source, text;
  std::size_t agreed{}, readings{};
  bool text_here{};
  std::optional<std::size_t> previous, next;
  std::array<double, 3> point{};
  double range{};
};

struct RoadObject {
  RoadLink track;
  std::string state, evidence, live_reading;
  std::vector<std::string> paired_text;
  std::array<double, 4> bounds{};
  double score{}, state_score{}, range{};
  std::size_t returns{}, cluster{};
  std::array<double, 3> position{};
  bool Signal() const { return !state.empty(); }
};

struct GroundSign {
  std::array<double, 4> bounds{};
  std::size_t ground{}, returns{};
  double score{}, spread{}, coverage{}, road_share{};
};

struct RoadCone {
  std::array<double, 4> bounds{};
  std::array<double, 3> base{};
  double score{}, range{};
  std::size_t returns{}, support{};
  bool ground{};
};

struct RoadPaint {
  std::vector<std::array<double, 2>> outline;
  // Observed u, v, forward, left in the original camera and LiDAR-time ego frames.
  std::vector<std::array<double, 4>> matches;
  std::size_t returns{};
};

struct RoadTrace {
  std::vector<std::array<double, 2>> samples;
  std::size_t returns{};
  double offset{}, max_error{}, slope{};
  bool combined{};
};

struct RoadPair {
  std::size_t left_hits{}, right_hits{};
  double left{}, right{};
};

struct RoadObservation {
  std::string channel;
  std::array<int, 2> image_size{};
  std::size_t selected{};
  // Current scan support, in 25 cm longitudinal strips [forward, right, left].
  std::vector<std::array<double, 3>> surface, paint_strips;
  // Frame-local paint geometry in ego metres. Offline review has its own traces.
  std::vector<std::vector<std::array<double, 2>>> lane_curves;
  std::vector<std::array<std::array<double, 2>, 4>> crossing_bars;
  std::vector<RoadPaint> paint;
  std::vector<RoadTrace> traces;
  std::optional<RoadPair> pair;
  std::vector<RoadObject> objects;
  std::vector<GroundSign> ground_signs;
  std::vector<RoadCone> cones;
  bool live{}, available{}, forward{}, show_paint{}, show_signals{}, show_signs{}, show_cones{};
};

RoadObservation DecodeLiveRoad(const nlohmann::json& data, const SessionFrame& frame, std::size_t index);

class DrivingRoadReview {
public:
  void Reset();
  void Poll();
  bool Korean() const { return korean_; }
  void Pick(std::size_t id) { selected_ = id; }
  void UpdateFrame(const DrivingSceneData& scene, std::size_t cursor, std::string_view channel);
  void DrawAnalysis(const DrivingSceneData& scene, const std::filesystem::path& root,
                    std::size_t cursor, std::string_view channel);
  void DrawOverlays(std::string_view channel);
  std::optional<std::size_t> DrawReview(const DrivingSceneData& scene, std::size_t cursor,
                                        std::string_view channel, bool details);
  const RoadObservation* Layer() const;

private:
  bool MatchesCamera(std::string_view channel) const;
  void Start(const DrivingSceneData& scene, const std::filesystem::path& root, std::size_t index, std::string_view channel);
  void Load(const SessionFrame& frame, std::size_t index);
  lidar_viewer::TrainingJob worker_;
  std::filesystem::path folder_;
  std::string channel_, status_;
  std::vector<std::size_t> signal_frames_, sign_frames_, trace_frames_, pair_frames_, text_frames_, ground_frames_;
  std::vector<std::size_t> cone_frames_;
  std::optional<std::size_t> loaded_;
  RoadObservation layer_;
  std::vector<RoadHistory> histories_;
  std::size_t selected_{};
  bool korean_{}, analyzed_korean_{};
  bool enabled_{}, signs_ = true, signals_ = true, paint_ = true, cones_ = true;
};
}

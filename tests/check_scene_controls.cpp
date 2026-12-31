#include "driving_scene_controls.hpp"
#include "driving_scene_layout.hpp"
#include "driving_transfer.hpp"
#include "workspace_commands.hpp"
#include "driving_models.hpp"
#include "driving_frame_compare.hpp"

#include <set>
#include <string_view>

#include <stdexcept>

using perception::PlaybackPanel;
using perception::SceneFramePosition;
using perception::ScenePanels;

int main()
{
  using namespace perception;
  SceneLayout defaults;
  const auto initial = defaults.ForSensors(true, true);
  if (!initial.camera || !initial.lidar || initial.scene) throw std::runtime_error("Start with both sensor panes.");
  for (int mask = 1; mask < 8; ++mask) {
    SceneLayout layout;
    layout.panes = {bool(mask & 1), bool(mask & 2), bool(mask & 4)};
    layout.sensor_width = .625f;
    layout.pair_width = .375f;
    layout.scene_height = .5f;
    auto saved = SceneLayout::Load(layout.Save());
    const auto camera = saved.ForSensors(true, false);
    const auto lidar = saved.ForSensors(false, true);
    if (camera.Count() != 1 || !camera.camera || lidar.Count() != 1 || !lidar.lidar ||
        saved.Save() != layout.Save())
      throw std::runtime_error("Opening single-sensor data changed the saved layout.");
    for (const auto pane : {ScenePane::Camera, ScenePane::Lidar, ScenePane::Scene3D}) {
      auto views = saved.ForSensors(true, true);
      const bool visible = views.Visible(pane);
      const int count = views.Count();
      if (visible && count == 1) {
        if (views.Toggle(pane) || !views.Visible(pane)) throw std::runtime_error("Hid the last pane.");
      } else if (!views.Toggle(pane) || views.Visible(pane) == visible || views.Count() != count + (visible ? -1 : 1) ||
                 !views.Toggle(pane) || views.Visible(pane) != visible)
        throw std::runtime_error("Pane toggle changed another view.");
      auto focus = ScenePanes::Only(pane);
      if (!focus.Visible(pane) || focus.Count() != 1 || saved.Save() != layout.Save())
        throw std::runtime_error("Expanding a pane must be temporary.");
    }
  }
  const auto invalid = SceneLayout::Load({{"camera", false}, {"lidar", false}, {"scene3d", false},
                                          {"sensor_height", -1}, {"pair_width", 2.}, {"scene_height", "bad"}});
  if (invalid.Save() != defaults.Save() || SceneLayout::Load(nullptr).Save() != defaults.Save())
    throw std::runtime_error("Invalid layout or divider state must fall back to the default.");

  DownloadRate download;
  download.Observe(0., 0);
  download.Observe(1., 23);
  if (download.BytesPerSecond()) throw std::runtime_error("Metadata is not a useful speed sample.");
  download = {};
  download.Observe(2., 900000);
  download.Observe(2.5, 950000);
  if (download.BytesPerSecond() || download.SecondsLeft(2000000))
    throw std::runtime_error("Do not estimate using the initial cached bytes.");
  download.Observe(3., 1000000);
  if (download.BytesPerSecond() != 100000 || download.SecondsLeft(1250000) != 3. ||
      download.SecondsLeft(0) || download.SecondsLeft(1000000))
    throw std::runtime_error("Invalid transfer rate or remaining time.");
  download.Observe(8., 1000000);
  if (download.BytesPerSecond()) throw std::runtime_error("A stalled transfer must clear the rate.");
  download.Observe(9., 1200000);
  if (download.BytesPerSecond() != 200000) throw std::runtime_error("Rate did not recover after stalling.");
  download.Observe(9.5, 10);
  if (download.BytesPerSecond()) throw std::runtime_error("A new file must reset the rate.");
  for (const auto group : {CommandGroup::Scene, CommandGroup::Datasets, CommandGroup::Examples,
                           CommandGroup::Camera, CommandGroup::Models, CommandGroup::Analysis,
                           CommandGroup::Map, CommandGroup::CameraMap, CommandGroup::Research, CommandGroup::Settings}) {
    if (!IncludesCommands(CommandGroup::Search, group))
      throw std::runtime_error("Command search skipped a sidebar section.");
  }
  if (!IncludesCommands(CommandGroup::Camera, CommandGroup::Models) ||
      !IncludesCommands(CommandGroup::Settings, CommandGroup::Models) ||
      !IncludesCommands(CommandGroup::Camera, CommandGroup::CameraMap) ||
      !IncludesCommands(CommandGroup::Map, CommandGroup::CameraMap) ||
      !IncludesCommands(CommandGroup::Datasets, CommandGroup::Examples) ||
      IncludesCommands(CommandGroup::Map, CommandGroup::Models))
    throw std::runtime_error("A contextual menu has the wrong commands.");
  const auto matches = [](std::string_view query) {
    return CommandMatches(query, "Trajectories", "Evaluate trajectories", "Compare LiDAR odometry with poses");
  };
  if (!matches("") || !matches("  lidar  EVALUATE  ") || !matches("poses traj") || matches("lidar camera"))
    throw std::runtime_error("Command search must match every word in any order across fields.");
  std::set<std::string_view> run_ids;
  for (const auto model : DrivingModels) {
    if (ResolvePipeline(PipelineFor(model)) != model || !run_ids.insert(DrivingCameraModelID(model)).second)
      throw std::runtime_error("Two sensor configurations share a run ID or selector state.");
  }
  for (const auto camera : {CameraDetector::YoloX, CameraDetector::NanoDet}) {
    for (const auto lidar : {LidarDetector::CenterPoint, LidarDetector::TransFusion}) {
      for (const auto fusion : {FusionMethod::Standard, FusionMethod::Temporal}) {
        const auto selected = ResolvePipeline({camera, lidar, fusion});
        if (!selected || OfflineOnly(*selected) || UsesTransFusion(*selected) != (lidar == LidarDetector::TransFusion))
          throw std::runtime_error("Changing a detector lost a playback combination.");
      }
      if (!ResolvePipeline({CameraDetector::Off, lidar, FusionMethod::Standard}) ||
          ResolvePipeline({CameraDetector::Off, lidar, FusionMethod::Temporal}))
        throw std::runtime_error("LiDAR-only selection needs to bypass image fusion.");
    }
  }
  if (ResolvePipeline({CameraDetector::NanoDet, LidarDetector::CenterPoint, FusionMethod::PedestrianMasks}) ||
      !OfflineOnly(DrivingCameraModel::TwoSweepMini) || !OfflineOnly(DrivingCameraModel::OfflineMini) ||
      !OfflineOnly(DrivingCameraModel::DetailMini))
    throw std::runtime_error("Unsupported and offline choices must not start live inference.");

  // Two nearby A detections compete for the same B. The first also has
  // an alternative and should leave that shared match to the second.
  const auto crowded = CompareFrameBoxes({{"pedestrian", 0, 0}, {"pedestrian", 1.8, 0}},
                                         {{"pedestrian", .1, 0}, {"pedestrian", -2., 0}});
  if (!crowded.only_a.empty() || !crowded.only_b.empty() ||
      crowded.Partner(true, 0) != 1u || crowded.Partner(false, 0) != 1u ||
      crowded.Partner(true, 1) != 0u || crowded.Partner(false, 1) != 0u)
    throw std::runtime_error("Greedy assignment left a matchable pedestrian unpaired.");
  // The first acceptable box is not necessarily the closest. Swapping the
  // runs must identify the same unmatched track, including in crowded groups.
  const std::vector<FrameBoxCenter> people{{"pedestrian", 1.5, 0., "22"}, {"pedestrian", .1, 0., "20"}};
  const std::vector<FrameBoxCenter> one_person{{"pedestrian", 0., 0., "22"}};
  const auto ab = CompareFrameBoxes(people, one_person);
  const auto ba = CompareFrameBoxes(one_person, people);
  if (ab.only_a != std::vector<std::size_t>{0} || ab.only_a != ba.only_b ||
      ab.Partner(false, 0) != 1u || ba.Partner(true, 0) != 1u)
    throw std::runtime_error("Swapping models changed the closest assignment.");

  const auto cost = CompareFrameBoxes({{"car", 0., 0.}, {"car", .1, 0.}},
                                      {{"car", 0., 0.}, {"car", 1.9, 0.}});
  if (cost.Partner(true, 0) != 0u || cost.Partner(true, 1) != 1u)
    throw std::runtime_error("Minimize total distance among maximum-cardinality assignments.");
  const std::vector<FrameBoxCenter> ties_a{{"car", 0., 1.}, {"car", 0., -1.}, {"truck", 2., 0.}};
  const std::vector<FrameBoxCenter> ties_b{{"car", 0., 0.}, {"truck", 1., 0.}, {"truck", 3., 0.}};
  const auto ties = CompareFrameBoxes(ties_a, ties_b);
  const auto swapped = CompareFrameBoxes(ties_b, ties_a);
  if (ties.only_a != swapped.only_b || ties.only_b != swapped.only_a)
    throw std::runtime_error("Resolve exact ties consistently when swapping models.");

  const auto changed = CompareFrameBoxes({{"truck", 0, 0}, {"car", 8, 1}, {"car", 8, 1}},
                                         {{"car", 0, 0}, {"car", 8, 1}, {"car", 8, 3.01}});
  if (changed.only_a != std::vector<std::size_t>{0, 2} || changed.only_b != std::vector<std::size_t>{0, 2})
    throw std::runtime_error("Frame differences ignored classes, duplicate boxes or the 2 m gate.");
  if (CompareFrameBoxes({}, {{"car", 0, 0}}).only_b.size() != 1 ||
      CompareFrameBoxes({{"car", 0, 0}}, {}).only_a.size() != 1)
    throw std::runtime_error("An empty inference should still be comparable.");

  // A tracker can predict a box exactly where the other run measured one.
  // Removing predictions after matching would hide the missed observation.
  const std::vector<FrameBoxCenter> coasting{{"car", 7., 0., "6", false}};
  const std::vector<FrameBoxCenter> observed{{"car", 7., 0., "15"}};
  const auto tracked = CompareFrameBoxes(coasting, observed);
  const auto observed_b = CompareFrameBoxes(coasting, observed, true);
  const auto observed_a = CompareFrameBoxes(observed, coasting, true);
  if (tracked.Partner(true, 0) != 0u || tracked.Partner(false, 0) != 0u ||
      observed_b.Partner(true, 0) || observed_b.Partner(false, 0) ||
      observed_a.Partner(true, 0) || observed_a.Partner(false, 0) ||
      !tracked.only_a.empty() || !tracked.only_b.empty() || !observed_b.only_a.empty() ||
      observed_b.only_b != std::vector<std::size_t>{0} || !observed_a.only_b.empty() ||
      observed_a.only_a != std::vector<std::size_t>{0})
    throw std::runtime_error("Predicted boxes must not consume observed matches, in either direction.");
  const auto competition = CompareFrameBoxes({{"car", 7., 0., "6", false}, {"car", 8., 0., "7"}}, observed, true);
  if (!competition.only_a.empty() || !competition.only_b.empty())
    throw std::runtime_error("An observed box must be free to match after excluding predictions.");

  const DifferenceInterval measured{2, 4, true, "car", "3", 1.0};
  const DifferenceInterval untimed{2, 7, false, "car", "3"};
  if (!measured.MatchesDuration(1) || measured.MatchesDuration(2) || measured.MatchesDuration(3) ||
      !measured.MatchesDuration(4) || measured.MatchesDuration(5) ||
      !untimed.MatchesDuration(2) || untimed.MatchesDuration(4))
    throw std::runtime_error("Filter elapsed time independently of frame count.");

  const auto exact = measured.Clip(10, false);
  auto padded = measured.Clip(10, true);
  if (!exact || exact->first != 2 || exact->last != 4 || exact->Next(3) != 4 || exact->Next(4) != 2 ||
      !padded || padded->first != 0 || padded->last != 6 || padded->Next(6) != 0)
    throw std::runtime_error("Clip must wrap at its inclusive end, independently of the recording.");
  const DifferenceInterval first_only{0, 0, false, "car", "7"};
  const DifferenceInterval tail{9, 9, true, "car", "7"};
  const auto head_clip = first_only.Clip(10, false);
  const auto tail_clip = tail.Clip(10, false);
  if (!head_clip || head_clip->first != 0 || head_clip->last != 2 ||
      !tail_clip || tail_clip->first != 7 || tail_clip->last != 9 ||
      first_only.Clip(1, true) || first_only.Clip(0, true) || measured.Clip(4, false))
    throw std::runtime_error("Keep single-frame context inside the active scene.");
  if (padded->Due(5., .5) || padded->Due(5.25, .5) || !padded->Due(5.5, .5) ||
      padded->Due(9., .25) || !padded->Due(9.25, .25))
    throw std::runtime_error("Slow frame loads must not skip the next A/B comparison.");

  DifferenceIntervals intervals;
  for (std::size_t frame = 1; frame <= 20; ++frame) {
    const std::string label = "pedestrian", track = "track-41";
    intervals.Add(frame, {{label, 0, 0, track}, {label, 0, 0, track}}, {{label, 9, 0, track}});
  }
  intervals.Add(21, {{"truck", 0, 0, "track-41"}}, {{"pedestrian", 9, 0, "track-41"}});
  intervals.Add(22, {{"truck", 0, 0, "track-41"}}, {{"truck", 2, 0, "other-id"}});
  intervals.Add(23, {{"truck", 0, 0, "track-41"}}, {});
  intervals.Add(25, {{"truck", 0, 0, "track-41"}}, {});
  const auto events = intervals.Take();
  if (events.size() != 5 || !events[0].only_a || events[0].first != 1 || events[0].last != 20 ||
      events[0].label != "pedestrian" || events[0].track != "track-41" || events[1].only_a ||
      events[1].first != 1 || events[1].last != 21 || events[2].label != "truck" ||
      events[2].first != 21 || events[2].last != 21 || events[3].first != 23 ||
      events[3].last != 23 || events[4].first != 25)
    throw std::runtime_error("Group only consecutive differences on the same side, class and track.");
  intervals.Add(26, {{"truck", 0, 0, "track-41"}}, {});
  intervals.Add(27, {{"truck", 0, 0, "track-42"}}, {});
  intervals.Add(28, {}, {{"car", 0, 0}, {"car", 1, 0}});
  intervals.Add(29, {}, {{"car", 0, 0}});
  const auto single = intervals.Take();
  if (single.size() != 5 || single.front().first != 26 || single[1].track != "track-42" ||
      single[2].only_a || !single[2].track.empty() || single[3].last != 28 ||
      single.back().first != 29 || !intervals.Take().empty())
    throw std::runtime_error("Do not join unrelated tracks, anonymous boxes or separate comparisons.");

  DifferenceIntervals direct;
  for (std::size_t i = 0; i < 3; ++i) {
    const std::vector<FrameBoxCenter> boxes{{"car", 5., 6., "12", i != 1}};
    direct.Add(i, boxes, {}, CompareFrameBoxes(boxes, {}, true));
  }
  const auto broken = direct.Take();
  if (broken.size() != 2 || broken[0].last != 0 || broken[1].first != 2)
    throw std::runtime_error("A predicted gap must split observed-only intervals.");

  intervals.Add(7, {}, {{"car", 12., 5., "x"}});
  intervals.Add(8, {}, {{"car", 9., 7., "x"}, {"car", -6., 8., "x"}});
  intervals.Add(9, {}, {{"car", 10., 0., "x"}});
  intervals.Add(10, {}, {{"car", 12., 0., "x"}});
  intervals.Add(12, {}, {{"car", 14., 0., "x"}});
  const auto range = intervals.Take();
  if (range.size() != 2 || range[0].first != 7 || range[0].last != 10 ||
      range[0].closest != 8 || range[0].closest_m != 10. || !range[0].Within(10.) ||
      range[0].Within(9.9) || range[1].closest != 12 || range[1].Within(10.) || !range[1].Within(0.))
    throw std::runtime_error("Keep whole intervals; use the earliest closest XY center, including ties and duplicates.");

  ScenePanels tools;
  tools.Open(PlaybackPanel::LiDAR);
  if (tools.Checking()) throw std::runtime_error("Sensor controls opened reference results.");

  for (const auto sensor : {PlaybackPanel::Camera, PlaybackPanel::LiDAR, PlaybackPanel::ViewOptions}) {
    tools.Open(PlaybackPanel::Review);
    tools.Open(sensor);
    if (!tools.AllowReviewLayers(false) || tools.AllowReviewLayers(true))
      throw std::runtime_error("Review layers must be limited to paused checks.");
    if (!tools.Checking() || tools.Current() != sensor) throw std::runtime_error("Sensor change dropped checks.");
    tools.Close();
    if (!tools.Checking() || tools.Current()) throw std::runtime_error("Closing controls dropped checks.");
    tools.Open(sensor);
    tools.EndChecks();
    if (tools.AllowReviewLayers(false) || tools.Current() != sensor) throw std::runtime_error("Ending checks closed the sensor.");
  }
  tools.Open(PlaybackPanel::Review);
  tools.Close();
  if (tools.Checking() || tools.Current()) throw std::runtime_error("Explicitly closed checks must end.");

  for (const auto task : {PlaybackPanel::Calibration, PlaybackPanel::Evaluation, PlaybackPanel::Map, PlaybackPanel::Analysis}) {
    tools.Open(PlaybackPanel::Review);
    tools.Open(PlaybackPanel::Camera);
    tools.Open(task);
    if (tools.Checking()) throw std::runtime_error("Reference results leaked into another task.");
  }
  const std::vector<std::size_t> visible{1, 3, 7};
  using perception::AdjacentIncident;
  if (AdjacentIncident(visible, {}, true) != 1u || AdjacentIncident(visible, {}, false) != 7u ||
      AdjacentIncident(visible, 3, false) != 1u || AdjacentIncident(visible, 3, true) != 7u ||
      AdjacentIncident(visible, 4, true) != 7u || AdjacentIncident(visible, 4, false) != 3u ||
      AdjacentIncident(visible, 7, true) || AdjacentIncident(visible, 1, false) || AdjacentIncident({}, {}, true))
    throw std::runtime_error("Incident navigation ignored the active filter or wrapped past an endpoint.");

  if (SceneFramePosition("1", 156) != 0u || SceneFramePosition("144", 156) != 143u ||
      SceneFramePosition("156", 156) != 155u || SceneFramePosition("1", 0))
    throw std::runtime_error("Frame jump used the wrong index.");
  for (const auto* input : {"", "0", "-1", "157", "1.5", "4+2", "7x", "99999999999999999999999"})
    if (SceneFramePosition(input, 156)) throw std::runtime_error("Invalid frame jump accepted.");
}

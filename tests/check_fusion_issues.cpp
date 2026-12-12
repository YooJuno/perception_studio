#include "fusion_results.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using namespace perception;

ReviewBox Label(std::string id, std::string name)
{
  return {std::move(id), std::move(name), {3., 0., 0.}, {2., 1., 1.}, {0., 0., 0., 1.}};
}

const FusionBox& OnlyIssue(const std::vector<FusionBox>& issues, const char* id)
{
  if (issues.size() != 1 || issues.front().box.id != id)
    throw std::runtime_error(std::string("Expected exactly this issue: ") + id);
  return issues.front();
}
}

int main()
{
  using namespace perception;
  try {
    FusionResults results;
    results.lidar.emplace();
    results.fusion.emplace();
    const auto pedestrian = Label("pedestrian-label", "pedestrian");
    const auto cyclist = Label("cyclist-label", "bicycle");
    const auto newly_missed = Label("newly-missed-pedestrian", "pedestrian");
    results.lidar->missed = {pedestrian, cyclist};
    results.fusion->missed = {cyclist, newly_missed};
    results.lidar->boxes = {{Label("predicted-pedestrian", "pedestrian"), .7, true},
                            {Label("matched-pedestrian", "pedestrian"), .9, false},
                            {Label("predicted-car", "car"), .8, true}};
    results.fusion->boxes = {{Label("fusion-pedestrian", "pedestrian"), .6, true}};

    FusionIssueFilter filter{FusionIssueKind::Missed, FusionDetector::Lidar, {}, "pedestrian"};
    const auto misses = FindFusionIssues(results, filter);
    if (OnlyIssue(misses, "pedestrian-label").score) throw std::runtime_error("A dataset label gained a detector score.");

    filter.kind = FusionIssueKind::FalsePositive;
    const auto false_positives = FindFusionIssues(results, filter);
    if (OnlyIssue(false_positives, "predicted-pedestrian").score != .7)
      throw std::runtime_error("The detector score was not preserved.");
    filter.detector = FusionDetector::Fusion;
    OnlyIssue(FindFusionIssues(results, filter), "fusion-pedestrian");

    filter.kind = FusionIssueKind::Recovered;
    filter.class_name.clear();
    OnlyIssue(FindFusionIssues(results, filter), "pedestrian-label");
    filter.kind = FusionIssueKind::NewlyMissed;
    OnlyIssue(FindFusionIssues(results, filter), "newly-missed-pedestrian");
    results.fusion.reset();
    if (!FindFusionIssues(results, filter).empty()) throw std::runtime_error("A paired issue needs both detector outputs.");
  } catch (const std::exception& problem) {
    std::cerr << problem.what() << '\n';
    return 1;
  }
}

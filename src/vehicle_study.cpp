#include "vehicle_study.hpp"
#include "content_digest.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>

namespace perception {
namespace {
using Json = nlohmann::json;
constexpr double idle_limit = 30.;

Json Box(const ReviewBox& box)
{
  return {{"center_m", box.center}, {"orientation_xyzw", ReviewBoxOrientation(box)}, {"size_m", box.size}};
}

struct Totals {
  std::size_t pairs{}, changed[2]{}, edits[2]{}, camera[2]{};
  double seconds[2]{};
  void Add(const VehicleAttempt& a) {
    const int i = a.proposed;
    if (!i) ++pairs;
    changed[i] += a.adjustment != std::array<float,4>{};
    edits[i] += a.edits;
    camera[i] += !a.camera_channels.empty();
    seconds[i] += a.seconds;
  }
  Json Summary() const {
    Json result{{"pairs", pairs}};
    for (int i : {0,1})
      result[i ? "proposed" : "original"] = {{"changed", changed[i]}, {"edits", edits[i]}, {"seconds", seconds[i]},
                                           {"camera_frames", camera[i]}};
    return result;
  }
};
}

VehicleStudy::VehicleStudy(const VehicleReview& review, std::uint32_t seed) : digest_(review.digest), seed_(seed)
{
  if (review.changes.empty()) throw std::runtime_error("Select vehicle frames first");
  std::vector<std::size_t> order(review.changes.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 random(seed);
  std::shuffle(order.begin(), order.end(), random);
  std::map<std::string, bool> starts;
  for (auto i : order) {
    auto& proposed = starts.try_emplace(review.changes[i].method, (random() & 1) != 0).first->second;
    attempts_.push_back({i, proposed});
    proposed = !proposed;
  }
  // Preserve the spacing between repeats even with mixed proposal methods.
  for (std::size_t i = 0; i < order.size(); ++i)
    attempts_.push_back({order[i], !attempts_[i].proposed});
}

void VehicleStudy::Resume(double now)
{
  if (Done() || active_ || !std::isfinite(now)) throw std::runtime_error("Invalid study start");
  active_ = true;
  last_ = activity_ = now;
}

void VehicleStudy::Tick(double now, bool focused, bool input)
{
  if (!active_) return;
  if (!focused || !std::isfinite(now) || now < last_ || now - last_ > 2.) {
    Pause();
    return;
  }
  const double timeout = activity_ + idle_limit;
  attempts_[current_].seconds += std::min(now, timeout) - last_;
  last_ = now;
  if (now >= timeout) Pause();
  else if (input) activity_ = now;
}

void VehicleStudy::Adjust(const std::array<float,4>& values, bool committed)
{
  if (!active_) throw std::runtime_error("Start the trial before editing");
  for (int i = 0; i < 4; ++i)
    if (!std::isfinite(values[i]) || std::abs(values[i]) > (i == 3 ? 180.f : 100.f))
      throw std::runtime_error("Invalid vehicle pose adjustment");
  auto& attempt = attempts_[current_];
  attempt.adjustment = values;
  if (committed) ++attempt.edits;
}

void VehicleStudy::ExcludeCameraLoad(double seconds)
{
  if (!active_ || !std::isfinite(seconds) || seconds < 0.) throw std::runtime_error("Invalid image load interval");
  last_ += seconds;
  activity_ += seconds;
}

void VehicleStudy::RecordCamera(const std::string& channel, bool overlay)
{
  if (!active_ || channel.empty()) throw std::runtime_error("Expected an active camera view");
  attempts_[current_].camera_channels.insert(channel);
  if (overlay) attempts_[current_].overlay_channels.insert(channel);
}

void VehicleStudy::Finish(bool skip)
{
  if (!active_) throw std::runtime_error("Resume before recording a decision");
  attempts_[current_++].skipped = skip;
  Pause();
}

const ReviewBox& StartingBox(const VehicleReview& review, const VehicleAttempt& attempt)
{
  const auto& change = review.changes.at(attempt.change);
  const auto& loc = change.location;
  return attempt.proposed ? review.tracks.tracks.at(loc.track).observations.at(loc.observation).box : change.original;
}

ReviewBox AdjustedBox(const ReviewBox& box, const VehicleAttempt& attempt)
{
  auto result = box;
  const auto q = ReviewBoxOrientation(box);
  const auto& v = attempt.adjustment;
  Eigen::Map<Eigen::Vector3d>(result.center.data()) +=
      Eigen::Quaterniond(q[3],q[0],q[1],q[2]) * (Eigen::Vector3d(v[0],v[1],v[2]) * .01);
  result.yaw_deg += v[3];
  return result;
}

Json VehicleStudy::Report(const VehicleReview& review) const
{
  if (!Done() || review.digest != digest_ || review.changes.size()*2 != Count())
    throw std::runtime_error("Complete both passes on the same draft");
  Json rows = Json::array();
  Totals overall;
  std::map<std::string, Totals> methods;
  const auto n = review.changes.size();
  for (std::size_t i = 0; i < Count(); ++i) {
    const auto& attempt = attempts_[i];
    const auto& change = review.changes.at(attempt.change);
    const auto& track = review.tracks.tracks.at(change.location.track);
    const auto& row = track.observations.at(change.location.observation);
    const auto& token = review.tracks.session->frames.at(row.frame).token;
    const auto& box = StartingBox(review, attempt);
    const bool paired = !attempt.skipped && !attempts_[(i+n)%Count()].skipped;
    if (paired) {
      overall.Add(attempt);
      methods[change.method].Add(attempt);
    }
    rows.push_back({{"scene",track.scene}, {"profile",track.profile}, {"track_id",track.id}, {"frame",token},
      {"source_scan_sha256",change.scan_sha256}, {"method",change.method}, {"pass",i/n+1},
      {"start",attempt.proposed ? "proposed" : "original"}, {"skipped",attempt.skipped}, {"paired",paired},
      {"overlay_channels",attempt.overlay_channels}, {"camera_channels",attempt.camera_channels},
       {"seconds",attempt.seconds}, {"edits",attempt.edits}, {"initial_box",Box(box)},
      {"final_box",attempt.skipped ? Json(nullptr) : Box(AdjustedBox(box,attempt))}});
  }
  auto summary = overall.Summary();
  summary["excluded_pairs"] = n - overall.pairs;
  summary["by_method"] = Json::object();
  for (const auto& [name, totals] : methods) summary["by_method"][name] = totals.Summary();
  return {{"type","VehicleReviewStudy"}, {"schema_version",1}, {"draft_sha256",digest_}, {"seed",seed_},
          {"idle_timeout_s",idle_limit}, {"summary",summary}, {"attempts",std::move(rows)}};
}

std::filesystem::path LatestVehicleDraft(const std::filesystem::path& scenes)
{
  // Search app-managed runs only. A signed-off revision is never a new comparison input.
  namespace files = std::filesystem;
  std::vector<std::pair<files::file_time_type, files::path>> options;
  std::error_code ec;
  for (const auto& run : files::directory_iterator(scenes, ec)) {
    if (run.is_symlink(ec) || !run.is_directory(ec)) continue;
    for (auto kind : {"filtered", "result"}) {
      const auto folder = run.path() / kind;
      const auto root = folder / "alignment-reviews";
      if (files::is_symlink(folder, ec) || files::is_symlink(root, ec)) continue;
      for (const auto& version : files::directory_iterator(root, ec)) {
        const auto path = version.path() / "tracks.json";
        if (version.is_symlink(ec) || files::is_symlink(path, ec) || !files::is_regular_file(path, ec) ||
            files::file_size(path, ec) > 128 * 1024 * 1024) continue;
        const auto time = files::last_write_time(path, ec);
        if (!ec) options.emplace_back(time, path);
      }
    }
  }
  std::sort(options.rbegin(), options.rend());
  for (const auto& option : options) {
    std::ifstream input(option.second);
    const auto document = Json::parse(input, nullptr, false);
    if (document.contains("vehicle_alignment") && !document.at("vehicle_alignment").contains("summary"))
      return option.second;
  }
  return {};
}

std::filesystem::path SaveVehicleStudy(const VehicleReview& review, const VehicleStudy& study)
{
  const auto root = review.file.parent_path() / "studies";
  if (std::filesystem::is_symlink(root) || std::filesystem::is_symlink(review.file) || std::filesystem::file_size(review.file) > 128 * 1024 * 1024)
    throw std::runtime_error("Invalid vehicle draft or study folder");
  std::ifstream input(review.file, std::ios::binary);
  const std::string contents{std::istreambuf_iterator<char>(input), {}};
  if (ContentSha256(contents) != review.digest) throw std::runtime_error("Draft changed during study");
  return WriteVersionedReview(root, "effort.json", study.Report(review));
}
}

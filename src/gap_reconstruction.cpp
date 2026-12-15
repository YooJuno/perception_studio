#include "gap_reconstruction.hpp"
#include <imgui.h>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <fstream>

namespace perception {
namespace fs = std::filesystem;
using Json = nlohmann::json;
namespace {
void PlaceBox(RebuiltGap& frame, const Json& row, const Json& matrix)
{
  Eigen::Matrix4d pose;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) pose(i,j) = matrix.at(i).at(j).get<double>();
  const auto basis = pose.topLeftCorner<3,3>();
  const auto offset = pose.topRightCorner<3,1>();
  if (!pose.allFinite() || !pose.row(3).isApprox(Eigen::RowVector4d(0,0,0,1), 1e-6) ||
      !basis.isUnitary(1e-6) || basis.determinant() < 0 || offset.norm() > 1e5)
    throw std::runtime_error("Invalid reconstructed pose");
  const auto& source = row.at("box_lidar");
  const auto q = source.at("orientation_xyzw").get<std::array<double,4>>();
  const Eigen::Quaterniond rotation(q[3],q[0],q[1],q[2]);
  if (!std::isfinite(rotation.norm()) || std::abs(rotation.norm()-1.) > 1e-5)
    throw std::runtime_error("Invalid source pose");
  auto& box = frame.box;
  box.size = source.at("size_m").get<decltype(box.size)>();
  box.center = source.at("center_m").get<decltype(box.center)>();
  Eigen::Map<Eigen::Vector3d>(box.center.data()) += rotation * offset;
  const auto orientation = rotation * Eigen::Quaterniond(basis);
  const auto forward = orientation * Eigen::Vector3d::UnitX();
  box.source_rotation = {orientation.x(),orientation.y(),orientation.z(),orientation.w()};
  box.yaw_deg = std::atan2(forward.y(), forward.x()) * 180. / std::acos(-1.);
  if (!ValidReviewBox(box)) throw std::runtime_error("Invalid reconstructed box");
  for (int i = 0; i < 8; ++i) {
    Eigen::Vector3d local;
    for (int axis = 0; axis < 3; ++axis) local[axis] = box.size[axis] * (i & (1 << axis) ? .5 : -.5);
    const Eigen::Vector3d p = basis * local + offset;
    frame.corners.push_back({float(p.x()),float(p.y()),float(p.z())});
  }
}

std::vector<Vec3> Points(const Json& value)
{
  if (!value.is_array() || value.empty() || value.size() > 2048)
    throw std::runtime_error("Invalid reconstruction sample size");
  std::vector<Vec3> points;
  for (const auto& row : value) {
    if (!row.is_array() || row.size() != 3) throw std::runtime_error("Invalid reconstruction point");
    const auto p = row.get<std::array<float, 3>>();
    for (auto v : p) if (!(std::abs(v) < 1e5f)) throw std::runtime_error("Invalid reconstruction coordinate");
    points.push_back({p[0], p[1], p[2]});
  }
  return points;
}
}

const RebuiltGap* GapReconstruction::Find(std::size_t track, std::size_t row) const
{
  const auto it = frames.find({track, row});
  return it == frames.end() ? nullptr : &it->second;
}

void GapReconstruction::Load(const fs::path& file, const GapIndex& index, const Json& tracks,
                             const std::string& digest)
{
  if (fs::file_size(file) > 32 * 1024 * 1024) throw std::runtime_error("Reconstruction report too large");
  std::ifstream input(file);
  const auto report = Json::parse(input);
  const bool checked = !report.at("reference_sha256").is_null();
  if (report.at("type") != "ObjectGapReconstruction" || report.at("schema_version") != 1 ||
      report.at("index_sha256") != digest || report.at("radius_m") != .20 ||
      (checked && report.at("reference_sha256") != "390d4208b4c67e8974bef5adfec5a9f2fb5d48ea77c6e53d7afd5d009602f616"))
    throw std::runtime_error("Reconstruction belongs to a different object revision");
  decltype(frames) parsed;
  const auto& entries = report.at("frames");
  if (!entries.is_array()) throw std::runtime_error("Invalid reconstruction list");
  std::map<std::pair<std::size_t,std::size_t>,const GapRun*> expected;
  for (const auto& run : index.runs) if (run.Bracketed())
    for (auto k = run.first; k <= run.last; ++k) expected.emplace(std::make_pair(run.track,k), &run);
  if (expected.size() != entries.size()) throw std::runtime_error("Incomplete reconstruction");
  for (const auto& entry : entries) {
    const auto i = entry.at("track").get<std::size_t>(), j = entry.at("row").get<std::size_t>();
    const auto* run = expected.at({i,j});
    if (entry.at("before") != *run->before || entry.at("after") != *run->after ||
        entry.at("frame") != tracks.at(i).at("observations").at(j).at("frame"))
      throw std::runtime_error("Mismatched gap measurements");
    expected.erase({i,j});
    auto& frame = parsed[{i,j}];
    frame.status = entry.at("status").get<std::string>();
    if (frame.status == "missing_pose" || frame.status == "class_change") continue;
    PlaceBox(frame, tracks.at(i).at("observations").at(j), entry.at("box_from_estimate"));
    frame.original = Points(entry.at("original"));
    frame.predicted = Points(entry.at("predicted"));
    if (frame.original.size() != frame.predicted.size()) throw std::runtime_error("Mismatched shape samples");
    if (!checked && frame.status == "unverified") continue;
    if (!checked) throw std::runtime_error("Missing instance labels");
    if (frame.status == "uncertain" || frame.status == "id_change" || frame.status == "no_returns") continue;
    if (frame.status != "scored") throw std::runtime_error("Invalid gap status");
    frame.reference = Points(entry.at("reference"));
    frame.observed = entry.at("observed").get<int>();
    frame.original_hits = entry.at("original_hits").get<int>();
    frame.recovered_hits = entry.at("recovered_hits").get<int>();
    frame.instance = entry.at("instance_code").get<int>() % 1000;
    if (frame.instance < 1 || frame.observed < int(frame.reference.size()) ||
        std::min(frame.original_hits, frame.recovered_hits) < 0 ||
        std::max(frame.original_hits, frame.recovered_hits) > frame.observed)
      throw std::runtime_error("Invalid instance score");
    if (auto matches = entry.find("reference_matches"); matches != entry.end()) {
      if (!matches->is_array() || matches->size() != frame.reference.size())
        throw std::runtime_error("Instance labels differ from preview points");
      std::array<int,2> totals{};
      for (const auto& pair : *matches) {
        if (!pair.is_array() || pair.size() != 2 || !pair[0].is_boolean() || !pair[1].is_boolean())
          throw std::runtime_error("Invalid instance preview match");
        const auto flags = pair.get<std::array<bool,2>>();
        frame.reference_matches.push_back(flags);
        totals[0] += flags[0];
        totals[1] += flags[1];
      }
      const auto omitted = frame.observed - int(frame.reference.size());
      if (frame.original_hits < totals[0] || frame.original_hits > totals[0] + omitted ||
          frame.recovered_hits < totals[1] || frame.recovered_hits > totals[1] + omitted)
        throw std::runtime_error("Instance preview counts differ from scores");
    }
  }
  frames = std::move(parsed);
  verified = checked;
  error.clear();
}

void GapReconstruction::Restore(const fs::path& folder, const GapIndex& index, const Json& tracks,
                                const std::string& digest)
{
  const auto root = folder / "objects/reconstruction";
  std::error_code ec;
  std::vector<std::pair<fs::file_time_type, fs::path>> files;
  for (const auto& dir : fs::directory_iterator(root / "runs", ec)) {
    const auto path = dir.path() / "result/report.json";
    const auto time = fs::last_write_time(path, ec);
    if (!ec) files.emplace_back(time, path);
  }
  std::sort(files.rbegin(), files.rend());
  for (const auto& item : files) {
    try { Load(item.second, index, tracks, digest); break; }
    catch (const std::exception& e) { error = e.what(); }
  }
}

bool GapReconstruction::Controls(const fs::path& folder, const GapIndex& index, const Json& tracks,
                                  const std::string& digest)
{
  const bool mini = !index.session.frames.empty() && index.session.frames.front().dataset == "nuscenes";
  try {
    if (auto file = job.Poll()) {
      Load(*file, index, tracks, digest);
      show = true;
      original_pose = false;
      return true;
    }
    if (job.Active()) {
      ImGui::TextDisabled("Reconstructing gaps…");
      ImGui::SameLine();
      if (ImGui::SmallButton("Stop")) job.Cancel();
    } else {
      if (frames.empty()) {
        if (ImGui::Button("Reconstruct")) job.StartGapReconstruction(folder, false);
        ImGui::SetItemTooltip("Place measured points from the two adjacent scans at the estimated gap pose.");
      } else {
        ImGui::Checkbox("Reconstruction", &show);
        ImGui::SetItemTooltip("Show the two adjacent scans at the estimated pose. Turn off to inspect raw rays.");
      }
      const bool legacy = verified && std::any_of(frames.begin(), frames.end(), [](const auto& entry) {
        return entry.second.status == "scored" && entry.second.reference_matches.empty();
      });
      if (mini && (!verified || legacy) && !job.Active()) {
        if (!frames.empty() && ImGui::GetContentRegionAvail().x > 340.f) ImGui::SameLine();
        if (ImGui::Button(legacy ? "Refresh verification" : "Verify with Mini"))
          job.StartGapReconstruction(folder, true);
        ImGui::SetItemTooltip("Reconstruct and check instance IDs with nuScenes Panoptic Mini (2.1 MB).");
      }
    }
  } catch (const std::exception& e) { error = e.what(); }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  return false;
}
}

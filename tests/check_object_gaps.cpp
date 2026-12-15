#include "vehicle_returns.hpp"
#include "object_gaps.hpp"

#include <iostream>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <set>

using namespace perception;
using Json = nlohmann::json;

static void Check(bool value)
{
  if (!value) throw std::runtime_error("Gap review invariant failed");
}

static void Regression()
{
  PreparedSession session;
  Json rows = Json::array();
  for (int i = 0; i < 7; ++i) {
    SessionFrame frame{};
    frame.scene = "segment";
    frame.token = std::to_string(i);
    frame.timestamp_ns = 1'000'000'000 + i * 100'000'000;
    frame.timestamp_domain = "sensor";
    session.frames.push_back(frame);
    const bool measured = i == 0 || i == 3;
    Json row{{"frame", frame.token}, {"timestamp_ns", *frame.timestamp_ns}, {"timestamp_domain", "sensor"},
             {"status", measured ? "measured" : "unmeasured"},
             {"box_lidar", {{"center_m", {0,0,10}}, {"size_m", {4,2,2}}, {"orientation_xyzw", {0,0,0,1}}}}};
    if (!measured) row["visibility"] = {{"status", i == 2 ? "foreground" : "mixed"}, {"foreground", 15}};
    rows.push_back(row);
  }
  SessionCamera camera{};
  camera.channel = "front";
  camera.timestamp_domain = "sensor";
  camera.timestamp_ns = *session.frames[2].timestamp_ns + 50'000'000;
  camera.calibration = MetadataState::Available;
  camera.geometry = SessionCameraGeometry{{100,0,320,0,100,240,0,0,1}, {1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1}, {640,480}};
  session.frames[2].cameras.push_back(camera);
  camera.timestamp_ns = *camera.timestamp_ns + 1;
  session.frames[2].cameras.push_back(camera);
  camera.timestamp_ns = *session.frames[2].timestamp_ns;
  camera.timestamp_domain = "unrelated";
  session.frames[2].cameras.push_back(camera);
  rows.erase(5);
  Json track{{"observations", rows}, {"scene","segment"}, {"points",20}};
  const auto gaps = IndexObjectGaps(session, Json::array({track}));
  Check(gaps.runs.size() == 3 && gaps.runs[0].Bracketed() && gaps.runs[0].focus == 2);
  Check(gaps.runs[0].first == 1 && gaps.runs[0].last == 2 && gaps.runs[0].before == 0 && gaps.runs[0].after == 3);
  const auto cameras = gaps.Cameras(track, 2);
  Check(cameras.size() == 1 && cameras.front().offset_ms == 50. && cameras.front().projection.edges.size() == 12);
  ReviewBox focus{"car", "car", {0.,0.,10.}, {4.,2.,2.}, {0.,0.,0.,1.}, 0.};
  // Rays through the projected rectangle but outside the actual silhouette must not count.
  const VehicleScan scan{{0,0,8}, {0,0,8.91f}, {0,0,9}, {0,0,11.2f}, {3,0,8},
                         {0,0,-1}, {NAN,0,8}, {1.5f,0,8}, {0,0,10}};
  const auto hits = ProjectVehicleReturns(scan,*camera.geometry,focus);
  Check(hits.nearer.size()==2 && hits.surface.size()==3 && hits.nearer[0][0]==320.f);
  auto rotated = focus;
  rotated.yaw_deg = 90.;
  Check(ProjectVehicleReturns(scan,*camera.geometry,rotated).nearer.size()==1);
  auto shifted = *camera.geometry;
  shifted.camera_from_lidar[3] = -3.;
  const auto rays = ProjectVehicleReturns({{2,0,5},{0,0,5},{1,0,10}},shifted,focus);
  Check(rays.nearer.size()==1 && rays.nearer[0][0]==300.f && rays.surface.size()==1);
  auto view_frame = session.frames.at(2);
  auto narrow = view_frame.cameras.front();
  narrow.channel = "narrow";
  narrow.geometry->intrinsics[0] = 200;
  narrow.timestamp_ns = *view_frame.timestamp_ns - 50'000'000;
  view_frame.cameras.push_back(narrow);
  const auto views = VehicleViews(view_frame, focus);
  Check(views.size()==2 && views.front().channel=="narrow" && views.front().offset_ms==-50.);
  // A long vehicle can fill a side camera but project its front beyond the image.
  auto long_box = focus;
  long_box.size[0] = 36.;
  Check(VehicleViews(view_frame, long_box).front().channel == "narrow");
  Check(VehicleViews(view_frame, long_box, true).front().channel == "front");
  const auto front = VehicleFrontPixel(*camera.geometry, focus);
  Check(front && std::abs(front->at(0) - 340.) < 1e-6);
  focus.yaw_deg = 180.;
  const auto flipped = VehicleFrontPixel(*camera.geometry, focus);
  Check(flipped && std::abs(flipped->at(0) - 300.) < 1e-6);
  focus.center[2] = -10.;
  Check(!VehicleFrontPixel(*camera.geometry, focus));
  focus.center[2] = 10.;
  view_frame.cameras.back().timestamp_ns = *view_frame.timestamp_ns - 50'000'001;
  Check(VehicleViews(view_frame, focus).size()==1);
  view_frame.timestamp_ns.reset();
  Check(VehicleViews(view_frame, focus).empty());
  auto& row = track["observations"][2];
  row["visibility"]["examples"]["foreground"] = {{1.,0.,-5.,11}, {0.,0.,-11.,24}, {100.,0.,-5.,66}};
  const double half = std::sqrt(.5);
  row["box_lidar"]["orientation_xyzw"] = {0,0,half,half};
  const auto pixels = ProjectGapReturns(row, cameras[0]);
  Check(pixels[0].size() == 1 && std::abs(pixels[0][0][0] - 320) < 1e-6 && std::abs(pixels[0][0][1] - 260) < 1e-6);
  const auto instance = ProjectGapPoints(row, cameras[0], {{1,0,-5},{0,0,-11},{100,0,-5}});
  Check(instance.size()==3 && instance[0] && *instance[0]==pixels[0][0] && !instance[1] && !instance[2]);
  track["observations"][2]["box_lidar"]["center_m"] = {0,0,-10};
  Check(gaps.Cameras(track, 2).empty());
  track["observations"][2]["timestamp_domain"] = "unrelated";
  Check(!gaps.Find(track, 2));
  Check(IndexObjectGaps(session, Json::array({track})).runs.size() == 4);
  Check(IndexObjectGaps(session, Json::array()).runs.empty());
}

int main(int argc, char** argv)
{
  Regression();
  for (int arg = 1; arg < argc; ++arg) {
    const auto folder = std::filesystem::u8path(argv[arg]);
    const auto document = Json::parse(std::ifstream(folder / "objects/index.json"));
    const auto& tracks = document.at("tracks");
    const auto gaps = IndexObjectGaps(ReadPreparedSession(folder), tracks);
    std::set<std::pair<std::size_t, std::size_t>> seen;
    std::map<std::string, int> kinds;
    std::size_t expected{}, bracketed{}, rgb{}, triples{}, blocked{}, projected{};
    for (const auto& track : tracks)
      for (const auto& row : track.at("observations")) expected += row.contains("visibility");
    const auto check_image = [&](const Json& track, std::size_t i) {
      const auto options = gaps.Cameras(track, i);
      if (options.empty()) return false;
      const auto& image = options.front();
      const auto pixels = cv::imread(image.image.string());
      Check(!pixels.empty() && pixels.cols == image.dimensions[0] && pixels.rows == image.dimensions[1]);
      return true;
    };
    for (const auto& gap : gaps.runs) {
      const auto& track = tracks.at(gap.track);
      bool foreground = false;
      for (auto i = gap.first; i <= gap.last; ++i) {
        Check(seen.emplace(gap.track, i).second && gaps.Find(track, i));
        const auto status = track.at("observations").at(i).at("visibility").at("status").get<std::string>();
        ++kinds[status];
        foreground |= status == "foreground";
        rgb += check_image(track, i);
        const auto cameras = gaps.Cameras(track, i);
        if (!cameras.empty()) {
          const auto pixels = ProjectGapReturns(track.at("observations").at(i), cameras.front());
          for (const auto& group : pixels) projected += group.size();
        }
      }
      blocked += foreground;
      if (gap.Bracketed()) {
        ++bracketed;
        triples += check_image(track, *gap.before) && check_image(track, gap.focus) && check_image(track, *gap.after);
      }
    }
    Check(seen.size() == expected && expected);
    std::cout << Json{{"scene",tracks.at(0).at("scene")}, {"frames",expected}, {"runs",gaps.runs.size()},
                      {"statuses",kinds}, {"runs_with_foreground",blocked}, {"bracketed",bracketed},
                      {"projected_return_samples", projected}, {"projectable_frames",rgb}, {"projectable_triplets",triples}}.dump() << '\n';
  }
}

#include "vehicle_study.hpp"
#include "content_digest.hpp"
#include <cmath>
#include <chrono>
#include <fstream>
#include <iostream>
#include <set>

using namespace perception;

static void Check(bool ok)
{
  if (!ok) throw std::runtime_error("Vehicle effort check failed");
}

template<class Action> void Reject(Action action)
{
  try { action(); }
  catch (const std::runtime_error&) { return; }
  throw std::runtime_error("Expected study validation failure");
}

int main()
{
  VehicleReview review;
  review.digest = ContentSha256("draft");
  auto session = std::make_shared<PreparedSession>();
  review.tracks.session = session;
  auto& track = review.tracks.tracks.emplace_back();
  track.scene = "independent";
  track.id = "55";
  track.profile = "detector";
  for (std::size_t i = 0; i < 4; ++i) {
    session->frames.emplace_back().token = std::to_string(i);
    ReviewBox raw{"55","car",{1,2,3},{4,2,1},{0,0,0,1},90};
    auto proposed = raw;
    proposed.center[0] += .1;
    track.observations.push_back({i,proposed});
    review.changes.push_back({{0,i},raw,i<2 ? "icp" : "stationary","scan"});
  }
  VehicleStudy study(review, 42);
  Reject([&]{study.Report(review);});
  Reject([&]{study.Finish(false);});
  std::set<std::size_t> first;
  std::map<std::string,int> balance;
  std::vector<VehicleAttempt> attempts;
  while (!study.Done()) {
    const auto i = study.Index();
    attempts.push_back(study.Current());
    const auto& a = attempts.back();
    if (i < 4) {
      Check(first.insert(a.change).second);
      balance[review.changes[a.change].method] += a.proposed ? 1 : -1;
    } else Check(a.change == attempts[i-4].change && a.proposed != attempts[i-4].proposed);
    study.Resume(0.);
    if (a.proposed) {
      study.RecordCamera("FRONT");
      study.RecordCamera("FRONT");
      study.RecordCamera("LEFT",true);
    }
    study.Tick(.25,true,false);
    study.Tick(.5,false,true);
    Check(!study.Active());
    study.Resume(100.);
    study.Tick(105.,true,true);
    Check(!study.Active());
    study.Resume(120.);
    study.Tick(120.75,true,true);
    Reject([&]{study.Adjust({102,0,0,0},true);});
    study.Adjust({10,0,0,5},true);
    auto box = AdjustedBox(StartingBox(review,study.Current()),study.Current());
    Check(std::abs(box.center[1]-2.1)<1e-6 && box.yaw_deg==95.);
    if (a.proposed) study.Adjust({},true);
    study.Finish(i==5);
  }
  Check(balance.at("icp")==0 && balance.at("stationary")==0);
  auto report = study.Report(review);
  const auto& summary = report.at("summary");
  Check(summary.at("pairs")==3 && summary.at("excluded_pairs")==1);
  Check(summary.at("original").at("changed")==3 && summary.at("proposed").at("changed")==0);
  Check(summary.at("original").at("camera_frames")==0 && summary.at("proposed").at("camera_frames")==3);
  Check(report.at("attempts").at(attempts[0].proposed ? 0 : 4).at("camera_channels").size()==2);
  Check(report.at("attempts").at(attempts[0].proposed ? 0 : 4).at("overlay_channels")==nlohmann::json::array({"LEFT"}));
  Reject([&]{study.RecordCamera("FRONT");});
  Check(summary.at("original").at("edits")==3 && summary.at("proposed").at("edits")==6);
  Check(summary.at("original").at("seconds")==3. && summary.at("proposed").at("seconds")==3.);
  Check(report.at("attempts").at(1).at("paired")==false && report.at("attempts").at(5).at("final_box").is_null());
  VehicleStudy with_camera(review,12);
  with_camera.Resume(4.);
  with_camera.Tick(4.5, true, false);
  with_camera.ExcludeCameraLoad(2.5);
  with_camera.Tick(7.25, true, false);
  Check(with_camera.Active() && with_camera.Current().seconds == .75);
  VehicleStudy idle(review,12);
  idle.Resume(0.);
  for(int i=1;i<=31;++i) idle.Tick(i,true,false);
  Check(!idle.Active() && idle.Current().seconds == 30.);
  const auto temp = std::filesystem::temp_directory_path()/("vehicle-study-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  Check(std::filesystem::create_directory(temp));
  const auto root = temp/"run2/filtered/alignment-reviews";
  std::filesystem::create_directories(root/"v1");
  std::filesystem::create_directories(root/"v2");
  std::ofstream(root/"v1/tracks.json") << R"({"vehicle_alignment":{"changes":[]}})";
  std::ofstream(root/"v2/tracks.json") << R"({"vehicle_alignment":{"summary":{}}})";
  Check(LatestVehicleDraft(temp) == root/"v1/tracks.json");
  review.file = temp/"tracks.json";
  std::ofstream(review.file) << "draft";
  const auto saved = SaveVehicleStudy(review,study);
  Check(saved == temp/"studies/v1/effort.json");
  std::ifstream input(saved);
  auto loaded = nlohmann::json::parse(input);
  input.close();
  Check(loaded.at("summary")==summary);
  std::ofstream(review.file) << "different";
  Reject([&]{SaveVehicleStudy(review,study);});
  std::filesystem::remove_all(temp);
  std::cout << "Vehicle effort comparison passed\n";
}

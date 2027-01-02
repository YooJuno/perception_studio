#include "surround_review.hpp"
#include "surround_scores.hpp"
#include "content_digest.hpp"
#include "surround_near_field_ui.hpp"
#include "surround_profile_ui.hpp"
#include "parking_sequence_ui.hpp"
#include "parking_gaps_ui.hpp"
#include "parking_avm_ui.hpp"
#include "parking_avm_grid_ui.hpp"
#include "parking_avm_timeline_ui.hpp"
#include "parking_registered_map_ui.hpp"
#include "parkocc_occupancy_ui.hpp"
#include "parkocc_camera_projection_ui.hpp"
#include "parkocc_label_export_ui.hpp"
#include "parkocc_label_preview_ui.hpp"
#include "reverse_tracking_ui.hpp"
#include "fusion_report_job.hpp"
#include "driving_studio_ui.hpp"
#include "industrial_image.hpp"
#include "nuscenes_import_ui.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <imgui.h>
#include <memory>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace perception::surround
{
namespace
{
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr auto cyan = IM_COL32(38, 240, 205, 255);
constexpr auto yellow = IM_COL32(255, 185, 53, 255);
constexpr auto rose = IM_COL32(255, 88, 110, 255);
constexpr auto gray = IM_COL32(215, 220, 236, 230);
const char *Str(const Json &value)
{
  return value.get_ref<const std::string &>().c_str();
}

struct Review {
  const char *folder;
  const char *type;
  const char *runsFolder{"runs"};
  FusionReportJob job;
  std::string error;
  fs::path result;
  Json report;
  int index{};
  bool scanned{};

  void Load(const fs::path &file)
  {
    if (fs::file_size(file) > 16 * 1024 * 1024)
      throw std::runtime_error("Invalid review size.");
    std::ifstream stream(file);
    auto doc = Json::parse(stream);
    const int version = std::string_view(type) == "SurroundOverlap" ? 2 : 1;
    if (doc.at("type") != type || doc.at("schema_version") != version)
      throw std::runtime_error("Unexpected review type.");
    if (doc.at("type") == "SurroundSemantics") {
      if (doc.at("cameras").size() != 6)
        throw std::runtime_error("Incomplete camera set.");
    } else if (doc.at("type") == "SurroundProfile") {
      if (doc.at("frames") != 30 || doc.at("mode") != runsFolder)
        throw std::runtime_error("Incomplete CPU profile.");
    } else if (doc.at("type") == "SurroundOverlap") {
      if (!doc.at("cases").at("15").is_array() || !doc.at("cases").at("30").is_array() || doc.at("pairs").size() != 6)
        throw std::runtime_error("Incomplete camera overlap report");
    } else if (doc.at("type") == "ParkingAvmAlignment") {
      if (doc.at("pairs").size() != 4 || doc.at("canvas").size() != 2 || doc.at("frame_count").get<int>() < 1)
        throw std::runtime_error("Incomplete camera alignment report");
    } else if (doc.at("type") == "ParkOccOccupancy") {
      if (!doc.at("classes").is_array() || doc.at("classes").size() != 3 || !doc.at("totals").is_object())
        throw std::runtime_error("Incomplete ParkOcc occupancy report");
    } else if (doc.at("type") == "ParkOccCameraProjection") {
      if (!doc.at("cameras").is_array() || doc.at("cameras").size() != 4)
        throw std::runtime_error("Incomplete ParkOcc camera projection");
    } else if (!doc.at("frames").is_array() || doc.at("frames").empty()) {
      throw std::runtime_error("No samples in this review.");
    }
    const int start = doc.at("type") == "ParkingSequence" ? SequenceStart(doc) :
                      doc.at("type") == "ReverseTracking" ? ReverseStart(doc) : 0;
    report = std::move(doc);
    result = file.parent_path();
    error.clear();
    index = start;
  }

  void Latest(const fs::path &home, bool includeSamples = false)
  {
    if (scanned)
      return;
    scanned = true;
    std::vector<std::tuple<bool, fs::file_time_type, fs::path>> reports;
    const auto collect = [&](const char* directory, bool full) {
      std::error_code ec;
      for (const auto &run : fs::directory_iterator(home / folder / directory, ec)) {
        const auto file = run.path() / "result/report.json";
        const auto time = fs::last_write_time(file, ec);
        if (!ec)
          reports.emplace_back(full, time, file);
      }
    };
    collect(runsFolder, true);
    if (includeSamples) collect("samples", false);
    std::sort(reports.rbegin(), reports.rend());
    for (const auto &[full, time, file] : reports) {
      try {
        Load(file);
        return;
      } catch (const std::exception &e) {
        error = e.what();
      }
    }
  }

  bool Start(const char *label, const char *running)
  {
    if (!job.Active()) {
      if (ImGui::Button(label)) {
        error.clear();
        return true;
      }
    } else {
      ImGui::TextUnformatted(running);
      SameLineIfFits("Stop");
      if (ImGui::Button("Stop"))
        job.Cancel();
    }
    return false;
  }
};

Review road{"surround-semantics", "SurroundSemantics"};
Review axes{"", "SurroundAxes", "axes"};
Review overlap{"", "SurroundOverlap", "overlap"};
Review serialCpu{"surround-profile", "SurroundProfile", "serial"};
Review autoCpu{"surround-profile", "SurroundProfile", "auto"};
Review ten{"surround-semantics", "SurroundLidarseg", "scores-scenes"};
Review allFrames{"surround-semantics", "SurroundLidarseg", "scores-all"};
LabelScores labels;
bool nearFieldMode{};
int nearFieldDirection{};
Review garage3{"parking-sequences", "ParkingSequence"};
Review garage1{"parking-sequences/data1", "ParkingSequence"};
Review localParking{"parking-sequences/local", "ParkingSequence"};
Review *parkingScene = nullptr;
lidar_viewer::FileDialog parkingPicker;
Review dmpr{"parking-vision", "ParkingVision"};
Review vps{"parking-vision", "ParkingVision", "vps-runs"};
Review avm{"avm-alignment", "ParkingAvmAlignment"};
Review avmScan{"", "ParkingAvmTimeline", ""};
Review registeredAvm{"", "ParkOccRegisteredMap", ""};
Review occupancy{"", "ParkOccOccupancy", ""};
Review cameraProjection{"", "ParkOccCameraProjection", ""};
lidar_viewer::FileDialog avmPicker;
bool useVps{};
bool avmMode{};
Review sixViews{"reverse-tracking", "ReverseTracking", "surround"};
Review backing{"reverse-tracking", "ReverseTracking"};
Review gaps{"parking-gaps", "ParkingGaps"};
Review motion{"vehicle-motion", "VehicleMotion"};
std::unique_ptr<studio::render::Renderer> renderer;
std::array<studio::render::Texture, 2> textures;
std::array<fs::path, 2> paths;

void Photo(const fs::path &path, int slot, float width, float height)
{
  auto &tex = textures.at(slot);
  if (paths.at(slot) != path) {
    auto image = industrial::ReadImage(path, cv::IMREAD_COLOR);
    if (image.empty())
      throw std::runtime_error("Image unavailable. Run the analysis again.");
    cv::Mat rgba;
    cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
    if (!renderer)
      renderer = studio::render::CreateOpenGLRenderer();
    tex = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows, slot);
    paths.at(slot) = path;
  }
  const float scale = std::min(width / tex.width, height / tex.height);
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (width - tex.width * scale) / 2);
  ImGui::Image(ImTextureID(tex.handle), {tex.width * scale, tex.height * scale});
}

void EvaluateLabels(const fs::path &home, const Json &tracking, int &frame, int &camera)
{
  static bool full{}, collapse{};
  if (collapse) {
    ImGui::SetNextItemOpen(false);
    collapse = false;
  }
  if (!ImGui::TreeNode("Compare with LiDAR labels"))
    return;
  const bool running = ten.job.Active() || allFrames.job.Active();
  ImGui::BeginDisabled(running);
  ImGui::SetNextItemWidth(190);
  if (ImGui::BeginCombo("##EvaluationSet", full ? "All 404 frames" : "10 scene starts")) {
    if (ImGui::Selectable("10 scene starts", !full))
      full = false;
    if (ImGui::Selectable("All 404 frames", full))
      full = true;
    ImGui::EndCombo();
  }
  ImGui::EndDisabled();
  auto &scores = full ? allFrames : ten;
  scores.Latest(home);
  SameLineIfFits("Evaluate");
  if (running) {
    static double refresh{};
    static std::string progress;
    if (ImGui::GetTime() > refresh) {
      progress = scores.job.SurroundProgress();
      refresh = ImGui::GetTime() + .5;
    }
    scores.Start("", progress.empty() ? "Preparing labels…" : progress.c_str());
  } else {
    ImGui::BeginDisabled(road.job.Active());
    if (scores.Start(scores.report.is_null() ? "Evaluate" : "Recheck", ""))
      scores.job.StartLabelScores(home, full);
    ImGui::EndDisabled();
  }
  if (!scores.error.empty())
    ImGui::TextWrapped("%s", scores.error.c_str());
  if (scores.report.is_null()) {
    ImGui::TextWrapped("nuScenes lidarseg Mini · 1.8 MB. Each visible return counts once. "
                       "Completed masks are reused if you stop and restart.");
  } else {
    const auto *label_row = labels.Draw(scores.report, running || road.job.Active());
    const auto *near_row = DrawNearFieldScores(scores.report, running || road.job.Active(), nearFieldDirection);
    const auto *row = near_row ? near_row : label_row;
    if (!row) {
      ImGui::TreePop();
      return;
    }
    const auto &token = row->at("sample");
    int target = row->at("frame").get<int>() - 1;
    if (!tracking.is_null()) {
      const auto &frames = tracking.at("frames");
      auto found = std::find_if(frames.begin(), frames.end(),
                                [&](const Json &r) { return r.at("sample") == token; });
      target = found == frames.end() ? -1 : int(found - frames.begin());
    }
    if (target < 0 || target >= 404) {
      scores.error = "This sample is missing in the current tracking run. Select Sensors in Tracking.";
    } else {
      frame = target;
      road.error.clear();
      road.job.StartSemantics(home, token.get<std::string>());
      labels.focus = near_row == nullptr;
      nearFieldMode = near_row != nullptr;
      if (nearFieldMode) {
        camera = nearFieldDirection ? 3 : 0;
        labels.errors = false;
      }
      collapse = true;
    }
  }
  ImGui::TreePop();
}

void Road(const fs::path &home, const Json &tracking, int &frame, int &camera)
{
  if (!fs::is_regular_file(home / "datasets/nuscenes-mini/raw/v1.0-mini/scene.json")) {
    if (ImGui::Button("Download nuScenes Mini…"))
      OpenNuScenesMiniDownload();
    return;
  }
  EvaluateLabels(home, tracking, frame, camera);
  const bool standalone = tracking.is_null();
  const int count = standalone ? 404 : int(tracking.at("frames").size());
  int n = frame + 1;
  ImGui::SetNextItemWidth(std::min(360.f, ImGui::GetContentRegionAvail().x));
  if (ImGui::SliderInt("##Sample", &n, 1, count, "Frame %d", ImGuiSliderFlags_AlwaysClamp))
    frame = n - 1;
  const std::string sample =
      standalone ? "frame-" + std::to_string(n) : tracking.at("frames").at(frame).at("sample").get<std::string>();
  SameLineIfFits("Segment six views");
  if (road.Start("Segment six views", "Segmenting six views…"))
    road.job.StartSemantics(home, sample);
  if (road.report.is_null() ||
      (standalone ? road.report.value("frame", 0) != n : road.report.at("sample") != sample)) {
    ImGui::TextWrapped("SegFormer B0 · Cityscapes · Research use only. Uses six images and one LiDAR scan.");
    if (!road.report.is_null() && (!standalone || road.report.contains("frame")) &&
        ImGui::Button("Return to segmented frame")) {
      if (standalone)
        frame = std::clamp(road.report.value("frame", 1), 1, count) - 1;
      else
        for (int i = 0; i < count; ++i)
          if (tracking.at("frames").at(i).at("sample") == road.report.at("sample"))
            frame = i;
    }
    return;
  }
  static NearFieldPanel near_field;
  const bool has_near = road.report.value("near_field", false);
  if (has_near) {
    SameLineIfFits("Near vehicle");
    ImGui::Checkbox("Near vehicle", &nearFieldMode);
  }
  const bool show_near = has_near && nearFieldMode;
  const auto &views = road.report.at("cameras");
  SameLineIfFits("CAM_FRONT_RIGHT       ");
  ImGui::SetNextItemWidth(178);
  if (ImGui::BeginCombo("##Camera", Str(views.at(camera).at("name")))) {
    for (int i = 0; i < 6; ++i)
      if (ImGui::Selectable(Str(views.at(i).at("name")), i == camera))
        camera = i;
    ImGui::EndCombo();
  }
  if (road.job.Active() && labels.focus)
    return;
  const bool errors = labels.Errors(views, camera);
  if (show_near) {
    near_field.Prepare(road.result / "near-field.json");
    near_field.Controls();
  } else if (!errors)
    ImGui::TextWrapped("%s   ·   Road in teal, sidewalk in blue, road users in orange. Grid shows measured road and "
                     "elevated returns only. Dark cells are unknown.",
                     Str(road.report.at("scene")));
  if (ImGui::TreeNode("Grid and inference")) {
    const auto &counts = road.report.at("counts");
    ImGui::TextWrapped("60 x 60 m · 10 cm cells · %d road, %d elevated, %d unknown",
                       counts.at(1).get<int>(), counts.at(2).get<int>(), counts.at(0).get<int>());
    const auto &ms = views.at(camera).at("ms");
    if (ms.is_number())
      ImGui::Text("%.1f ms for this camera", ms.get<double>());
    else
      ImGui::TextDisabled("Cached mask");
    if (ImGui::Button("Copy output folder"))
      ImGui::SetClipboardText(road.result.u8string().c_str());
    ImGui::TreePop();
  }
  const auto area = ImGui::GetContentRegionAvail(), start = ImGui::GetCursorPos();
  if (area.x < 10 || area.y < 10)
    return;
  const bool wide = area.x > 840;
  const float side = wide ? std::min(area.y, .38f * area.x) : std::min(area.x, area.y * .5f);
  const auto file = errors ? "errors-" + std::to_string(camera) + "-" + std::to_string(labels.group)
                           : "view-" + std::to_string(camera);
  Photo(road.result / (file + ".jpg"), 0, wide ? area.x - side - 10 : area.x,
        wide ? area.y : area.y - side - 6);
  if (wide)
    ImGui::SetCursorPos({start.x + area.x - side, start.y});
  if (show_near) {
    if (!wide) ImGui::SetCursorPosX(start.x + (area.x-side)*.5f);
    near_field.Draw(side);
  } else {
    Photo(road.result / "map.png", 1, wide ? side : area.x, side);
  }
}

void Slots(const fs::path &home)
{
  using Set = FusionReportJob::ParkingSet;
  static double refresh{};
  static std::string progress;
  auto &previous = useVps ? vps : dmpr;
  ImGui::BeginDisabled(previous.job.Active());
  bool next = useVps;
  if (ImGui::RadioButton("DMPR-PS", !useVps))
    next = false;
  ImGui::SetItemTooltip("Directed entrances. Occupancy assumes a right angle.");
  ImGui::SameLine();
  if (ImGui::RadioButton("VPS-Net", useVps))
    next = true;
  ImGui::SetItemTooltip("Predict entrance, angle and occupancy from the same image.");
  ImGui::EndDisabled();
  auto &parking = next ? vps : dmpr;
  if (next != useVps) {
    useVps = next;
    parking.Latest(home);
    if (!previous.report.is_null() && !parking.report.is_null() &&
        previous.report.at("frames").size() == parking.report.at("frames").size())
      parking.index = previous.index;
  }
  const auto &report = parking.report;
  SameLineIfFits("Run all 2,338");
  if (parking.job.Active()) {
    if (ImGui::GetTime() >= refresh) {
      progress = parking.job.SurroundProgress();
      refresh = ImGui::GetTime() + .5;
    }
    parking.Start("", progress.empty() ? "Preparing parking models…" : ("Detecting slots " + progress).c_str());
  } else {
    progress.clear();
    auto run = [&](const char *name, Set samples) {
      if (ImGui::Button(name)) {
        parking.error.clear();
        parking.job.StartParking(home, samples, useVps);
      }
    };
    run("Run all 2,338", Set::Full);
    SameLineIfFits("Slanted 48");
    run("Slanted 48", Set::Slanted);
    SameLineIfFits("Quick test");
    run("Quick test", Set::Quick);
    ImGui::SetItemTooltip("Two images per condition. Uses the same dataset and original model weights.");
    if (!report.is_null() && (report.value("quick", false) || report.value("slanted", false))) {
      SameLineIfFits("Full results");
      if (ImGui::Button("Full results")) {
        parking.scanned = false;
        parking.Latest(home);
        if (report.value("quick", false) || report.value("slanted", false))
          parking.error = "No full results yet. Choose Run all 2,338.";
      }
    }
  }
  if (report.is_null()) {
    ImGui::TextWrapped("DMPR-PS + VPS-Net · 2,338 PS2.0 images. First run downloads test data, original models "
                       "and code (733 MB) plus any missing runtime.");
    return;
  }
  static std::string group = "All";
  const auto &metrics = report.at("metrics");
  if (!metrics.contains(group))
    group = "All";
  if (report.value("quick", false)) {
    ImGui::TextDisabled("12-image sample");
    SameLineIfFits("outdoor-normal daylight     ");
  }
  const bool slanted = report.value("slanted", false);
  if (slanted) {
    group = "outdoor-slanted";
    ImGui::TextDisabled("48 slanted views");
  } else {
    ImGui::SetNextItemWidth(215);
  }
  if (!slanted && ImGui::BeginCombo("##Condition", group.c_str())) {
    for (const auto &item : metrics.items())
      if (ImGui::Selectable(item.key().c_str(), item.key() == group)) {
        group = item.key();
        parking.index = 0;
      }
    ImGui::EndCombo();
  }
  const auto &totals = metrics.at(group);
  SameLineIfFits("Precision 100.0%    Recall 100.0%");
  ImGui::Text("Precision %.1f%%   Recall %.1f%%", 100 * totals.at("precision").get<double>(),
              100 * totals.at("recall").get<double>());
  if (totals.contains("angles") && useVps) {
    const auto &angles = totals.at("angles");
    SameLineIfFits("Angle within 10 deg 2338/2338");
    ImGui::Text("Angle within 10 deg %d/%d", angles.at("within_10").get<int>(), angles.at("matched").get<int>());
    ImGui::SetItemTooltip("Matched entrances only. VPS-Net predicts 67, 90 or 129 degrees.");
  }
  const bool occupancy = totals.contains("occupancy");
  static bool showStates = true;
  if (occupancy) {
    const auto &counts = totals.at("occupancy");
    ImGui::Checkbox("Show occupancy", &showStates);
    SameLineIfFits("Correct 2000/2000   ·   False vacant 100   ·   False occupied 100");
    ImGui::Text("Correct %d/%d   ·   False vacant %d   ·   False occupied %d", counts.at("correct").get<int>(),
                counts.at("classified").get<int>(), counts.at("false_free").get<int>(),
                counts.at("false_busy").get<int>());
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
      ImGui::SetTooltip("Matched stalls only. Excludes ego vehicle,\nunlabeled and unclassified slots.");
  }
  const auto &frames = report.at("frames");
  std::vector<int> selected;
  for (int i = 0; i < int(frames.size()); ++i)
    if (group == "All" || frames.at(i).at("group") == group)
      selected.push_back(i);
  if (selected.empty())
    return;
  int &idx = parking.index;
  const int count = int(selected.size());
  idx = std::clamp(idx, 0, count - 1);
  ImGui::BeginDisabled(totals.at("matches") == totals.at("predictions") &&
                       totals.at("matches") == totals.at("labels"));
  if (ImGui::Button("Next slot error")) {
    for (int j = 1; j <= count; ++j) {
      const auto &item = frames.at(selected[(idx + j) % count]);
      if (item.at("pairs").size() != item.at("predicted").size() ||
          item.at("pairs").size() != item.at("truth").size()) {
        idx = (idx + j) % count;
        break;
      }
    }
  }
  ImGui::EndDisabled();
  if (occupancy) {
    SameLineIfFits("Next occupancy error");
    const auto &counts = totals.at("occupancy");
    ImGui::BeginDisabled(counts.at("correct") == counts.at("classified"));
    if (ImGui::Button("Next occupancy error")) {
      for (int j = 1; j <= count; ++j) {
        if (!frames.at(selected[(idx + j) % count]).at("errors").empty()) {
          showStates = true;
          idx = (idx + j) % count;
          break;
        }
      }
    }
    ImGui::EndDisabled();
  }
  if (useVps && totals.contains("angles") && totals.at("angles").at("within_10") != totals.at("matches")) {
    SameLineIfFits("Next angle error");
    if (ImGui::Button("Next angle error")) {
      for (int j = 1; j <= count; ++j) {
        if (!frames.at(selected[(idx + j) % count]).at("angle_errors").empty()) {
          idx = (idx + j) % count;
          break;
        }
      }
    }
  }
  SameLineIfFits("Next image");
  if (ImGui::Button("Next image"))
    idx = (idx + 1) % count;
  SameLineIfFits("Image 2338             ");
  int number = idx + 1;
  ImGui::SetNextItemWidth(-1);
  if (ImGui::SliderInt("##Image", &number, 1, count, "Image %d", ImGuiSliderFlags_AlwaysClamp))
    idx = number - 1;
  const auto &item = frames.at(selected[idx]);
  const auto file = fs::u8path(item.at("image").get<std::string>());
  if (file.has_root_path() || file.has_parent_path() || file.extension() != ".jpg")
    throw std::runtime_error("Invalid PS2.0 path.");
  const int hits = int(item.at("pairs").size());
  ImGui::TextWrapped("%s   ·   %s   ·   %d matched (teal)   ·   %d missed (red)   ·   %d extra (amber)",
                     Str(item.at("image")), Str(item.at("group")), hits, int(item.at("truth").size()) - hits,
                     int(item.at("predicted").size()) - hits);
  if (ImGui::TreeNode("Model timing")) {
    ImGui::Text("PS2.0 · %s / %s · %s · p50 %.1f ms · p95 %.1f ms", Str(report.at("system")),
                Str(report.at("machine")), Str(report.at("device")), report.at("p50_ms").get<double>(),
                report.at("p95_ms").get<double>());
    if (ImGui::Button("Copy results folder"))
      ImGui::SetClipboardText(parking.result.u8string().c_str());
    ImGui::TreePop();
  }
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 10 || area.y < 10)
    return;
  Photo(home / parking.folder / "test-images" / file, 0, area.x, area.y);
  const auto start = ImGui::GetItemRectMin(), end = ImGui::GetItemRectMax();
  auto *draw = ImGui::GetWindowDrawList();
  const float side = end.x - start.x;
  for (int type = 0; type < 2; ++type) {
    const auto &slots = item.at(type ? "truth" : "predicted");
    for (int i = 0; i < int(slots.size()); ++i) {
      const auto &pairs = item.at("pairs");
      bool matched = std::any_of(pairs.begin(), pairs.end(), [&](const Json &p) { return p.at(type) == i; });
      if (type && matched)
        continue;
      const auto p = slots.at(i).get<std::array<float, 4>>();
      const auto color = type ? rose : matched ? cyan : yellow;
      const ImVec2 a{start.x + p[0] * side, start.y + p[1] * side},
          b{start.x + p[2] * side, start.y + p[3] * side};
      const float dx = b.x - a.x, dy = b.y - a.y, len = std::hypot(dx, dy);
      if (!(len > 0))
        continue;
      const float d = std::min(.13f * side, .4f * len) / len;
      std::string caption;
      bool wrong = false;
      if (occupancy && showStates && !type) {
        const auto &state = item.at("occupancy").at(i).at("state");
        const auto &errors = item.at("errors");
        wrong = std::find(errors.begin(), errors.end(), i) != errors.end();
        caption = state.is_null() ? "Unknown" : state == 0 ? "Vacant" : "Occupied";
        if (wrong)
          caption += state == 0 ? " / GT occupied" : " / GT vacant";
      }
      const int angle = type ? (item.contains("truth_angles") ? item.at("truth_angles").at(i).get<int>() : 90)
                             : (item.contains("angles") ? item.at("angles").at(i).get<int>() : 90);
      const float theta = angle * .01745329252f;
      const float ox = d * (std::cos(theta) * dx + std::sin(theta) * dy);
      const float oy = d * (std::cos(theta) * dy - std::sin(theta) * dx);
      if (useVps && !type) {
        if (!caption.empty()) caption += "  ";
        caption += std::to_string(angle) + " deg";
        for (const auto &pair : pairs) {
          if (pair.at(0) != i) continue;
          const int gt = item.at("truth_angles").at(pair.at(1).get<int>()).get<int>();
          if (std::abs(angle - gt) > 10) {
            caption += " / GT " + std::to_string(gt);
            wrong = true;
          }
        }
      }
      draw->PushClipRect(start, end, true);
      draw->AddLine(a, b, IM_COL32(0, 0, 0, 180), 5);
      draw->AddLine(a, b, color, 3);
      for (auto point : {a, b}) {
        draw->AddLine(point, {point.x + ox, point.y + oy}, color, 3);
        draw->AddCircleFilled(point, 4, color);
      }
      if (!caption.empty()) {
        const auto size = ImGui::CalcTextSize(caption.c_str());
        if (size.x + 10 < side && size.y + 6 < side) {
          const float x = std::clamp((a.x + b.x - size.x) / 2 + ox, start.x, end.x - size.x - 10);
          const float y = std::clamp((a.y + b.y - size.y) / 2 + oy, start.y, end.y - size.y - 6);
          draw->AddRectFilled({x, y}, {x + size.x + 10, y + size.y + 6}, IM_COL32(9, 18, 27, 240), 3);
          draw->AddText({x + 5, y + 3}, wrong ? rose : gray, caption.c_str());
        }
      }
      draw->PopClipRect();
    }
  }
}

std::optional<AvmTimelinePick> AvmScanPopup(const fs::path &home, const fs::path &scans, const Json& report, bool busy)
{
  static std::array<int,3> range{};
  static fs::path previous;
  const int count = report.at("frame_count").get<int>();
  if (previous != scans) {
    previous = scans;
    avmScan.job.Cancel();
    avmScan.report = nullptr;
    avmScan.scanned = false;
    avmScan.error.clear();
    range = {1,count,std::max(1,(count+119)/120)};
  }
  avmScan.Latest(scans);
  static bool expanded = false;
  SameLineIfFits("Sequence scan…");
  if (ImGui::Button("Sequence scan…"))
    expanded = !expanded;
  if (!expanded) return {};
  ImGui::PushID("Camera alignment sequence");
  ImGui::SeparatorText("Camera alignment sequence");
  std::optional<AvmTimelinePick> pick;
  try {
    if (avmScan.job.Active()) {
      const auto progress = avmScan.job.SurroundProgress();
      avmScan.Start("",progress.empty() ? "Preparing sequence…" : progress.c_str());
    } else {
      const bool valid = range[0] >= 1 && range[1] >= range[0] && range[1] <= count && range[2] >= 1;
      const int frames = valid ? (range[1]-range[0])/range[2]+1 : 0;
      constexpr const char* kFields[]{"First","Last","Step"};
      ImGui::BeginDisabled(busy);
      for (int i = 0; i < int(range.size()); ++i) {
        if (i) SameLineIfFits("000000 Step");
        ImGui::SetNextItemWidth(72.f);
        ImGui::InputInt(kFields[i],&range[i],0,0);
      }
      SameLineIfFits("Scan");
      ImGui::BeginDisabled(!valid || frames > 4096);
      const bool run = ImGui::Button("Scan");
      ImGui::EndDisabled();
      ImGui::EndDisabled();
      if (run) {
        avmScan.error.clear();
        avmScan.job.StartParkingAvmScan(home,fs::u8path(report.at("source").get<std::string>()),scans,
                                      {range[0]-1,range[1]-1,range[2]},report.at("input_digest").get<std::string>());
      }
      if (!valid) ImGui::TextDisabled("Use a valid frame range and a step of at least 1.");
      else if (frames > 4096) ImGui::TextDisabled("Increase the step to scan at most 4,096 samples.");
    }
    if (!avmScan.error.empty()) ImGui::TextWrapped("%s",avmScan.error.c_str());
    if (!avmScan.report.is_null() && avmScan.report.at("source") == report.at("source") &&
        avmScan.report.at("input_digest") == report.at("input_digest")) {
      ImGui::Separator();
      pick = DrawAvmTimeline(avmScan.report,avmScan.index,busy);
      if (pick) expanded = false;
    }
  } catch (const std::exception& error) {
    ImGui::TextWrapped("%s",error.what());
  }
  ImGui::PopID();
  return pick;
}

void RegisteredAvmPopup(const fs::path& runs, const Json& recording, bool busy)
{
  static fs::path previous;
  static int first = 1, last = 1, votes = 2;
  static float center{}, halfWidth = .8f;
  static bool currentElevation = true;
  static std::array<float,2> heights{.2f,1.65f};
  const int count = recording.at("frame_count").get<int>();
  if (previous != runs) {
    previous = runs;
    first = 1;
    last = count;
    votes = std::min(count,2);
    registeredAvm.job.Cancel();
    registeredAvm.report = nullptr;
    registeredAvm.scanned = false;
    registeredAvm.error.clear();
  }
  registeredAvm.Latest(runs);
  static bool expanded = false;
  SameLineIfFits("Map from poses");
  if (ImGui::Button("Map from poses")) expanded = !expanded;
  if (!expanded) return;
  ImGui::PushID("Registered LiDAR map");
  ImGui::SeparatorText("Registered LiDAR map");
  try {
    if (registeredAvm.job.Active()) {
      const auto progress = registeredAvm.job.SurroundProgress();
      registeredAvm.Start("",progress.empty() ? "Preparing LiDAR frames…" : progress.c_str());
    } else {
      ImGui::BeginDisabled(busy);
      ImGui::SetNextItemWidth(65.f);
      ImGui::InputInt("First",&first,0,0);
      SameLineIfFits("0000 Last");
      ImGui::SetNextItemWidth(65.f);
      ImGui::InputInt("Last",&last,0,0);
      SameLineIfFits("00 Obstacle observations");
      ImGui::SetNextItemWidth(54.f);
      ImGui::InputInt("Obstacle observations",&votes,0,0);
      ImGui::Checkbox("Use current frame elevation",&currentElevation);
      if (!currentElevation) {
        SameLineIfFits("000 Elevation center (m)");
        ImGui::SetNextItemWidth(77.f);
        ImGui::InputFloat("Center from first floor (m)",&center,0.f,0.f,"%.2f");
      }
      ImGui::SetNextItemWidth(77.f);
      ImGui::DragFloat("Elevation +/- m",&halfWidth,.05f,.1f,5.f,"%.2f",ImGuiSliderFlags_AlwaysClamp);
      SameLineIfFits("000 000 Obstacle height (m)");
      ImGui::SetNextItemWidth(std::min(190.f,ImGui::GetContentRegionAvail().x*.56f));
      ImGui::DragFloatRange2("Obstacle height (m)",&heights[0],&heights[1],.01f,0.f,4.f,"%.2f","%.2f",
                             ImGuiSliderFlags_AlwaysClamp);
      const bool valid = first > 0 && last >= first && last <= count && votes > 0 && votes <= last-first+1;
      ImGui::BeginDisabled(!valid);
      const bool run = ImGui::Button("Build map");
      ImGui::EndDisabled();
      ImGui::EndDisabled();
      if (run) {
        registeredAvm.error.clear();
        registeredAvm.job.StartParkOccRegisteredMap(fs::u8path(recording.at("source").get<std::string>()),runs,
              {first-1,last-1,recording.at("frame").get<int>()},
              currentElevation ? std::nullopt : std::optional<float>{center},halfWidth,heights,votes);
      }
      if (!valid) ImGui::TextDisabled("Check the frame range and obstacle observation count.");
    }
    if (!registeredAvm.error.empty()) ImGui::TextWrapped("%s",registeredAvm.error.c_str());
    const auto& map = registeredAvm.report;
    if (!map.is_null() && map.at("source") == recording.at("source") &&
        map.at("input_digest") == recording.at("input_digest")) {
      ImGui::Separator();
      DrawRegisteredParkOccMap(map,registeredAvm.result);
    }
  } catch (const std::exception& error) {
    ImGui::TextWrapped("%s",error.what());
  }
  ImGui::PopID();
}

void ParkOccOccupancyPopup(const fs::path& home, const Json& recording, bool busy)
{
  static std::array<float, 2> heights{.2f,1.65f};
  const auto& source = recording.at("source");
  const auto& digest = recording.at("input_digest");
  const int frame = recording.at("frame").get<int>();
  const auto& result = occupancy.report;
  const bool matched = !result.is_null() && result.at("frame") == frame && result.at("source") == source &&
                       result.at("input_digest") == digest;
  const bool hasAdjacent = matched && result.contains("accumulation");
  const auto start = [&](bool adjacent) {
    occupancy.error.clear();
    try {
      occupancy.job.StartParkOccOccupancy(home, fs::u8path(source.get<std::string>()), frame,
                                         digest.get<std::string>(), heights, adjacent);
    } catch (const std::exception& problem) {
      occupancy.error = problem.what();
    }
  };
  static bool expanded = false;
  SameLineIfFits("Occupancy labels");
  ImGui::BeginDisabled(busy);
  if (ImGui::Button("Occupancy labels")) {
    expanded = !expanded;
    if (!matched && !occupancy.job.Active()) start(false);
  }
  ImGui::EndDisabled();
  if (!expanded) return;
  ImGui::PushID("ParkOcc labels and LiDAR");
  ImGui::SeparatorText("ParkOcc labels and LiDAR");
  ImGui::Text("ParkOcc · Scene 25 · Scan %d", recording.at("geometry").at("recorded_frame").get<int>());
  if (occupancy.job.Active()) {
    occupancy.Start("", "Loading occupancy labels and comparing LiDAR…");
  } else {
    ImGui::SetNextItemWidth(165.f);
    ImGui::DragFloatRange2("Height above floor (m)", &heights[0], &heights[1], .01f, 0.f, 4.f, "%.2f", "%.2f",
                           ImGuiSliderFlags_AlwaysClamp);
    SameLineIfFits("Compare");
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Compare")) start(hasAdjacent);
    if (!hasAdjacent) {
      SameLineIfFits("Add adjacent scans");
      if (ImGui::Button("Add adjacent scans")) start(true);
    }
    ImGui::EndDisabled();
  }
  if (!occupancy.error.empty()) ImGui::TextWrapped("%s", occupancy.error.c_str());
  if (matched) {
    try {
      DrawParkOccOccupancy(result, occupancy.result);
    } catch (const std::exception& problem) {
      ImGui::TextWrapped("%s", problem.what());
    }
  }
  ImGui::PopID();
}

void ParkOccCameraPopup(const fs::path& home, const Json& recording, bool busy)
{
  const auto& source = recording.at("source");
  const auto& digest = recording.at("input_digest");
  const int frame = recording.at("frame").get<int>();
  const auto& result = cameraProjection.report;
  const bool matched = !result.is_null() && result.at("frame") == frame && result.at("source") == source &&
                       result.at("input_digest") == digest;
  const auto start = [&] {
    cameraProjection.error.clear();
    try {
      cameraProjection.job.StartParkOccCameraProjection(home, fs::u8path(source.get<std::string>()), frame,
                                                        digest.get<std::string>());
    } catch (const std::exception& problem) { cameraProjection.error = problem.what(); }
  };
  static bool expanded = false;
  SameLineIfFits("Camera projection");
  ImGui::BeginDisabled(busy);
  if (ImGui::Button("Camera projection")) {
    expanded = !expanded;
    if (!matched && !cameraProjection.job.Active()) start();
  }
  ImGui::EndDisabled();
  if (!expanded) return;
  ImGui::PushID("ParkOcc camera and LiDAR");
  ImGui::SeparatorText("ParkOcc camera and LiDAR");
  ImGui::Text("ParkOcc · Scene 25 · Scan %d", recording.at("geometry").at("recorded_frame").get<int>());
  if (cameraProjection.job.Active()) {
    cameraProjection.Start("", "Preparing camera masks and projecting LiDAR…");
  } else if (!matched && ImGui::Button("Calculate projection")) start();
  if (!cameraProjection.error.empty()) ImGui::TextWrapped("%s", cameraProjection.error.c_str());
  if (matched) {
    try { DrawParkOccCameraProjection(result, cameraProjection.result); }
    catch (const std::exception& problem) { ImGui::TextWrapped("%s", problem.what()); }
    DrawParkOccLabelExport(home, recording);
    if (result.value("label_previews", false)) DrawParkOccLabelPreview(cameraProjection.result);
  }
  ImGui::PopID();
}

void AvmAlignment(const fs::path &home)
{
  static fs::path previous;
  static fs::path scanRecording;
  static std::optional<AvmTimelinePick> requested;
  static int frame = 1;
  avm.Latest(home);
  const auto start = [&](const fs::path& source = {}, int index = 0) {
    avm.error.clear();
    try { avm.job.StartParkingAvm(home, source, index); }
    catch (const std::exception& error) { avm.error = error.what(); }
  };
  if (auto result = avmPicker.Poll()) {
    if (!result->error.empty()) avm.error = result->error;
    else if (!result->path.empty()) start(result->path);
  }
  if (avm.job.Active()) {
    const auto progress = avm.job.SurroundProgress();
    avm.Start("", progress.empty() ? "Preparing camera overlaps…" : progress.c_str());
  } else {
    ImGui::BeginDisabled(avmPicker.Active());
    if (ImGui::Button("Example · four fisheyes")) start();
    SameLineIfFits("ParkOcc sample");
    if (ImGui::Button("ParkOcc sample")) {
      avm.error.clear();
      try { avm.job.StartParkOccAvm(home); }
      catch (const std::exception& error) { avm.error = error.what(); }
    }
    ImGui::SetItemTooltip("32 ParkOcc camera groups with original calibration and LiDAR.");
    SameLineIfFits("Open surround.json…");
    if (ImGui::Button("Open surround.json…")) avmPicker.OpenFile(home);
    ImGui::EndDisabled();
  }
  if (!avm.error.empty()) ImGui::TextWrapped("%s", avm.error.c_str());
  if (avm.report.is_null()) return;
  const auto& report = avm.report;
  const int count = report.at("frame_count").get<int>(), current = report.at("frame").get<int>()+1;
  if (previous != avm.result) {
    previous = avm.result;
    frame = current;
  }
  ImGui::TextWrapped("%s   ·   Frame %d / %d", report.at("recording") == "example" ? "Four-camera example" :
                     Str(report.at("name")), current, count);
  if (report.contains("geometry")) {
    const auto& geometry = report.at("geometry");
    ImGui::TextDisabled("Dataset frame %d   ·   %.0f cm/px   ·   %s at %+.2f m",
                        geometry.at("recorded_frame").get<int>(),100*geometry.at("meters_per_pixel").get<double>(),
                        Str(geometry.at("ground_source")),geometry.at("ground_plane").at(2).get<double>());
  }
  const auto sourceFile = fs::u8path(report.at("source").get<std::string>());
  const auto scanPath = home / "avm-alignment" / "timeline" /
      ContentSha256(Json::array({report.at("source"),report.at("input_digest")}).dump());
  if (scanRecording != scanPath) {
    scanRecording = scanPath;
    requested.reset();
  }
  if (count > 1) {
    ImGui::BeginDisabled(avm.job.Active() || avmPicker.Active());
    ImGui::SetNextItemWidth(180.f);
    ImGui::SliderInt("##Alignment frame", &frame, 1, count, "Frame %d", ImGuiSliderFlags_AlwaysClamp);
    SameLineIfFits("Analyze frame");
    if (ImGui::Button("Analyze frame")) {
      requested.reset();
      start(sourceFile, frame-1);
    }
    ImGui::EndDisabled();
    if (auto pick = AvmScanPopup(home,scanPath,report,avm.job.Active() || avmPicker.Active())) {
      requested = std::move(pick);
      if (requested->frame != current-1 || requested->digest != report.value("frame_source_sha256",std::string{}) ||
          (requested->groundOnly && !report.at("pairs").at(requested->pair).contains("ground")))
        start(sourceFile,requested->frame);
    }
    if (report.contains("geometry")) {
      RegisteredAvmPopup(home / "avm-alignment" / "registered" / scanPath.filename(),report,
                         avm.job.Active() || avmPicker.Active());
      ParkOccOccupancyPopup(home, report, avm.job.Active() || avmPicker.Active());
      ParkOccCameraPopup(home, report, avm.job.Active() || avmPicker.Active());
    }
  }
  int requestedPair = -1;
  std::optional<bool> requestedGroundOnly;
  if (!avm.job.Active() && requested && requested->frame == current-1) {
    requestedPair = requested->pair;
    requestedGroundOnly = requested->groundOnly;
    if (requested->digest != report.value("frame_source_sha256",std::string{}))
      avm.error = "The frame changed after the sequence scan. Run a fresh scan to compare offsets.";
    requested.reset();
  }
  AvmAlignmentView(report, avm.result, home / "avm-alignment" / "measurements", Photo,
                   avm.job.Active() || avmPicker.Active(),
                   [&](int index) { requested.reset(); start(sourceFile, index); }, requestedPair, requestedGroundOnly);
}

Review& ParkingDatasetReview(ParkingRecording recording)
{
  return recording == ParkingRecording::Data1 ? garage1 : garage3;
}

bool LocalParkingImport(const fs::path& home)
{
  auto& sequence = localParking;
  sequence.Latest(home);
  if (auto selected = parkingPicker.Poll()) {
    if (!selected->error.empty())
      sequence.error = selected->error;
    else if (!selected->path.empty())
      sequence.job.StartParkingClip(home, selected->path);
  }
  if (!sequence.error.empty()) ImGui::TextWrapped("%s", sequence.error.c_str());
  if (sequence.job.Active()) {
    sequence.Start("", "Preparing parking recording…");
  } else {
    ImGui::BeginDisabled(parkingPicker.Active());
    if (sequence.Start("Open BEV folder…", ""))
      parkingPicker.OpenDirectory(home);
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("600 × 600 JPG or PNG · 45.24 px/m. Downloads VPS-Net on first use.");
    SameLineIfFits("Input format");
    if (ImGui::Button("Input format"))
      ImGui::OpenPopup("BEV input");
    if (ImGui::BeginPopup("BEV input")) {
      ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + std::min(510.f, ImGui::GetMainViewport()->WorkSize.x - 65));
      ImGui::TextUnformatted("2 to 3,000 JPG or PNG files. Vehicle centered facing up, 600 × 600 px, 45.24 px/m. "
                             "Use zero-padded filenames for playback at 10 Hz.");
      ImGui::Separator();
      ImGui::TextUnformatted("For recorded timing, add frames.jsonl with one object per frame. "
                             "Only image and timestamp_ns are required.");
      constexpr auto example = R"({"image":"0001.jpg","timestamp_ns":0,"gear":"R","wheel_kmh":[-2,-2,-2,-2],"gyro_z":0.01,"slots":[[50,120,150,120,1]]})";
      ImGui::TextUnformatted(example);
      if (ImGui::Button("Copy example row"))
        ImGui::SetClipboardText(example);
      ImGui::TextUnformatted("Each slot uses two entrance points in pixels followed by 0 for vacant, 1 for occupied or null for unknown. "
                             "For slot shape, append the back corner on the second point's side, then the one on the first point's side. "
                             "Omit slots for unscored frames. An empty list means no entrances.");
      ImGui::PopTextWrapPos();
      ImGui::EndPopup();
    }
  }
  if (sequence.report.is_null()) {
    ImGui::TextWrapped("Choose 2 to 3,000 top-down images, 600 × 600 px at 45.24 px/m. "
                       "Center the vehicle facing up. Files play in filename order at 10 Hz.");
    ImGui::TextWrapped("Optional frames.jsonl supplies timestamps, wheel speeds, IMU, gear and labeled entrances.");
    return false;
  }
  const auto& frames = sequence.report.at("frames");
  const auto elapsed = frames.back().at("timestamp_ns").get<long long>() - frames.front().at("timestamp_ns").get<long long>();
  ImGui::Text("%zu frames   ·   %.1f s", frames.size(), 1.e-9 * elapsed);
  if (!ImGui::Button("Open in Scene"))
    return false;
  parkingScene = &sequence;
  return true;
}

void Trajectories(const Json &sample)
{
  const auto area = ImGui::GetContentRegionAvail();
  if (area.x < 48 || area.y < 48)
    return;
  std::array<const Json *, 3> pathsToDraw{&sample.at("reference"), &sample.at("bicycle").at("poses"),
                                          &sample.at("four").at("poses")};
  float left = 0, right = 0, bottom = 0, top = 0;
  for (auto *path : pathsToDraw)
    for (const auto &pose : *path) {
      const auto x = pose.at(0).get<float>(), y = pose.at(1).get<float>();
      left = std::min(left, x);
      right = std::max(right, x);
      top = std::max(top, y);
      bottom = std::min(bottom, y);
    }
  const float scale =
      std::min((area.x - 42) / std::max(1.f, right - left), (area.y - 42) / std::max(1.f, top - bottom));
  const auto start = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##Paths", area);
  auto *draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(start, ImGui::GetItemRectMax(), IM_COL32(14, 24, 35, 255), 6.f);
  const std::array<ImU32, 3> colors{gray, cyan, yellow};
  for (int i = 0; i < 3; ++i) {
    std::vector<ImVec2> points;
    for (const auto &pose : *pathsToDraw[i]) {
      points.emplace_back(start.x + area.x / 2 + (pose.at(0).get<float>() - (left + right) * .5f) * scale,
                          start.y + area.y / 2 - (pose.at(1).get<float>() - (top + bottom) * .5f) * scale);
    }
    if (points.size() < 2)
      continue;
    draw->AddPolyline(points.data(), int(points.size()), colors[i], 0, 4.f - i);
    draw->AddCircleFilled(points.back(), 5 - i, colors[i]);
    if (!i)
      draw->AddCircle(points.front(), 7, gray, 12, 2);
  }
}

std::array<float, 4> dims{2.59f, 1.51f, .30f, 15.f};

void Motion(const fs::path &home)
{
  static int view{};
  ImGui::RadioButton("CAN odometry", &view, 0);
  SameLineIfFits("Parking gaps");
  ImGui::RadioButton("Parking gaps", &view, 1);
  SameLineIfFits("Reverse tracking");
  ImGui::RadioButton("Reverse tracking", &view, 2);
  if (view == 2) {
    static int rig{};
    SameLineIfFits("Six cameras            ");
    ImGui::SetNextItemWidth(161);
    ImGui::BeginDisabled(sixViews.job.Active() || backing.job.Active());
    ImGui::Combo("##ReverseCameraSource", &rig, "Six cameras\0Front camera\0");
    ImGui::EndDisabled();
    auto &selected = rig ? backing : sixViews;
    selected.Latest(home);
    SameLineIfFits("Track 3 drives");
    if (selected.job.Active()) {
      static std::string progress;
      static double updated{};
      if (ImGui::GetTime() >= updated) {
        progress = selected.job.SurroundProgress();
        updated = ImGui::GetTime() + .5;
      }
      selected.Start("", progress.empty() ? "Preparing nuScenes…" : progress.c_str());
    } else {
      if (selected.Start(selected.report.is_null() ? "Track 3 drives" : "Run again", ""))
        selected.job.StartReverseTracking(home, rig == 0);
      if (!selected.report.is_null() && !selected.job.Active()) {
        const char* label = selected.report.contains("maneuvers") ? "Update paths" : "Compare reverse paths";
        SameLineIfFits(label);
        if (ImGui::Button(label))
          selected.job.StartReverseManeuvers(home, rig == 0, selected.result / "report.json", dims[0], dims[3]);
        ImGui::SetItemTooltip("Use saved tracks and current wheelbase and steering ratio. No repeat detector inference.");
        VehicleSettings(true);
      }
    }
    if (!selected.error.empty())
      ImGui::TextWrapped("%s", selected.error.c_str());
    if (selected.report.is_null())
      ImGui::TextWrapped("nuScenes · %s. Compare IDs during recorded reversals. "
                         "Downloads %s of images and annotations plus CAN (781 MB) and YOLOX-s if missing.",
                         rig ? "Front camera" : "Six synchronized views", rig ? "492 MB" : "about 570 MB");
    else
      ReverseView(home / selected.folder, selected.report, selected.index, Photo);
    return;
  }
  if (view == 1) {
    gaps.Latest(home);
    SameLineIfFits("Compare KF and EKF");
    if (gaps.Start(gaps.report.is_null() ? "Compare KF and EKF" : "Run again", "Loading parking tracks…"))
      gaps.job.StartParkingGaps(home);
    if (!gaps.error.empty())
      ImGui::TextWrapped("%s", gaps.error.c_str());
    if (gaps.report.is_null())
      ImGui::TextWrapped("Dragon Lake Parking · 73 MB. Compare track predictions during short gaps using "
                         "recorded vehicle and pedestrian positions. Includes inferred reverse motion.");
    else
      ParkingGapsView(gaps.report);
    return;
  }
  if (!fs::is_regular_file(home / "datasets/nuscenes-mini/raw/v1.0-mini/scene.json")) {
    if (ImGui::Button("Download nuScenes Mini…"))
      OpenNuScenesMiniDownload();
    return;
  }
  if (motion.Start(motion.report.is_null() ? "Compare CAN models" : "Run again", "Comparing wheel odometry…"))
    motion.job.StartMotion(home, dims);
  VehicleSettings();
  if (motion.report.is_null()) {
    ImGui::TextWrapped(
        "nuScenes CAN bus · 781 MB. Compare recorded poses against steering and wheel-speed odometry.");
    return;
  }
  auto &frames = motion.report.at("frames");
  SameLineIfFits("scene-0000      ");
  ImGui::SetNextItemWidth(155);
  if (ImGui::BeginCombo("##Scene", Str(frames.at(motion.index).at("scene")))) {
    for (int i = 0; i < int(frames.size()); ++i)
      if (ImGui::Selectable(Str(frames.at(i).at("scene")), i == motion.index))
        motion.index = i;
    ImGui::EndCombo();
  }
  const auto &s = frames.at(motion.index);
  const auto &geometry = motion.report.at("parameters");
  ImGui::TextWrapped("Recorded (white)   ·   %.1f m over %.1f s   ·   %d poses   ·   %d skipped scenes",
                     s.at("distance").get<double>(), s.at("duration").get<double>(), s.at("samples").get<int>(),
                     int(motion.report.at("skipped").size()));
  ImGui::SetItemTooltip("Run settings: wheelbase %.2f m, track %.2f m, radius %.3f m, ratio %.1f",
                        geometry.at("wheelbase").get<double>(), geometry.at("track").get<double>(),
                        geometry.at("radius").get<double>(), geometry.at("ratio").get<double>());
  for (int i = 0; i < 2; ++i) {
    const auto &model = s.at(i ? "four" : "bicycle");
    ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(i ? yellow : cyan),
                       "%s   ·   RMSE %.2f m   ·   End %.2f m   ·   Heading error %.1f deg",
                       i ? "4-wheel" : "Bicycle", model.at("rmse").get<double>(), model.at("end").get<double>(),
                       model.at("yaw_deg").get<double>());
  }
  Trajectories(s);
}
} // namespace

const std::array<float, 4> &Geometry() { return dims; }

void VehicleSettings(bool path_only)
{
  const char* title = path_only ? "Path settings" : "Vehicle settings";
  SameLineIfFits(title);
  if (ImGui::Button(title))
    ImGui::OpenPopup("Geometry");
  if (ImGui::BeginPopup("Geometry")) {
    ImGui::TextUnformatted("Assumed geometry for the next run");
    ImGui::SliderFloat("Wheelbase (m)", &dims[0], 1, 5);
    ImGui::SliderFloat("Track width (m)", &dims[1], .8f, 3);
    ImGui::SliderFloat("Wheel radius (m)", &dims[2], .15f, .6f);
    ImGui::SliderFloat("Steering ratio", &dims[3], 8, 32);
    if (ImGui::Button("Defaults")) {
      if (path_only) { dims[0] = 2.59f; dims[3] = 15.f; }
      else dims = {2.59f, 1.51f, .30f, 15.f};
    }
    ImGui::EndPopup();
  }
}

void CameraOverlap(const fs::path &home, const fs::path &source, const Json& frames, const OverlapPhoto& photo)
{
  static fs::path previous;
  static std::string source_digest;
  if (previous != source) {
    if (overlap.job.Active()) {
      overlap.job.Cancel();
      ImGui::TextDisabled("Switching recordings…");
      return;
    }
    std::ifstream input(source, std::ios::binary);
    const std::string contents{std::istreambuf_iterator<char>(input), {}};
    if (contents.empty()) throw std::runtime_error("Saved tracking result unavailable");
    source_digest = ContentSha256(contents);
    previous = source;
    overlap.report = nullptr;
    overlap.error.clear();
    overlap.scanned = false;
  }
  overlap.Latest(source.parent_path().parent_path());
  if (overlap.Start(overlap.report.is_null() ? "Compare overlaps" : "Run again", "Comparing camera overlaps…"))
    overlap.job.StartSurroundOverlap(home, source);
  if (!overlap.error.empty()) ImGui::TextWrapped("%s", overlap.error.c_str());
  if (overlap.report.is_null()) {
    ImGui::TextWrapped("Compare simultaneous camera detections and track IDs where views overlap.");
  } else if (overlap.report.at("source_sha256") != source_digest) {
    ImGui::TextWrapped("This tracking result has changed. Run the comparison again.");
  } else {
    OverlapView(overlap.report, frames, overlap.index, photo);
  }
}

void VehicleAxes(const fs::path &home, const fs::path &source, const AxisCamera &photo)
{
  static fs::path previous;
  if (previous != source) {
    if (axes.job.Active()) {
      axes.job.Cancel();
      ImGui::TextDisabled("Switching recordings…");
      return;
    }
    previous = source;
    axes.report = nullptr;
    axes.error.clear();
    axes.scanned = false;
  }
  axes.Latest(source.parent_path().parent_path());
  SameLineIfFits("Fit vehicle axes");
  if (axes.Start(axes.report.is_null() ? "Fit vehicle axes" : "Run again", "Fitting vehicle axes…"))
    axes.job.StartAxes(home, source);
  if (!axes.error.empty())
    ImGui::TextWrapped("%s", axes.error.c_str());
  if (axes.report.is_null())
    ImGui::TextWrapped("Use Fusion KF camera boxes and LiDAR points. Compare OpenCV minimum-area rectangles "
                       "with PythonRobotics L-shape fitting. Original source downloaded on first use.");
  else
    AxesView(axes.report, axes.index, photo);
}

void ProfileButton(const fs::path &home, bool busy)
{
  const bool active = serialCpu.job.Active() || autoCpu.job.Active();
  static bool expanded = false;
  SameLineIfFits("Profile CPU");
  if (ImGui::Button(active ? "Profiling…" : "Profile CPU"))
    expanded = !expanded;
  if (!expanded) return;
  ImGui::PushID("CPU profile");
  ImGui::SeparatorText("CPU profile");
  ImGui::TextWrapped("nuScenes Mini · 30 groups, each with 6 images and one scan. "
                     "YOLOX-s runs without cached detections, followed by LiDAR fusion and a Kalman filter.");
  serialCpu.Latest(home);
  autoCpu.Latest(home);
  if (active) {
    auto &worker = serialCpu.job.Active() ? serialCpu : autoCpu;
    static std::string progress;
    static double refresh{};
    if (ImGui::GetTime() > refresh) {
      refresh = ImGui::GetTime() + .5;
      progress = worker.job.SurroundProgress();
    }
    worker.Start("", progress.empty() ? "Warming up…" : progress.c_str());
  } else {
    ImGui::BeginDisabled(busy);
    if (serialCpu.Start("Run serial", ""))
      serialCpu.job.StartProfile(home, false);
    ImGui::SameLine();
    if (autoCpu.Start("Run auto", ""))
      autoCpu.job.StartProfile(home, true);
    ImGui::EndDisabled();
  }
  for (const auto *r : {&serialCpu, &autoCpu})
    if (!r->error.empty())
      ImGui::TextWrapped("%s", r->error.c_str());
  CompareProfiles(serialCpu.report, autoCpu.report);
  if (ImGui::Button("Close"))
    expanded = false;
  ImGui::PopID();
}

void Poll()
{
  PollAvmGridExport();
  PollParkOccPointExport();
  PollParkOccLabelExport();
  for (auto *panel : {&dmpr, &vps, &avm, &avmScan, &registeredAvm, &occupancy, &cameraProjection, &garage3, &garage1, &localParking, &backing, &sixViews, &gaps, &motion, &road, &ten, &allFrames, &serialCpu, &autoCpu, &axes, &overlap}) {
    try {
      if (const auto file = panel->job.Poll())
        panel->Load(*file);
    } catch (const std::exception &e) {
      panel->error = e.what();
    }
  }
}

ParkingDatasetStatus InspectParkingDataset(const fs::path& home, ParkingRecording recording)
{
  if (home.empty()) return {};
  auto& sequence = ParkingDatasetReview(recording);
  sequence.Latest(home, true);
  ParkingDatasetStatus status;
  status.preparing = sequence.job.Active();
  if (sequence.report.is_null()) return status;
  const auto& frames = sequence.report.at("frames");
  status.frames = frames.size();
  status.seconds = 1.e-9 * (frames.back().at("timestamp_ns").get<long long>() -
                            frames.front().at("timestamp_ns").get<long long>());
  status.preview = sequence.report.value("quick", false) || status.frames < ParkingInfo(recording).frames;
  return status;
}

bool OpenParkingDataset(ParkingRecording recording)
{
  auto& sequence = ParkingDatasetReview(recording);
  if (sequence.report.is_null()) return false;
  parkingScene = &sequence;
  return true;
}

bool DrawParkingDatasetPreparation(const fs::path& home, ParkingRecording recording, bool busy)
{
  auto& sequence = ParkingDatasetReview(recording);
  const auto status = InspectParkingDataset(home, recording);
  if (!sequence.error.empty()) ImGui::TextWrapped("%s", sequence.error.c_str());
  if (status.preparing) {
    const auto progress = sequence.job.SurroundProgress();
    unsigned long long done{}, total{};
    const bool downloading = std::sscanf(progress.c_str(), "download %llu/%llu", &done, &total) == 2;
    const bool processing = !downloading && std::sscanf(progress.c_str(), "%llu/%llu", &done, &total) == 2;
    const bool counted = (downloading || processing) && total > 0;
    char label[96] = "Preparing recording…";
    if (counted && downloading)
      std::snprintf(label, sizeof(label), "Download · %.0f / %.0f MB", done / 1.e6, total / 1.e6);
    else if (counted)
      std::snprintf(label, sizeof(label), "Processing · %llu / %llu frames", done, total);
    else if (progress == "loading model")
      std::snprintf(label, sizeof(label), "Loading parking model…");
    ImGui::ProgressBar(counted ? std::clamp(float(done) / float(total), 0.f, 1.f) : -float(ImGui::GetTime()),
                       {-1.f, 0.f}, label);
    if (ImGui::Button("Cancel preparation")) sequence.job.Cancel();
    return false;
  }

  if (status.frames) {
    ImGui::Text("%zu frames ready · %.1f s", status.frames, status.seconds);
    ImGui::BeginDisabled(busy);
    const bool open = ImGui::Button("Open in Scene");
    ImGui::EndDisabled();
    if (open) return OpenParkingDataset(recording);
  }
  if (status.frames && !status.preview) return false;

  ImGui::BeginDisabled(busy || home.empty());
  const bool quick = !status.frames && ImGui::Button("First 120 frames");
  if (!status.frames) SameLineIfFits("Full recording");
  const bool full = ImGui::Button("Full recording");
  ImGui::EndDisabled();
  if (quick || full) {
    sequence.error.clear();
    try {
      sequence.job.StartParkingSequence(home, quick, recording == ParkingRecording::Data1);
    } catch (const std::exception& problem) {
      sequence.error = problem.what();
    }
  }
  return false;
}

bool DrawLocalParkingImport(const fs::path& home)
{
  if (home.empty()) {
    ImGui::TextDisabled("Choose the Möbius data directory.");
    return false;
  }
  try {
    return LocalParkingImport(home);
  } catch (const std::exception& problem) {
    localParking.error = problem.what();
    return false;
  }
}

const char* ParkingSceneName()
{
  if (parkingScene == &garage1) return "ParkRecon3D · Data 1";
  if (parkingScene == &garage3) return "ParkRecon3D · Data 3";
  return "Parking · Local BEV";
}

void DrawParkingScene(const fs::path &home, bool show_analysis)
{
  if (!parkingScene || parkingScene->report.is_null()) return;
  const auto &sequence = *parkingScene;
  const auto images = (&sequence == &localParking ? sequence.result : home / sequence.folder) / "images";
  SequenceView(images, sequence.report, parkingScene->index, Photo, show_analysis);
}

void DrawTabs(const fs::path &home, const Json &tracking, int &frame, int &camera)
{
  auto page = [&](const char *label, Review &panel, auto draw) {
    if (!ImGui::BeginTabItem(label))
      return;
    try {
      if (home.empty())
        throw std::runtime_error("Choose the Möbius data directory.");
      panel.Latest(home);
      if (!panel.error.empty())
        ImGui::TextWrapped("%s", panel.error.c_str());
      draw();
    } catch (const std::exception &e) {
      panel.error = e.what();
    }
    ImGui::EndTabItem();
  };
  page("Road and obstacles", road, [&] { Road(home, tracking, frame, camera); });
  page("Parking slots", useVps ? vps : dmpr, [&] {
    if (ImGui::RadioButton("Slot detection", !avmMode)) avmMode = false;
    SameLineIfFits("Camera alignment");
    if (ImGui::RadioButton("Camera alignment", avmMode)) avmMode = true;
    if (avmMode) AvmAlignment(home);
    else Slots(home);
  });
  if (ImGui::BeginTabItem("Parking video")) {
    if (ImGui::Button("Browse parking recordings")) OpenDrivingParkingRecordings();
    ImGui::EndTabItem();
  }
  page("Vehicle motion", motion, [&] { Motion(home); });
}

void Cancel()
{
  parkingPicker.Cancel();
  avmPicker.Cancel();
  CancelAvmGridExport();
  CancelParkOccPointExport();
  CancelParkOccLabelExport();
  for (auto *panel : {&dmpr, &vps, &avm, &avmScan, &registeredAvm, &occupancy, &cameraProjection, &garage3, &garage1, &localParking, &backing, &sixViews, &gaps, &motion, &road, &ten, &allFrames, &serialCpu, &autoCpu, &axes, &overlap})
    panel->job.Cancel();
}

void Release()
{
  Cancel();
  ReleaseRegisteredParkOccMap();
  ReleaseParkOccOccupancy();
  ReleaseParkOccCameraProjection();
  ReleaseParkOccLabelPreview();
  textures = {};
  paths = {};
  renderer.reset();
}
} // namespace perception::surround

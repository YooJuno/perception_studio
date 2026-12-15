#include "occupancy_review_ui.hpp"
#include "occupancy_run_ui.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
lidar_viewer::FileDialog picker;
fs::path report_path;
fs::file_time_type modified{};
Json report;
std::size_t selected{};
enum class View { Grid, Camera, Alignment };
View view = View::Grid;
bool show{}, follow = true, dirty{}, was_compact{};
double refreshed{};
ImVec2 previous_size{};
std::string error;
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture preview;

fs::path Asset(const Json& row, const char* key)
{
  const auto relative = fs::u8path(row.at(key).get<std::string>());
  if (relative.empty() || relative.is_absolute()) throw std::runtime_error("Expected a relative review image");
  const auto root = fs::weakly_canonical(report_path.parent_path());
  const auto path = fs::weakly_canonical(root / relative);
  const auto local = path.lexically_relative(root);
  if (local.empty() || *local.begin() == "..") throw std::runtime_error("Review image is outside its folder");
  return path;
}

bool IsCoverage() { return !report.empty() && report.at("type") == "LidarCoverageReview"; }

void ValidateHits(const Json& hits)
{
  const auto number = [](const Json& n) {
    if (!n.is_number_unsigned() || n.get<std::uint64_t>() > 81000000u)
      throw std::runtime_error("Invalid LiDAR coverage count");
    return n.get<std::size_t>();
  };
  std::array<std::size_t, 3> totals{};
  const auto& classes = hits.at("by_class");
  if (!classes.is_array() || classes.size() != 17) throw std::runtime_error("Expected 17 occupied classes");
  for (const auto& row : classes) {
    if (!row.is_array() || row.size() != 3 || number(row[1]) > number(row[2]) || number(row[2]) > number(row[0]))
      throw std::runtime_error("Invalid LiDAR coverage by class");
    for (int i = 0; i < 3; ++i) totals[i] += number(row[i]);
  }
  if (totals[0] != number(hits.at("occupied")) || totals[1] != number(hits.at("current")) ||
      totals[2] != number(hits.at("combined")) || number(hits.at("current_free")) > number(hits.at("combined_free")) ||
      number(hits.at("combined_free")) + totals[0] > number(hits.at("visible")))
    throw std::runtime_error("LiDAR coverage totals disagree");
}

void ValidateAlignment(const Json& row)
{
  const auto& base = row.at("hits");
  const auto& comparison = row.at("alignment");
  const auto& aligned = comparison.at("hits");
  ValidateHits(aligned);
  for (const auto* name : {"visible", "occupied", "current", "current_free"})
    if (base.at(name) != aligned.at(name)) throw std::runtime_error("Track alignment changed the reference frame");
  for (const auto* name : {"resolved", "introduced"})
    if (!comparison.at(name).is_number_unsigned() || comparison.at(name) > base.at("visible"))
      throw std::runtime_error("Invalid track alignment count");
  if (comparison.at("resolved") > base.at("combined_free") || comparison.at("introduced") > aligned.at("combined_free") ||
      base.at("combined_free").get<std::size_t>() + comparison.at("introduced").get<std::size_t>() !=
      aligned.at("combined_free").get<std::size_t>() + comparison.at("resolved").get<std::size_t>())
    throw std::runtime_error("Conflicting track alignment totals");
}

void Reload()
{
  const auto stamp = fs::last_write_time(report_path);
  std::ifstream input(report_path);
  auto loaded = Json::parse(input);
  const bool coverage = loaded.at("type") == "LidarCoverageReview";
  if ((!coverage && loaded.at("type") != "OccupancyReview") || loaded.at("schema_version") != 1 ||
      !loaded.at("frames").is_array() || loaded.at("frames").empty() ||
      loaded.at("frames").size() != loaded.at("samples").get<std::size_t>() ||
      loaded.at("samples").get<std::size_t>() > loaded.at("expected_samples").get<std::size_t>())
    throw std::runtime_error("Choose an exported Occupancy review with completed frames");
  const auto validColor = [](const Json& rgb) {
    return rgb.is_array() && rgb.size() == 3 && std::all_of(rgb.begin(), rgb.end(), [](const Json& value) {
      return value.is_number_unsigned() && value <= 255;
    });
  };
  const auto validScores = [](const Json& entry) {
    return entry.at("miou").is_number() && entry.at("miou") >= 0 && entry.at("miou") <= 1 &&
           entry.at("class_iou").is_object();
  };
  if (!loaded.at("model").is_string() || !loaded.at("status").is_string() ||
      !loaded.at("expected_samples").is_number_unsigned() || !loaded.at("samples").is_number_unsigned() ||
      !loaded.at("complete_split").is_boolean() || !loaded.at("classes").is_array() || loaded.at("classes").size() != 18)
    throw std::runtime_error("Invalid Occupancy review metadata");
  for (const auto& c : loaded.at("classes"))
    if (!c.at("name").is_string() || !validColor(c.at("color_rgb")))
      throw std::runtime_error("Invalid Occupancy class legend");
  constexpr std::array keys{"correct", "extra", "missed", "wrong_class"};
  if (coverage) {
    ValidateHits(loaded.at("hits"));
    if (loaded.at("expected_samples") != 81 || loaded.at("window") != 5)
      throw std::runtime_error("Unexpected LiDAR coverage format");
  } else {
    if (!validScores(loaded)) throw std::runtime_error("Invalid Occupancy scores");
    for (const auto* key : keys)
      if (!validColor(loaded.at("error_colors").at(key))) throw std::runtime_error("Invalid error legend");
  }
  std::array<std::array<std::size_t, 3>, 17> totals{};
  std::size_t visible{}, current_free{}, combined_free{}, history{};
  const bool has_alignment = coverage && loaded.contains("alignment");
  std::size_t resolved{}, introduced{}, aligned_total{};
  std::set<std::string> tokens;
  std::string scene;
  for (const auto& row : loaded.at("frames")) {
    if (!row.at("scene").is_string() || !tokens.insert(row.at("sample_token").get<std::string>()).second)
      throw std::runtime_error("Invalid or duplicate Occupancy frame");
    if (coverage) {
      const auto& hits = row.at("hits");
      ValidateHits(hits);
      if (has_alignment) {
        ValidateAlignment(row);
        const auto& comparison = row.at("alignment");
        const auto& crop = comparison.at("crop");
        if (!crop.is_null() && (!crop.is_array() || crop.size() != 3 || crop[2] != 40 ||
            !crop[0].is_number_unsigned() || !crop[1].is_number_unsigned() || crop[0] > 160 || crop[1] > 160))
          throw std::runtime_error("Invalid track alignment detail");
        resolved += comparison.at("resolved").get<std::size_t>();
        introduced += comparison.at("introduced").get<std::size_t>();
        aligned_total += comparison.at("hits").at("combined").get<std::size_t>();
        Asset(row, "detail");
      }
      if (scene != row.at("scene")) { scene = row.at("scene").get<std::string>(); history = 0; }
      history = std::min(history + 1, std::size_t{5});
      if (!row.at("history").is_number_unsigned() || row.at("history") != history)
        throw std::runtime_error("Invalid LiDAR history");
      visible += hits.at("visible").get<std::size_t>();
      current_free += hits.at("current_free").get<std::size_t>();
      combined_free += hits.at("combined_free").get<std::size_t>();
      for (std::size_t i = 0; i < totals.size(); ++i)
        for (int j = 0; j < 3; ++j) totals[i][j] += hits.at("by_class")[i][j].get<std::size_t>();
    } else {
      if (!validScores(row)) throw std::runtime_error("Invalid Occupancy frame score");
      for (const auto* key : keys)
        if (!row.at("errors").at(key).is_number_unsigned()) throw std::runtime_error("Invalid error count");
    }
    Asset(row, "comparison");
    Asset(row, "cameras");
  }
  if (coverage) {
    const auto& hits = loaded.at("hits");
    if (hits.at("by_class") != Json(totals) || hits.at("visible") != visible ||
        hits.at("current_free") != current_free || hits.at("combined_free") != combined_free)
      throw std::runtime_error("LiDAR report totals disagree with the selected frames");
  }
  if (has_alignment) {
    ValidateAlignment(loaded);
    const auto& comparison = loaded.at("alignment");
    const bool detected = comparison.at("source") == "Studio detected tracks";
    if (detected) {
      const auto& detector = comparison.at("detector");
      if (!detector.at("model").is_string() || !detector.at("score").is_number() ||
          detector.at("score") < 0 || detector.at("score") > 1)
        throw std::runtime_error("Invalid detector settings");
    }
    if ((!detected && comparison.at("source") != "nuScenes reference boxes") || comparison.at("resolved") != resolved ||
        comparison.at("introduced") != introduced || comparison.at("hits").at("combined") != aligned_total)
      throw std::runtime_error("Invalid reference alignment comparison");
  }
  const auto old_count = report.empty() ? 0u : report.at("frames").size();
  if (follow && loaded.at("frames").size() > old_count) selected = loaded.at("frames").size() - 1;
  selected = std::min(selected, loaded.at("frames").size() - 1);
  dirty |= report.empty() || old_count != loaded.at("frames").size();
  report = std::move(loaded);
  modified = stamp;
}

void Upload()
{
  const auto path = Asset(report.at("frames").at(selected), view == View::Camera ? "cameras" : view == View::Alignment ? "detail" : "comparison");
  std::ifstream input(path, std::ios::binary);
  const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
  const auto image = cv::imdecode(bytes, cv::IMREAD_COLOR);
  if (image.empty()) throw std::runtime_error("Cannot read the selected Occupancy review image");
  cv::Mat rgba;
  cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  preview = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void CoverageNumbers(const Json& metrics, const char* scope)
{
  const auto count = metrics.at("occupied").get<double>();
  if (!count) { ImGui::TextDisabled("No occupied reference voxels"); return; }
  ImGui::TextWrapped("%s   ·   Coverage   %.1f%% vs %.1f%%     ·     Free voxels hit   %zu vs %zu", scope,
      metrics.at("current").get<double>() * 100 / count, metrics.at("combined").get<double>() * 100 / count,
      metrics.at("current_free").get<std::size_t>(), metrics.at("combined_free").get<std::size_t>());
  ImGui::SetItemTooltip("Current scan vs up to five keyframes, compensated for ego motion. Unknown voxels excluded.");
}

void CoverageScores()
{
  ImGui::TextWrapped("Share of camera-visible occupied voxels hit by LiDAR. Moving objects can leave old returns behind.");
  const auto& frame = report.at("frames").at(selected);
  if (!ImGui::BeginTable("##CoverageClasses", 3, ImGuiTableFlags_RowBg)) return;
  ImGui::TableSetupColumn("Occ3D class");
  ImGui::TableSetupColumn("Selected · 1 vs up to 5");
  ImGui::TableSetupColumn("All frames · 1 vs up to 5");
  ImGui::TableHeadersRow();
  for (int i = 0; i < 17; ++i) {
    const auto& c = report.at("classes").at(i);
    const auto& rgb = c.at("color_rgb");
    const auto& name = c.at("name").get_ref<const std::string&>();
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::ColorButton(("##" + name).c_str(), {rgb[0].get<float>() / 255.f, rgb[1].get<float>() / 255.f,
                       rgb[2].get<float>() / 255.f, 1.f}, ImGuiColorEditFlags_NoTooltip, {12.f, 12.f});
    ImGui::SameLine();
    ImGui::TextUnformatted(name.c_str());
    for (const auto* hits : std::array<const Json*, 2>{&frame.at("hits"), &report.at("hits")}) {
      const auto& h = hits->at("by_class").at(i);
      ImGui::TableNextColumn();
      if (const double total = h.at(0).get<double>())
        ImGui::Text("%.1f%% vs %.1f%%", h.at(1).get<double>() * 100 / total, h.at(2).get<double>() * 100 / total);
      else ImGui::TextDisabled("-");
    }
  }
  ImGui::EndTable();
}

void Scores()
{
  const auto& row = report.at("frames").at(selected);
  ImGui::TextWrapped("IoU uses full camera-visible 3D voxels; free space excluded from mIoU.");
  if (!ImGui::BeginTable("##OccupancyClasses", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH)) return;
  ImGui::TableSetupColumn("Class"); ImGui::TableSetupColumn("Selected frame"); ImGui::TableSetupColumn("Evaluated frames");
  ImGui::TableHeadersRow();
  for (const auto& category : report.at("classes")) {
    const auto name = category.at("name").get<std::string>();
    if (name == "free") continue;
    ImGui::TableNextRow(); ImGui::TableNextColumn();
    const auto& rgb = category.at("color_rgb");
    ImGui::ColorButton(("##" + name).c_str(), {rgb[0].get<float>() / 255.f, rgb[1].get<float>() / 255.f,
                         rgb[2].get<float>() / 255.f, 1.f}, ImGuiColorEditFlags_NoTooltip, {12.f, 12.f});
    ImGui::SameLine(); ImGui::TextUnformatted(name.c_str());
    for (const auto* values : std::array<const Json*, 2>{&row.at("class_iou"), &report.at("class_iou")}) {
      ImGui::TableNextColumn();
      if (values->contains(name) && values->at(name).is_number()) ImGui::Text("%.1f%%", values->at(name).get<double>() * 100.);
      else ImGui::TextDisabled("No observed union");
    }
  }
  ImGui::EndTable();
}

void AlignmentSummary()
{
  const auto& alignment = report.at("alignment");
  if (alignment.at("source") == "Studio detected tracks") {
    const auto& detector = alignment.at("detector");
    ImGui::TextWrapped("Detected tracks   ·   %s   ·   Score %.2f   ·   Measured boxes only",
        detector.at("model").get_ref<const std::string&>().c_str(), detector.at("score").get<double>());
  } else ImGui::TextWrapped("Offline comparison using nuScenes reference boxes for vehicles and pedestrians.");
  const auto jump = [](bool new_only) {
    const auto& rows = report.at("frames");
    const auto changed = [new_only](const Json& r) {
      const auto& a = r.at("alignment");
      return (new_only ? 0 : a.at("resolved").get<std::size_t>()) + a.at("introduced").get<std::size_t>();
    };
    const auto best = std::max_element(rows.begin(), rows.end(), [&](const auto& a, const auto& b) {
      return changed(a) < changed(b);
    });
    selected = std::distance(rows.begin(), best);
    follow = false;
    dirty = true;
  };
  if (ImGui::Button("Largest change")) jump(false);
  if (alignment.at("introduced") != 0) {
    SameLineIfFits("Most new conflicts");
    if (ImGui::Button("Most new conflicts")) jump(true);
  }
  SameLineIfFits("Orange = free-space conflict");
  ImGui::TextColored({1.f,.50f,.37f,1.f}, "Orange = free-space conflict");
  const auto& row = report.at("frames").at(selected);
  const auto scores = [](const Json& data, const char* scope) {
    const auto& before = data.at("hits");
    const auto& after = data.at("alignment").at("hits");
    ImGui::TextWrapped("%s   ·   Conflicts   %zu vs %zu   ·   Resolved %zu   ·   New %zu   ·   Occupied hits   %zu vs %zu", scope,
        before.at("combined_free").get<std::size_t>(), after.at("combined_free").get<std::size_t>(),
        data.at("alignment").at("resolved").get<std::size_t>(), data.at("alignment").at("introduced").get<std::size_t>(),
        before.at("combined").get<std::size_t>(), after.at("combined").get<std::size_t>());
  };
  scores(report, "All frames");
  scores(row, "Selected frame");
  const auto& crop = row.at("alignment").at("crop");
  if (crop.is_null()) ImGui::TextDisabled("Full frame   ·   No change in visible voxels");
  else ImGui::TextWrapped("16 m detail   ·   Center in ego frame   X %.1f m   Y %.1f m   ·   Counts use full frames",
                          .4 * (crop[0].get<int>() + 20) - 40., .4 * (crop[1].get<int>() + 20) - 40.);
}

void Images(View next)
{
  if (view != next) { view = next; dirty = true; }
  if (IsCoverage()) {
    if (view == View::Alignment) AlignmentSummary();
    else if (view == View::Camera) ImGui::TextDisabled("Current scan   ·   Near (orange) to far (blue)   ·   Camera capture times compensated");
    else {
      const auto& row = report.at("frames").at(selected);
      ImGui::TextColored({.36f,.80f,.91f,1.f}, "Current");
      SameLineIfFits("Added");
      ImGui::TextColored({.48f,.86f,.61f,1.f}, "Added");
      SameLineIfFits("Free-space conflict");
      ImGui::TextColored({1.f,.50f,.37f,1.f}, "Free-space conflict");
      SameLineIfFits("5 scans");
      const auto history = row.at("history").get<std::size_t>();
      ImGui::TextDisabled("%zu scan%s", history, history == 1 ? "" : "s");
      CoverageNumbers(report.at("hits"), "All frames");
      CoverageNumbers(row.at("hits"), "Selected frame");
    }
  } else if (view == View::Grid) {
    const auto& row = report.at("frames").at(selected);
    for (const auto* key : {"correct", "extra", "missed", "wrong_class"}) {
      if (std::string(key) != "correct") ImGui::SameLine();
      const auto& rgb = report.at("error_colors").at(key);
      ImGui::TextColored({rgb[0].get<float>() / 255.f, rgb[1].get<float>() / 255.f, rgb[2].get<float>() / 255.f, 1.f},
                         "%s %zu", std::string(key) == "wrong_class" ? "wrong class" : key,
                         row.at("errors").at(key).get<std::size_t>());
    }
  }
  if (dirty) {
    dirty = false; preview = {};
    try { Upload(); } catch (const std::exception& problem) { error = problem.what(); }
  }
  if (preview.handle) {
    const auto available = ImGui::GetContentRegionAvail();
    const auto scale = std::min(available.x / preview.width, std::max(0.f, available.y) / preview.height);
    if (scale > 0.f) {
      ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (available.x - preview.width * scale) * .5f);
      ImGui::Image(ImTextureID(preview.handle), {preview.width * scale, preview.height * scale});
    }
  }
}
}

void OpenOccupancyReview(const fs::path& path)
{
  const auto next = fs::is_directory(path) ? path / "review.json" : path;
  const auto previous = report_path;
  auto old_report = std::move(report);
  const auto index = selected;
  const bool was_following = follow;
  report_path = next;
  selected = 0;
  follow = true;
  try { Reload(); }
  catch (...) {
    report_path = previous;
    report = std::move(old_report);
    selected = index;
    follow = was_following;
    throw;
  }
  HideOccupancySetup();
  show = true;
  view = View::Grid;
  dirty = true;
  error.clear();
}

void DrawOccupancyReviewMenu(bool busy)
{
  if (ImGui::MenuItem("Occupancy review…", nullptr, false, !busy)) show = true;
}

void OpenOccupancySetup()
{
  SetupOccupancyRun();
  show = true;
}

void DrawOccupancyReview(const fs::path& datasets)
{
  const bool was_busy = OccupancyRunBusy();
  try {
    if (const auto output = PollOccupancyRun()) {
      const bool visible = show;
      OpenOccupancyReview(*output);
      show = visible;
    }
  } catch (const std::exception& problem) { error = problem.what(); }
  if (const auto result = picker.Poll()) {
    try {
      if (!result->error.empty()) throw std::runtime_error(result->error);
      if (!result->path.empty()) OpenOccupancyReview(result->path);
    } catch (const std::exception& problem) { error = problem.what(); }
  }
  if (!show) return;
  const auto* viewport = ImGui::GetMainViewport();
  const auto size = viewport->WorkSize;
  const bool compact = OccupancySetupVisible() || report.empty();
  const bool resized = size.x != previous_size.x || size.y != previous_size.y || compact != was_compact;
  was_compact = compact;
  const ImVec2 limit{std::max(1.f, size.x - 24.f), std::max(1.f, size.y - 24.f)};
  const float narrow = std::min(525.f, limit.x);
  ImGui::SetNextWindowSizeConstraints({compact ? narrow : 0.f, 0.f}, limit);
  ImGui::SetNextWindowPos(viewport->GetWorkCenter(), resized ? ImGuiCond_Always : ImGuiCond_FirstUseEver, {.5f, .5f});
  if (compact) ImGui::SetNextWindowSize({narrow, 0.f}, ImGuiCond_Always);
  else ImGui::SetNextWindowSize({std::min(1240.f, limit.x), std::min(760.f, limit.y)},
                                resized ? ImGuiCond_Always : ImGuiCond_FirstUseEver);
  previous_size = size;
  if (ImGui::Begin("Occupancy review", &show)) {
    const auto open_folder = [] {
      if (OccupancyRunBusy() || picker.Active() || !ImGui::Button("Open review folder")) return;
      try { picker.OpenDirectory(report_path.empty() ? fs::current_path() : report_path.parent_path()); }
      catch (const std::exception& problem) { error = problem.what(); }
    };
    if (!compact) open_folder();
    try {
      if (!picker.Active()) {
        if (!OccupancySetupVisible() && !OccupancyRunBusy()) SameLineIfFits("New evaluation");
        if (auto next = DrawOccupancyRun(datasets, !report.empty())) OpenOccupancyReview(*next);
      }
    } catch (const std::exception& problem) { error = problem.what(); }
    if (compact && !OccupancyRunBusy() && OccupancySetupVisible()) open_folder();
    if (!compact && !report.empty() && !OccupancySetupVisible()) {
      if ((was_busy && !OccupancyRunBusy()) || ImGui::GetTime() - refreshed > (OccupancyRunBusy() ? .5 : 2.)) {
        refreshed = ImGui::GetTime();
        try { if (fs::last_write_time(report_path) != modified) { Reload(); error.clear(); } }
        catch (const std::exception& problem) { error = problem.what(); }
      }
      if (report.at("status") == "running") {
        SameLineIfFits("Follow new frames");
        ImGui::Checkbox("Follow new frames", &follow);
      }
      const auto count = report.at("frames").size();
      const auto& row = report.at("frames").at(selected);
      ImGui::TextWrapped("%s | %s | %zu / %zu frames", report.at("model").get_ref<const std::string&>().c_str(),
                         report.at("status").get_ref<const std::string&>().c_str(), count,
                         report.at("expected_samples").get<std::size_t>());
      if (!IsCoverage()) ImGui::Text("%smIoU: %.2f%% | Selected: %.2f%%", report.at("complete_split").get<bool>() ? "" : "Partial ",
                  report.at("miou").get<double>() * 100., row.at("miou").get<double>() * 100.);
      ImGui::BeginDisabled(selected == 0);
      if (ImGui::Button("Previous")) { --selected; follow = false; dirty = true; }
      ImGui::EndDisabled(); ImGui::SameLine(); ImGui::BeginDisabled(selected + 1 == count);
      if (ImGui::Button("Next")) { ++selected; follow = false; dirty = true; }
      ImGui::EndDisabled(); ImGui::SameLine(); ImGui::TextDisabled("%zu / %zu", selected + 1, count);
      ImGui::SameLine(); ImGui::SetNextItemWidth(-FLT_MIN);
      const auto& chosen = report.at("frames").at(selected);
      const auto label = chosen.at("scene").get<std::string>() + " / " + chosen.at("sample_token").get<std::string>();
      if (ImGui::BeginCombo("##OccupancyFrame", label.c_str())) {
        for (std::size_t i = 0; i < count; ++i) {
          const auto& frame = report.at("frames").at(i);
          const auto name = std::to_string(i + 1) + "  " + frame.at("scene").get<std::string>() + " / " + frame.at("sample_token").get<std::string>();
          if (ImGui::Selectable(name.c_str(), selected == i)) { selected = i; follow = false; dirty = true; }
        }
        ImGui::EndCombo();
      }
      if (ImGui::BeginTabBar("##OccupancyViews")) {
        if (ImGui::BeginTabItem(IsCoverage() ? "LiDAR / labels" : "Prediction / labels")) { Images(View::Grid); ImGui::EndTabItem(); }
        if (ImGui::BeginTabItem(IsCoverage() ? "Camera projection" : "6 input cameras")) { Images(View::Camera); ImGui::EndTabItem(); }
        if (IsCoverage() && report.contains("alignment") && ImGui::BeginTabItem("Object motion")) {
          Images(View::Alignment);
          ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Class scores")) { if (IsCoverage()) CoverageScores(); else Scores(); ImGui::EndTabItem(); }
        ImGui::EndTabBar();
      }
    }
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  }
  ImGui::End();
}

void ReleaseOccupancyReviewImages()
{
  ReleaseOccupancyPicker();
  picker.Cancel(); preview = {}; renderer.reset(); dirty = true;
}
}

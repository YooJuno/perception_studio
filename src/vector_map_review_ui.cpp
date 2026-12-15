#include "vector_map_review_ui.hpp"

#include "camera_lidar_preview.hpp"
#include "fusion_report_job.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr int ThresholdCount = 3;
constexpr char AllScenes[] = "All scenes";
constexpr ImU32 Matched = IM_COL32(111, 220, 201, 255);
constexpr ImU32 Extra = IM_COL32(252, 126, 116, 255);
constexpr ImU32 Missed = IM_COL32(255, 199, 102, 255);

struct FrameCounts {
  int hits{}, extra{}, missed{};
  double F1() const {
    const int total = 2 * hits + extra + missed;
    return total ? 2. * hits / total : 1.;
  }
};

struct Frame {
  std::string scene, token;
  std::int64_t timestamp;
  std::array<FrameCounts, ThresholdCount> counts;
};

struct MapReview {
  Json report;
  std::vector<Frame> frames;
  std::vector<std::size_t> ordered;
  std::size_t frame{};
  fs::path file, predictions, reference;
  std::string scene = AllScenes, error;
  std::array<char, 161> model{'M', 'a', 'p', 'T', 'R'};
  int threshold = 1;
  float minimum_score = .25f;
  bool open{}, worst_first = true;
};

enum class Pick { Report, Predictions, Reference };
MapReview view;
Pick choice;
lidar_viewer::FileDialog picker;
FusionReportJob worker;

void RankFrames()
{
  view.ordered.clear();
  for (std::size_t i = 0; i < view.frames.size(); ++i) {
    if (view.scene == AllScenes || view.frames[i].scene == view.scene) view.ordered.push_back(i);
  }
  if (view.worst_first) {
    std::stable_sort(view.ordered.begin(), view.ordered.end(), [](auto a, auto b) {
      return view.frames[a].counts[view.threshold].F1() < view.frames[b].counts[view.threshold].F1();
    });
  }
  view.frame = 0;
}

void ReadVectors(const Json& vectors, Frame& frame, bool reference)
{
  if (!vectors.is_array() || vectors.size() > 2000) throw std::runtime_error("Invalid map vector count.");
  for (const auto& vector : vectors) {
    const auto& points = vector.at("points");
    const auto& matches = vector.at("matches");
    if (!points.is_array() || points.size() < 2 || points.size() > 2000 ||
        !matches.is_array() || matches.size() != ThresholdCount)
      throw std::runtime_error("Incomplete vector data in the map review.");
    for (const auto& point : points) {
      if (!point.is_array() || point.size() != 2 || !std::all_of(point.begin(), point.end(), [](const auto& coordinate) {
            return coordinate.is_number() && coordinate >= -500 && coordinate <= 500;
          })) throw std::runtime_error("Invalid point coordinates in the map review.");
    }
    if (!reference && (!vector.at("score").is_number() || vector.at("score") < 0 || vector.at("score") > 1))
      throw std::runtime_error("Invalid confidence in the map review.");
    for (int i = 0; i < ThresholdCount; ++i) {
      const bool match = matches.at(i).get<bool>();
      auto& counts = frame.counts[i];
      if (reference) counts.missed += !match;
      else if (match) ++counts.hits;
      else ++counts.extra;
    }
  }
}

void DrawMap(const char* label, const Json& vectors, bool reference, float height)
{
  ImGui::TextUnformatted(label);
  const auto area = ImVec2{std::max(1.f, ImGui::GetContentRegionAvail().x), height};
  const auto origin = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##MapCanvas", area);
  auto* draw = ImGui::GetWindowDrawList();
  const auto maximum = ImGui::GetItemRectMax();
  draw->AddRectFilled(origin, maximum, IM_COL32(13, 21, 30, 255), 8.f);
  const float scale = std::max(0.f, std::min((area.x - 16.f) / 30.f, (area.y - 16.f) / 60.f));
  const ImVec2 center{origin.x + area.x * .5f, origin.y + area.y * .5f};
  const auto at = [&](float x, float y) { return ImVec2{center.x + x * scale, center.y - y * scale}; };
  const auto upper = at(-15, 30), lower = at(15, -30);
  draw->PushClipRect(upper, lower, true);
  constexpr ImU32 grid = IM_COL32(49, 63, 80, 255);
  for (int x = -15; x <= 15; x += 5) draw->AddLine(at(x, -30), at(x, 30), grid);
  for (int y = -30; y <= 30; y += 5) draw->AddLine(at(-15, y), at(15, y), grid);
  for (const auto& vector : vectors) {
    if (!reference && vector.at("score").get<float>() < view.minimum_score) continue;
    const bool match = vector.at("matches").at(view.threshold).get<bool>();
    const auto color = match ? Matched : reference ? Missed : Extra;
    const auto& points = vector.at("points");
    ImVec2 previous = at(points.front()[0].get<float>(), points.front()[1].get<float>());
    for (std::size_t i = 1; i < points.size(); ++i) {
      const auto current = at(points[i][0].get<float>(), points[i][1].get<float>());
      draw->AddLine(previous, current, color, 2.f);
      previous = current;
    }
  }
  draw->AddCircleFilled(center, 3.f, IM_COL32_WHITE);
  draw->PopClipRect();
}

void ValidateScores(const Json& scores)
{
  const auto valid = [](const auto& value) {
    return value.is_null() || (value.is_number() && value >= 0 && value <= 1);
  };
  const auto& classes = scores.at("classes");
  if (!valid(scores.at("map")) || !classes.is_array() || classes.size() != 3)
    throw std::runtime_error("Invalid map evaluation scores.");
  for (const auto& row : classes) {
    const auto& ap = row.at("ap");
    if (!ap.is_array() || ap.size() != ThresholdCount || !std::all_of(ap.begin(), ap.end(), valid))
      throw std::runtime_error("Invalid class AP in the map review.");
  }
}

void DrawScores()
{
  const bool all = view.scene == AllScenes;
  const auto& scores = all ? view.report.at("scores") : view.report.at("scene_scores").at(view.scene);
  const auto& map = scores.at("map");
  if (!map.is_null()) ImGui::Text("Chamfer mAP %.1f%%", 100. * map.get<double>());
  if (ImGui::BeginTable("Map AP", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
    for (const auto* title : {"Class", "0.5 m", "1.0 m", "1.5 m"}) ImGui::TableSetupColumn(title);
    ImGui::TableHeadersRow();
    constexpr const char* labels[]{"Divider", "Crosswalk", "Boundary"};
    for (std::size_t i = 0; i < std::size(labels); ++i) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn(); ImGui::TextUnformatted(labels[i]);
      for (const auto& ap : scores.at("classes").at(i).at("ap")) {
        ImGui::TableNextColumn();
        if (ap.is_null()) ImGui::TextDisabled("—");
        else ImGui::Text("%.1f%%", 100. * ap.get<double>());
      }
    }
    ImGui::EndTable();
  }
}

void DrawComparison(const std::shared_ptr<const PreparedSession>& session)
{
  if (view.ordered.empty()) return;
  const auto index = view.ordered.at(view.frame);
  const auto& frame = view.frames[index];
  const auto& data = view.report.at("frames").at(index);
  const auto& counts = frame.counts[view.threshold];
  if (ImGui::Button("Previous") && view.frame) --view.frame;
  SameLineIfFits("Next");
  if (ImGui::Button("Next") && view.frame + 1 < view.ordered.size()) ++view.frame;
  SameLineIfFits("Frame selection");
  ImGui::SetNextItemWidth(std::min(225.f, ImGui::GetContentRegionAvail().x));
  const auto frame_label = frame.scene + " · " + std::to_string(view.frame + 1) + " / " + std::to_string(view.ordered.size());
  if (ImGui::BeginCombo("##VectorFrame", frame_label.c_str())) {
    for (std::size_t i = 0; i < view.ordered.size(); ++i) {
      const auto& item = view.frames[view.ordered[i]];
      const auto label = item.scene + " · " + std::to_string(i + 1) + "##" + std::to_string(i);
      if (ImGui::Selectable(label.c_str(), view.frame == i)) view.frame = i;
    }
    ImGui::EndCombo();
  }
  if (session) {
    const auto found = std::find_if(session->frames.begin(), session->frames.end(), [&](const auto& candidate) {
      return candidate.token == frame.token && candidate.scene == frame.scene && candidate.timestamp_ns == frame.timestamp;
    });
    if (found != session->frames.end()) {
      SameLineIfFits("Camera + LiDAR");
      if (ImGui::Button("Camera + LiDAR")) {
        try { OpenCameraLidarPreview(session, std::distance(session->frames.begin(), found)); }
        catch (const std::exception& problem) { view.error = problem.what(); }
      }
    }
  }
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(Matched), "%d matched", counts.hits);
  SameLineIfFits("000 extra");
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(Extra), "%d extra", counts.extra);
  SameLineIfFits("000 missed");
  ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(Missed), "%d missed", counts.missed);
  SameLineIfFits("Display score");
  ImGui::SetNextItemWidth(110);
  ImGui::SliderFloat("Display score", &view.minimum_score, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SetItemTooltip("Filters the drawing. AP and counts use all model vectors.");
  const float height = std::max(64.f, ImGui::GetContentRegionAvail().y - ImGui::GetTextLineHeightWithSpacing() - 8.f);
  if (ImGui::BeginTable("Vector comparison", 2, ImGuiTableFlags_SizingStretchSame)) {
    ImGui::TableNextColumn(); ImGui::PushID("Pred"); DrawMap("Prediction", data.at("predictions"), false, height); ImGui::PopID();
    ImGui::TableNextColumn(); ImGui::PushID("GT"); DrawMap("Reference", data.at("reference"), true, height); ImGui::PopID();
    ImGui::EndTable();
  }
}
}

void OpenVectorMapReview(const fs::path& source)
{
  const auto file = fs::is_directory(source) ? source / "report.json" : source;
  if (!fs::is_regular_file(file) || fs::file_size(file) > 256 * 1024 * 1024)
    throw std::runtime_error("Open a saved Vector Map review report.");
  std::ifstream input(file);
  auto report = Json::parse(input);
  const auto& entries = report.at("frames");
  const auto& scope = report.at("scope");
  if (report.at("type") != "VectorMapReview" || report.at("schema_version") != 1 ||
      report.at("thresholds_m") != Json::array({.5, 1., 1.5}) ||
      report.at("limits_xy_m") != Json::array({-15, -30, 15, 30}) ||
      !entries.is_array() || entries.empty() || entries.size() != scope.at("samples").get<std::size_t>())
    throw std::runtime_error("Unsupported Vector Map review.");
  const auto& scenes = scope.at("scenes");
  const auto& scene_scores = report.at("scene_scores");
  if (!report.at("model").is_string() || !scenes.is_object() || !scene_scores.is_object() ||
      scene_scores.size() != scenes.size() || entries.size() > scope.at("reference_samples").get<std::size_t>())
    throw std::runtime_error("Incomplete vector map coverage.");
  ValidateScores(report.at("scores"));
  for (auto it = scenes.begin(); it != scenes.end(); ++it) ValidateScores(scene_scores.at(it.key()));
  std::vector<Frame> frames;
  frames.reserve(entries.size());
  for (const auto& row : entries) {
    Frame frame{row.at("scene").get<std::string>(), row.at("frame").get<std::string>(), row.at("timestamp_ns").get<std::int64_t>(), {}};
    if (!scenes.contains(frame.scene)) throw std::runtime_error("A vector map frame belongs to an unknown scene.");
    ReadVectors(row.at("predictions"), frame, false);
    ReadVectors(row.at("reference"), frame, true);
    frames.push_back(std::move(frame));
  }
  view.report = std::move(report);
  view.frames = std::move(frames);
  view.file = file;
  view.scene = AllScenes;
  view.open = true;
  view.error.clear();
  RankFrames();
}

void DrawVectorMapReviewMenu(bool busy)
{
  if (ImGui::MenuItem("Vector map review…", nullptr, false, !busy)) view.open = true;
}

void DrawVectorMapReview(const std::shared_ptr<const PreparedSession>& session, const fs::path& reports_root)
{
  try {
    if (const auto path = worker.Poll()) OpenVectorMapReview(*path);
    if (const auto item = picker.Poll()) {
      if (!item->error.empty()) view.error = item->error;
      else if (!item->path.empty()) {
        if (choice == Pick::Report) OpenVectorMapReview(item->path);
        else if (choice == Pick::Predictions) view.predictions = item->path;
        else view.reference = item->path;
      }
    }
  } catch (const std::exception& problem) { view.error = problem.what(); }
  if (!view.open) return;
  const auto* viewport = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(viewport->GetWorkCenter(), ImGuiCond_FirstUseEver, {.5f, .5f});
  ImGui::SetNextWindowSize({std::min(1070.f, viewport->WorkSize.x - 24.f), std::min(760.f, viewport->WorkSize.y - 24.f)},
                           ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSizeConstraints({0, 0}, viewport->WorkSize);
  if (ImGui::Begin("Vector map review", &view.open)) {
    const auto pick = [&](const char* label, Pick purpose, const fs::path& current) {
      if (ImGui::Button(label)) {
        try {
          picker.OpenFile(current.empty() ? fs::current_path() : current.parent_path());
          choice = purpose;
        } catch (const std::exception& problem) { view.error = problem.what(); }
      }
      if (!current.empty()) ImGui::SetItemTooltip("%s", current.u8string().c_str());
    };
    try {
      ImGui::BeginDisabled(picker.Active() || worker.Active());
      pick("Open report…", Pick::Report, view.file);
      if (ImGui::BeginItemTooltip()) {
        ImGui::TextUnformatted("Open a saved Vector Map evaluation report.");
        ImGui::EndTooltip();
      }
      ImGui::EndDisabled();
      if (session) {
        SameLineIfFits("Evaluate MapTR output");
        if (ImGui::CollapsingHeader("Evaluate MapTR output", view.frames.empty() ? ImGuiTreeNodeFlags_DefaultOpen : 0)) {
          ImGui::BeginDisabled(picker.Active() || worker.Active());
          pick(view.predictions.empty() ? "Predictions JSON…" : "Change predictions…", Pick::Predictions, view.predictions);
          SameLineIfFits("Reference JSON…");
          pick(view.reference.empty() ? "Reference JSON…" : "Change reference…", Pick::Reference, view.reference);
          ImGui::SetNextItemWidth(180);
          ImGui::InputText("Model", view.model.data(), view.model.size());
          ImGui::BeginDisabled(view.predictions.empty() || view.reference.empty() || reports_root.empty());
          if (ImGui::Button("Run evaluation")) {
            try {
              worker.StartVectorMapReview(session->manifest, reports_root, view.predictions, view.reference, view.model.data());
              view.error.clear();
            } catch (const std::exception& problem) { view.error = problem.what(); }
          }
          ImGui::EndDisabled();
          ImGui::EndDisabled();
        }
      }
      if (worker.Active()) {
        ImGui::TextDisabled("Scoring map vectors…");
        SameLineIfFits("Stop");
        if (ImGui::Button("Stop")) worker.Cancel();
      }
      if (!view.error.empty()) ImGui::TextWrapped("%s", view.error.c_str());
      if (!view.frames.empty()) {
        const auto& scope = view.report.at("scope");
        ImGui::TextWrapped("%s · %zu / %zu reference frames", view.report.at("model").get_ref<const std::string&>().c_str(),
                           view.frames.size(), scope.at("reference_samples").get<std::size_t>());
        ImGui::SetNextItemWidth(132);
        if (ImGui::BeginCombo("##MapScene", view.scene.c_str())) {
          if (ImGui::Selectable(AllScenes, view.scene == AllScenes)) { view.scene = AllScenes; RankFrames(); }
          for (auto it = scope.at("scenes").begin(); it != scope.at("scenes").end(); ++it) {
            if (ImGui::Selectable(it.key().c_str(), view.scene == it.key())) { view.scene = it.key(); RankFrames(); }
          }
          ImGui::EndCombo();
        }
        SameLineIfFits("Worst first");
        if (ImGui::Checkbox("Worst first", &view.worst_first)) RankFrames();
        SameLineIfFits("Tolerance");
        ImGui::SetNextItemWidth(84);
        if (ImGui::Combo("Tolerance", &view.threshold, "0.5 m\0" "1.0 m\0" "1.5 m\0")) RankFrames();
        if (ImGui::BeginTabBar("Vector map tabs")) {
          if (ImGui::BeginTabItem("Compare")) { DrawComparison(session); ImGui::EndTabItem(); }
          if (ImGui::BeginTabItem("AP by class")) { DrawScores(); ImGui::EndTabItem(); }
          ImGui::EndTabBar();
        }
      }
    } catch (const std::exception& problem) { view.error = problem.what(); }
  }
  ImGui::End();
  if (!view.open && worker.Active()) worker.Cancel();
}

void ReleaseVectorMapReview()
{
  picker.Cancel();
  worker.Cancel();
}
}

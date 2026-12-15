#include "grasp_review_ui.hpp"
#include "grasp_validation_ui.hpp"
#include "grasp_reach_ui.hpp"

#include "fusion_report_job.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <perception/workspace.hpp>
#include <lidar_viewer/file_dialog.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
using nlohmann::json;
FusionReportJob worker;
lidar_viewer::FileDialog picker;
std::array<std::unique_ptr<studio::render::Renderer>, 4> renderers;
GraspFoldView comparison;
GraspReachView reach;
fs::path source_path;
std::string source_hash;
bool show_arm{}, running_arm{};
json study;
fs::path study_root;
int instance = 2;
bool all_parts{}, sensor_page{};
studio::render::Texture picture;
json report;
fs::path root, xyzibd;
std::string error;
std::vector<std::string> captures;
int image_index{}, model_index{}, selected{};
bool open{}, picking_report{}, dirty{}, choosing{};

const char* CandidateStatus(const json& row)
{
  if (row.at("collision").get<bool>()) return "Collision";
  if (row.at("empty").get<bool>()) return "Empty in this scan";
  return "Clear in this scan";
}

bool HasConflict(const json& row)
{
  return row.at("collision").get<bool>() || row.at("empty").get<bool>();
}

const json& SelectedView()
{
  const auto& views = report.at("views");
  const auto wanted = model_index == 0 ? "ggcnn" : "ggcnn2";
  const auto& capture = captures.at(image_index);
  const auto view = std::find_if(views.begin(), views.end(), [&](const json& row) {
    return row.at("id") == capture && row.at("model") == wanted;
  });
  if (view == views.end()) throw std::runtime_error("The report is missing a grasp model for this view");
  return *view;
}

studio::render::Texture Upload(const json& view, unsigned slot)
{
  const auto file = fs::u8path(view.at("preview").get<std::string>());
  if (file != file.filename() || fs::is_symlink(root / file) || file.extension() != ".jpg" || fs::file_size(root / file) > 6'000'000)
    throw std::runtime_error("Invalid grasp report image file");
  std::ifstream stream(root / file, std::ios::binary);
  const std::vector<unsigned char> data{std::istreambuf_iterator<char>(stream), {}};
  const auto pixels = cv::imdecode(data, cv::IMREAD_COLOR);
  if (pixels.empty() || pixels.cols > 1600 || pixels.rows > 1600) throw std::runtime_error("Invalid calibrated RGB-D preview");
  cv::Mat rgba;
  cv::cvtColor(pixels, rgba, cv::COLOR_BGR2RGBA);
  auto& renderer = renderers.at(slot);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  return renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void DrawCandidateTable(const json& candidates)
{
  if (candidates.empty()) { ImGui::TextDisabled("No proposal with valid measured depth and jaw opening."); return; }
  ImGui::BeginChild("Grasp candidates", {0, std::min(7.f, static_cast<float>(candidates.size() + 1)) * ImGui::GetTextLineHeightWithSpacing() + 5.f});
  if (ImGui::BeginTable("Candidate scores", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto* label : {"Candidate", "Network score", "Opening (mm)", "Insertion (mm)", "This view", "Other views"})
      ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const auto& value = candidates.at(i);
      ImGui::TableNextColumn();
      if (ImGui::Selectable(std::to_string(i + 1).c_str(), static_cast<std::size_t>(selected) == i,
                            ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_NoAutoClosePopups)) selected = static_cast<int>(i);
      ImGui::TableNextColumn(); ImGui::Text("%.3f", value.at("score").get<double>());
      ImGui::TableNextColumn(); ImGui::Text("%.1f", value.at("width_m").get<double>() * 1000.);
      ImGui::TableNextColumn(); ImGui::Text("%.0f", value.at("insertion_m").get<double>() * 1000.);
      ImGui::TableNextColumn(); ImGui::TextUnformatted(CandidateStatus(value.at("self")));
      ImGui::TableNextColumn();
      if (const auto views = value.find("other_views"); views != value.end()) {
        const auto clear = std::count_if(views->begin(), views->end(), [](const json& row) { return !HasConflict(row); });
        ImGui::Text("%zu / %zu clear", static_cast<std::size_t>(clear), views->size());
      } else ImGui::TextDisabled("–");
    }
    ImGui::EndTable();
  }
  ImGui::EndChild();
}

void DrawCollisionDetails(const json& candidate, const json& view)
{
  const auto row = [](const char* scan, const json& check) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn(); ImGui::TextUnformatted(scan);
    ImGui::TableNextColumn(); ImGui::TextUnformatted(CandidateStatus(check));
    for (const auto* part : {"left_finger", "right_finger", "palm", "approach"}) {
      ImGui::TableNextColumn(); ImGui::Text("%.2f%%", 100. * check.at(part).get<double>());
    }
  };
  if (ImGui::BeginTable("Collision by depth and sensor", 6, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto* column : {"Depth or sensor", "Depth check", "Left finger", "Right finger", "Palm", "Approach"})
      ImGui::TableSetupColumn(column);
    ImGui::TableHeadersRow();
    for (const auto& check : candidate.at("insertion_checks")) {
      const auto mm = static_cast<int>(std::lround(1000. * check.at("insertion_m").get<double>()));
      const auto used = check.at("insertion_m") == candidate.at("insertion_m");
      const auto label = std::to_string(mm) + (used ? " mm (selected)" : " mm");
      row(label.c_str(), check);
    }
    if (const auto tests = candidate.find("other_views"); tests != candidate.end()) {
      for (const auto& check : *tests) {
        const auto name = check.at("view").get<std::string>();
        const auto separator = name.rfind('-');
        const auto sensor = separator == std::string::npos ? name : name.substr(separator + 1);
        row(sensor.c_str(), check);
      }
    }
    ImGui::EndTable();
  }
  if (view.at("world_from_camera").is_null()) ImGui::TextDisabled("Single-view example");
}

void DrawImageOverlay(const json& view)
{
  if (std::exchange(dirty, false)) picture = Upload(view, 0);
  if (!picture.handle) return;
  const auto room = ImGui::GetContentRegionAvail();
  const float factor = std::min(room.x / picture.width, std::max(200.f, room.y) / picture.height);
  const ImVec2 size{picture.width * factor, picture.height * factor};
  const auto origin = ImGui::GetCursorScreenPos();
  ImGui::Image(ImTextureID(picture.handle), size);
  auto* draw = ImGui::GetWindowDrawList();
  draw->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
  const auto bounds = view.at("preview_roi").get<std::array<float, 4>>();
  const auto pixel = [&](const json& xy) {
    const auto x = xy.at(0).get<float>();
    const auto y = xy.at(1).get<float>();
    return ImVec2{origin.x + size.x * (x - bounds[0]) / bounds[2],
                  origin.y + size.y * (y - bounds[1]) / bounds[3]};
  };
  const auto& candidates = view.at("proposals");
  for (std::size_t i = candidates.size(); i > 0; --i) {
    const auto& candidate = candidates.at(i - 1);
    const bool active = static_cast<std::size_t>(selected) == i - 1;
    const auto& status = candidate.at("self");
    const auto color = status.at("collision").get<bool>() ? IM_COL32(255, 111, 107, 255) :
      status.at("empty").get<bool>() ? IM_COL32(244, 189, 98, 255) : IM_COL32(79, 222, 158, 255);
    ImVec2 vertices[4];
    for (std::size_t j = 0; j < 4; ++j) vertices[j] = pixel(candidate.at("corners_uv").at(j));
    draw->AddPolyline(vertices, 4, IM_COL32(15, 18, 22, 220), ImDrawFlags_Closed, active ? 5.f : 3.f);
    draw->AddPolyline(vertices, 4, color, ImDrawFlags_Closed, active ? 2.6f : 1.4f);
    if (active) {
      const auto& axis = candidate.at("jaw_uv");
      draw->AddLine(pixel(axis.at(0)), pixel(axis.at(1)), color, 2.f);
    }
  }
  draw->PopClipRect();
}

void DrawResult()
{
  ImGui::SetNextItemWidth(std::min(250.f, ImGui::GetContentRegionAvail().x * .48f));
  if (ImGui::BeginCombo("Capture", captures.at(image_index).c_str())) {
    for (std::size_t i = 0; i < captures.size(); ++i) {
      if (ImGui::Selectable(captures[i].c_str(), static_cast<int>(i) == image_index)) {
        image_index = static_cast<int>(i);
        selected = 0;
        dirty = true;
      }
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(120.f);
  if (ImGui::Combo("Model", &model_index, "GG-CNN\0GG-CNN2\0")) { selected = 0; dirty = true; }
  const auto& view = SelectedView();
  const auto& candidates = view.at("proposals");
  if (candidates.empty() || ImGui::CollapsingHeader("Candidate scores")) DrawCandidateTable(candidates);
  if (!candidates.empty()) {
    int number = selected + 1;
    ImGui::SetNextItemWidth(180.f);
    if (ImGui::SliderInt("##Candidate", &number, 1, static_cast<int>(candidates.size()), "Candidate %d", ImGuiSliderFlags_AlwaysClamp))
      selected = number - 1;
    ImGui::SameLine();
    ImGui::TextUnformatted(CandidateStatus(candidates.at(selected).at("self")));
  }
  const auto remaining = ImGui::GetContentRegionAvail();
  const bool details = !candidates.empty() && ImGui::CollapsingHeader("Collision details");
  if (remaining.x >= 790.f && details) {
    const float image_width = std::clamp(remaining.x * .43f, 330.f, 430.f);
    if (ImGui::BeginChild("Captured part", {image_width, 0})) DrawImageOverlay(view);
    ImGui::EndChild();
    ImGui::SameLine();
    if (ImGui::BeginChild("Collision evidence", {0, 0})) DrawCollisionDetails(candidates.at(selected), view);
    ImGui::EndChild();
  } else {
    if (details) DrawCollisionDetails(candidates.at(selected), view);
    DrawImageOverlay(view);
  }
}
void LoadPart(json data, const fs::path& folder)
{
  if (data.at("type") != "RgbdGraspReview" || data.at("schema_version") != 1 || !data.at("views").is_array() ||
      data.at("views").empty() || data.at("views").size() > 50) throw std::runtime_error("Invalid RGB-D grasp review report");
  std::vector<std::string> images;
  std::map<std::string, unsigned> models;
  for (const auto& view : data.at("views")) {
    const auto width = view.at("width").get<int>();
    const auto height = view.at("height").get<int>();
    if (width < 1 || height < 1 || !view.at("proposals").is_array() || view.at("proposals").size() > 20)
      throw std::runtime_error("Invalid RGB-D grasp camera or candidate count");
    const auto name = view.at("id").get<std::string>();
    const auto area = view.at("preview_roi").get<std::array<float, 4>>();
    if (area[0] < 0 || area[1] < 0 || area[2] <= 0 || area[3] <= 0 ||
        area[0] + area[2] > width || area[1] + area[3] > height)
      throw std::runtime_error("Invalid RGB-D grasp camera crop");
    const auto model = view.at("model").get<std::string>();
    const unsigned flag = model == "ggcnn" ? 1u : model == "ggcnn2" ? 2u : 0u;
    auto& present = models[name];
    if (!flag || (present & flag)) throw std::runtime_error("Invalid or repeated grasp model in one capture");
    if (!present) images.push_back(name);
    present |= flag;
  }
  if (std::any_of(models.begin(), models.end(), [](const auto& item) { return item.second != 3u; }))
    throw std::runtime_error("The report must contain both grasp models for each capture");
  ValidateGraspFolds(data);
  comparison = {};
  sensor_page = data.contains("sensor_validation");
  if (sensor_page) {
    const auto& folds = data.at("sensor_validation").at("folds");
    for (std::size_t i = 0; i < folds.size(); ++i)
      if (folds[i].at("policies").at("paired_opening").contains("candidate")) {
        comparison.index = i;
        break;
      }
  }
  captures = std::move(images);
  root = folder;
  report = std::move(data);
  image_index = model_index = selected = 0;
  for (const auto& view : report.at("views")) {
    const auto& candidates = view.at("proposals");
    const auto candidate = std::find_if(candidates.begin(), candidates.end(), [](const json& value) {
      return value.contains("other_views");
    });
    if (candidate != candidates.end()) {
      image_index = static_cast<int>(std::find(captures.begin(), captures.end(), view.at("id").get<std::string>()) - captures.begin());
      model_index = view.at("model") == "ggcnn" ? 0 : 1;
      selected = static_cast<int>(candidate - candidates.begin());
      break;
    }
  }
  error.clear();
  dirty = true;
}

void StudyPart(const json& index, const fs::path& directory, int number)
{
  const auto folder = directory / ("part-" + std::to_string(number));
  if (fs::is_symlink(folder)) throw std::runtime_error("Invalid grasp study folder");
  const auto& entry = index.at("parts").at(number);
  auto part = ReadGraspJson(folder / "report.json", entry.at("sha256").get<std::string>());
  if (part.at("instance") != number || part.at("sensor_validation").at("summary") != entry.at("summary"))
    throw std::runtime_error("Grasp study does not match its sensor report");
  LoadPart(std::move(part), folder);
}

void InspectPick(const json& row)
{
  if (!study.is_null()) StudyPart(study, study_root, row.at("part").get<int>());
  const auto& folds = report.at("sensor_validation").at("folds");
  for (std::size_t i = 0; i < folds.size(); ++i) {
    const auto& fold = folds.at(i);
    if (fold.at("model") != row.at("model") || fold.at("capture") != row.at("capture")) continue;
    bool same = true;
    for (int j = 0; j < 3; ++j)
      same &= GraspView(report, fold, kGraspRoles[j]).at("sensor") == row.at("sensors").at(j);
    if (!same) continue;
    comparison.method = reach.method;
    comparison.index = i;
    comparison.alternative = row.value("alternative", -1);
    const auto& choice = comparison.Pick(fold);
    for (auto field : {"candidate", "insertion_m", "width_m", "outcome"})
      if (choice.at(field) != row.at(field)) {
        comparison.alternative = -1;
        throw std::runtime_error("Approach differs from the saved sensor pick");
      }
    sensor_page = true;
    show_arm = false;
    return;
  }
  throw std::runtime_error("Missing source views");
}

void FollowCurrentPick()
{
  show_arm = true;
  if (!report.contains("sensor_validation") || reach.result.at("source_sha256") != source_hash) return;
  const auto& fold = report.at("sensor_validation").at("folds").at(comparison.index);
  int ordinal = 0;
  for (const auto& row : reach.result.at("rows")) {
    if (row.at("policy") != kGraspMethods[comparison.method]) continue;
    bool same = row.at("part") == report.at("instance") && row.at("model") == fold.at("model") &&
                row.at("capture") == fold.at("capture");
    if (same) {
      for (int j = 0; j < 3; ++j)
        same &= GraspView(report, fold, kGraspRoles[j]).at("sensor") == row.at("sensors").at(j);
      if (same) {
        reach.use_retry = comparison.alternative >= 0 && row.contains("retry") &&
                          row.at("retry").at("alternative") == comparison.alternative;
        if (!reach.use_retry) comparison.alternative = -1;
        if (reach.selected == (reach.use_retry ? &row.at("retry") : &row)) return;
        reach.index = ordinal;
        reach.filter = 2;
        reach.method = comparison.method;
        reach.step = 5;
        return;
      }
    }
    ++ordinal;
  }
}

void ReviewPages()
{
  if (report.contains("sensor_validation")) {
    if (!study.is_null()) {
      int number = report.at("instance").get<int>();
      ImGui::SetNextItemWidth(100.f);
      if (ImGui::SliderInt("##Select part", &number, 0, 20, "Part %d", ImGuiSliderFlags_AlwaysClamp)) {
        const bool page = sensor_page;
        const int method = comparison.method;
        const bool aggregate = comparison.aggregate;
        try { StudyPart(study, study_root, number); }
        catch (const std::exception& problem) { error = problem.what(); }
        sensor_page = page;
        comparison.method = method;
        comparison.aggregate = aggregate;
      }
    } else ImGui::Text("Part %d", report.at("instance").get<int>());
    SameLineIfFits("Inspect candidates");
    if (ImGui::Button(sensor_page ? "Inspect candidates" : "Back to sensors")) {
      if (!sensor_page) {
        sensor_page = true;
      } else {
        const auto& fold = report.at("sensor_validation").at("folds").at(comparison.index);
        const auto& pick = comparison.Pick(fold);
        const auto source = fold.at("source").get<std::string>();
        image_index = static_cast<int>(std::find(captures.begin(), captures.end(), source) - captures.begin());
        model_index = fold.at("model") == "ggcnn" ? 0 : 1;
        selected = pick.value("candidate", 0);
        dirty = true;
        sensor_page = false;
      }
    }
    if (sensor_page) ImGui::SetItemTooltip("Inspect the original single-camera proposals.");
    if (sensor_page) {
      comparison.Draw(report, study, Upload);
      return;
    }
  }
  DrawResult();
}
}

bool GraspReviewBusy()
{
  return worker.Active() || picker.Active();
}

void OpenGraspReport(const fs::path& input)
{
  std::string digest;
  auto data = ReadGraspJson(input, {}, &digest);
  if (data.at("type") == "GraspReachability") {
    reach.Load(std::move(data));
    FollowCurrentPick();
    open = true;
    error.clear();
    return;
  }
  if (data.at("type") == "RgbdGraspStudy") {
    ValidateGraspStudy(data);
    StudyPart(data, input.parent_path(), 0);
    study = std::move(data);
    study_root = input.parent_path();
  } else {
    LoadPart(std::move(data), input.parent_path());
    study = {};
    study_root.clear();
  }
  if (digest != source_hash) reach = {};
  source_path = input;
  source_hash = digest;
  show_arm = false;
  open = true;
}

bool PollGraspReview()
{
  try {
    if (const auto picked = picker.Poll()) {
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (!picked->path.empty()) {
        if (picking_report) OpenGraspReport(picked->path);
        else xyzibd = picked->path;
      }
    }
    if (const auto result = worker.Poll()) OpenGraspReport(*result);
  } catch (const std::exception& problem) { error = problem.what(); }
  if (open) choosing = false;
  return std::exchange(open, false);
}

bool DrawGraspReview(const fs::path& cache)
{
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  if (worker.Active()) {
    ImGui::TextUnformatted(running_arm ? "Checking UR5e approach samples…" : "Preparing models and checking recorded depth…");
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) worker.Cancel();
    if (running_arm && report.contains("sensor_validation")) {
      ImGui::BeginDisabled();
      comparison.Draw(report, study, Upload);
      ImGui::EndDisabled();
    }
    return false;
  }
  if (picker.Active()) return false;
  static int source{};
  bool download = false;
  const bool loaded = show_arm || !report.is_null();
  try {
    if (!loaded || choosing) {
      if (xyzibd.empty() && !cache.empty()) {
        const auto example = cache.parent_path() / "datasets/industrial/xyzibd-multiview/xyzibd";
        if (fs::is_directory(example / "val")) xyzibd = example;
      }
      ImGui::Spacing();
      ImGui::SeparatorText("Grasp data");
      ImGui::SetNextItemWidth(std::min(370.f, ImGui::GetContentRegionAvail().x));
      ImGui::Combo("##Source", &source, "XYZ-IBD   /   Three sensors and arm reach\0GraspNet   /   Single camera\0");
      if (source == 0) {
        if (xyzibd.empty()) {
          if (PrimaryAction("Download XYZ-IBD")) download = true;
          ImGui::SameLine();
          if (ImGui::Button("Choose folder…")) { picking_report = false; picker.OpenDirectory(fs::current_path()); }
        } else {
          ImGui::Checkbox("All 21 parts", &all_parts);
          if (!all_parts) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(190.f);
            ImGui::SliderInt("##Input part", &instance, 0, 20, "Part %d", ImGuiSliderFlags_AlwaysClamp);
          }
          if (PrimaryAction("Find grasps")) {
            error.clear();
            running_arm = false;
            worker.StartGraspReview(cache, xyzibd, all_parts ? -1 : instance);
            choosing = false;
          }
          ImGui::SameLine();
          if (ImGui::Button("Change folder…")) { picking_report = false; picker.OpenDirectory(xyzibd); }
          ImGui::SetItemTooltip("%s", xyzibd.u8string().c_str());
        }
      } else if (PrimaryAction("Run GraspNet example")) {
        error.clear();
        running_arm = false;
        worker.StartGraspReview(cache, {});
        choosing = false;
      }
      ImGui::Spacing();
      if (ImGui::Button("Open saved report…")) {
        picking_report = true;
        picker.OpenFile(fs::is_directory(cache / "runs") ? cache / "runs" : fs::current_path());
      }
      if (loaded) {
        ImGui::SameLine();
        if (ImGui::Button("Back to results")) choosing = false;
      }
      return download;
    }
    const bool linked = report.contains("sensor_validation") && reach.result.contains("source_sha256") &&
                        reach.result.at("source_sha256") == source_hash;
    if (ImGui::Button("Change data…")) choosing = true;
    if (show_arm && linked) {
      SameLineIfFits("Arm setup…");
      if (reach.Settings()) {
        error.clear();
        running_arm = true;
        if (reach.selected) {
          InspectPick(*reach.selected);
          show_arm = true;
        }
        worker.StartGraspReach(cache, source_path, reach.fixture, reach.equipment);
      }
    }
    if (report.contains("sensor_validation") && !show_arm) SameLineIfFits("Inspect candidates   Part 20");
    else ImGui::Spacing();
    if (show_arm) {
      if (const auto* row = reach.Draw(linked)) {
        if (row == &reach.result) show_arm = false;
        else InspectPick(*row);
      }
    } else {
      ReviewPages();
      if (sensor_page && report.contains("sensor_validation")) {
        const auto& pick = comparison.Pick(report.at("sensor_validation").at("folds").at(comparison.index));
        if (pick.contains("candidate")) {
          ImGui::Spacing();
          if (PrimaryAction(linked ? "View arm reach" : "Check arm reach")) {
            if (linked) FollowCurrentPick();
            else {
              error.clear();
              running_arm = true;
              worker.StartGraspReach(cache, source_path, reach.fixture, reach.equipment);
            }
          }
          SameLineIfFits("Virtual UR5e");
          ImGui::TextDisabled("Virtual UR5e");
        }
      }
    }
  } catch (const std::exception& problem) { error = problem.what(); }
  return download;
}

void ReleaseGraspReview()
{
  worker.Cancel();
  picker.Cancel();
  picture = {};
  for (auto& renderer : renderers) renderer.reset();
  comparison.files = {};
  dirty = !report.is_null();
}
}

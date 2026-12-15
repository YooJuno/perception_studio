#include "background_review.hpp"

#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string_view>

namespace perception {
namespace fs = std::filesystem;
namespace canvas = lidar_viewer::mapping_ui;
using nlohmann::json;
namespace {
constexpr std::array methods{"anchor", "history", "repeat", "dufomap"};
constexpr std::array method_labels{"Current scan", "All past returns", "Repeated voxels", "DUFOMap"};
constexpr std::array scene_keys{"anchor", "foreground", "target"};
constexpr std::array check_keys{"confirmed", "contradicted", "unverified", "missed"};
constexpr std::array layer_labels{"Moving", "Reference", "Confirmed", "Free-space conflict", "Unverified", "Missed"};
const std::array<ImVec4, 6> colors{ImVec4{1.f,.68f,.19f,1.f}, {.58f,.69f,1.f,1.f}, {.17f,.91f,.61f,1.f},
                                    {1.f,.33f,.4f,1.f}, {.77f,.54f,.97f,1.f}, {.24f,.8f,1.f,1.f}};

std::size_t Count(const json& item, const char* key)
{
  const auto& value = item.at(key);
  if (!value.is_number_unsigned() || value > 1'000'000'000u)
    throw std::runtime_error("Invalid background recovery count");
  return value.get<std::size_t>();
}

fs::path Layer(const json& files, const char* key)
{
  const auto entry = files.find(key);
  if (entry == files.end() || entry->is_null()) return {};
  return fs::u8path(entry->get<std::string>());
}

std::string Scan(const json& identity)
{
  const auto name = identity.at("scan").get<std::string>();
  if (name.empty() || name.size() > 18 || name.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("Invalid background scan number");
  return name;
}

// Keep outlying returns from shrinking the main occlusion to a few pixels.
std::vector<Vec3> FocusRegion(const std::vector<Vec3>& reference)
{
  std::vector<float> values;
  const auto median = [&](auto axis) {
    values.clear();
    for (const auto& p : reference) values.push_back(axis(p));
    const auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
  };
  const auto x = median([](Vec3 p) { return p.x; });
  const auto y = median([](Vec3 p) { return p.y; });
  std::vector<Vec3> region;
  for (const auto& p : reference)
    if (std::hypot(p.x - x, p.y - y) <= 10.f) region.push_back(p);
  if (region.size() < 8 || region.size() * 2 < reference.size()) return reference;
  return region;
}
}

std::vector<Vec3> ReadBenchmarkCloud(const fs::path& folder, const fs::path& file)
{
  if (file.empty()) return {};
  if (file != file.filename() || file.extension() != ".pcd" || fs::is_symlink(folder) ||
      fs::is_symlink(folder / file) || fs::file_size(folder / file) > 3 * 1024 * 1024)
    throw std::runtime_error("Invalid benchmark preview file");
  const auto cloud = LoadFramePoints(FrameHandle{folder / file, InputFormat::Pcd});
  std::vector<Vec3> result;
  result.reserve(cloud.points.size());
  for (const auto& point : cloud.points) {
    if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))
      result.push_back({point.x, point.y, point.z});
  }
  return result;
}

BackgroundReview::BackgroundReview(const fs::path& root, const json& data)
    : folder_(root), dataset_(data.at("dataset").get<std::string>())
{
  const auto& cases = data.at("cases");
  if (data.at("schema_version") != 1 || !cases.is_array() || cases.empty() || cases.size() > 2000)
    throw std::runtime_error("Choose a valid background recovery report");
  if (dataset_ == "00" || dataset_ == "05") dataset_ = "KITTI " + dataset_;
  revisit_ = data.at("type") == "BoreasBackgroundRecovery";
  auto keys = methods;
  if (revisit_) {
    keys.back() = "ray_checked";
    const auto& source = data.at("source_scene");
    const auto& other = data.at("validation_scene");
    july_ = source == "boreas-2021-07-27-14-43";
    if (source != (july_ ? "boreas-2021-07-27-14-43" : "boreas-2020-11-26-13-58") ||
        other != (july_ ? "boreas-2020-11-26-13-58" : "boreas-2021-07-27-14-43"))
      throw std::runtime_error("Expected two independent Boreas drives");
  }
  std::set<unsigned long long> anchors;
  for (const auto& item : cases) {
    auto& row = cases_.emplace_back();
    row.scan = Scan(item.at("anchor"));
    const auto anchor = std::stoull(row.scan);
    if (revisit_ && item.at("anchor").at("scene") != data.at("source_scene"))
      throw std::runtime_error("Incorrect source drive");
    if (!anchors.insert(anchor).second) throw std::runtime_error("Duplicate background scan");
    std::set<unsigned long long> scans;
    for (const auto* key : {"history", "holdout"}) {
      const auto& group = item.at(key);
      const bool past = std::string_view(key) == "history";
      if (!group.is_array() || group.size() != (past ? 10u : 5u))
        throw std::runtime_error("Incomplete background recovery split");
      for (const auto& identity : group) {
        const auto scan = std::stoull(Scan(identity));
        if (revisit_ && identity.at("scene") != data.at(past ? "source_scene" : "validation_scene"))
          throw std::runtime_error("Boreas scan assigned to wrong drive");
        if (!scans.insert(scan).second || (past || (revisit_ && july_) ? scan >= anchor : scan <= anchor))
          throw std::runtime_error("Background recovery and validation scans overlap");
      }
    }
    row.result.targets = Count(item, "target_voxels");
    if (!row.result.targets) throw std::runtime_error("Empty background reference");
    total_.targets += row.result.targets;
    for (std::size_t i = 0; i < scene_keys.size(); ++i)
      row.layers[i] = Layer(item.at("layers"), scene_keys[i]);
    for (std::size_t i = 0; i < methods.size(); ++i) {
      const auto& scores = item.at("methods").at(keys[i]);
      auto& counts = row.result.counts[i];
      counts = {Count(scores, "recovered"), Count(scores, "confirmed"),
                Count(scores, "contradicted"), Count(scores, "unverified")};
      if (counts.recovered > row.result.targets ||
          counts.confirmed + counts.contradicted + counts.unverified != Count(scores, "candidates"))
        throw std::runtime_error("Inconsistent background recovery counts");
      for (std::size_t j = 0; j < check_keys.size(); ++j)
        row.evidence[i][j] = Layer(scores.at("layers"), check_keys[j]);
      auto& sum = total_.counts[i];
      sum.recovered += counts.recovered;
      sum.confirmed += counts.confirmed;
      sum.contradicted += counts.contradicted;
      sum.unverified += counts.unverified;
    }
  }
  if (total_.targets != Count(data, "target_voxels")) throw std::runtime_error("Inconsistent target count");
  const auto largest = std::max_element(cases_.begin(), cases_.end(), [](const Case& a, const Case& b) {
    return a.result.targets < b.result.targets;
  });
  camera_.top = true;
  Select(static_cast<int>(largest - cases_.begin()), method_);
}

void BackgroundReview::Select(int index, int method)
{
  const auto& row = cases_.at(index);
  const auto directory = folder_ / row.scan;
  std::array<std::vector<Vec3>, 4> points;
  for (std::size_t i = 0; i < points.size(); ++i)
    points[i] = ReadBenchmarkCloud(directory, row.evidence.at(method)[i]);
  if (scene_[0].empty() || index != index_) {
    std::array<std::vector<Vec3>, 3> scene;
    for (std::size_t i = 0; i < scene.size(); ++i) scene[i] = ReadBenchmarkCloud(directory, row.layers[i]);
    if (scene[0].empty() || scene[2].empty()) throw std::runtime_error("Missing scan or reference background");
    scene_ = std::move(scene);
    focus_ = FocusRegion(scene_[2]);
    camera_.Fit(focus_);
  }
  checks_ = std::move(points);
  index_ = index;
  method_ = method;
}

void BackgroundReview::Draw()
{
  auto labels = method_labels;
  auto legend = layer_labels;
  if (revisit_) {
    labels.back() = "Ray checked";
    legend.front() = "Occluder";
  }
  int index = index_, method = method_;
  ImGui::Text("%s  ·  %zu scans evaluated  ·  10 previous scans  ·  5 held out", dataset_.c_str(), cases_.size());
  if (revisit_) ImGui::TextWrapped("Targets seen twice on the other drive. Seasonal changes and alignment can affect agreement.");
  ImGui::SetNextItemWidth(revisit_ ? 198.f : 130.f);
  if (ImGui::BeginCombo("Scan", cases_[index_].scan.c_str())) {
    for (std::size_t i = 0; i < cases_.size(); ++i)
      if (ImGui::Selectable(cases_[i].scan.c_str(), static_cast<int>(i) == index_)) index = static_cast<int>(i);
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::Checkbox("All scans in table", &show_all_);
  const auto& results = show_all_ ? total_ : cases_[index_].result;
  if (ImGui::BeginTable("Recovery", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
    for (const auto* column : {"Method", "Recovered targets", "Confirmed", "Free-space conflicts", "Unverified"})
      ImGui::TableSetupColumn(column);
    ImGui::TableHeadersRow();
    for (std::size_t i = 0; i < labels.size(); ++i) {
      const auto& counts = results.counts[i];
      ImGui::TableNextColumn();
      if (ImGui::Selectable(labels[i], method_ == static_cast<int>(i),
                            ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_NoAutoClosePopups))
        method = static_cast<int>(i);
      if (revisit_ && i == 3)
        ImGui::SetItemTooltip("Keep repeated voxels unless at least two prior scans saw free space here.");
      ImGui::TableNextColumn();
      ImGui::Text("%zu / %zu  (%.1f%%)", counts.recovered, results.targets, 100. * counts.recovered / results.targets);
      for (auto count : {counts.confirmed, counts.contradicted, counts.unverified}) {
        ImGui::TableNextColumn();
        ImGui::Text("%zu", count);
      }
    }
    ImGui::EndTable();
  }
  if (index_ != index || method_ != method) Select(index, method);
  const auto& row = cases_[index_];
  ImGui::Text("Scan %s  ·  %s  ·  %zu / %zu targets recovered", row.scan.c_str(), labels[method_],
              row.result.counts[method_].recovered, row.result.targets);
  ImGui::SameLine();
  if (ImGui::SmallButton("Fit region")) camera_.Fit(focus_);
  ImGui::SameLine();
  if (ImGui::SmallButton("Fit all")) camera_.Fit(scene_[2]);
  ImGui::SameLine();
  if (ImGui::SmallButton(camera_.top ? "3D" : "Top")) {
    camera_.top = !camera_.top;
    camera_.Fit(focus_);
  }
  for (std::size_t i = 0; i < legend.size(); ++i) {
    if (i && ImGui::GetContentRegionAvail().x > 0 &&
        ImGui::GetItemRectMax().x + 60 + ImGui::CalcTextSize(legend[i]).x < ImGui::GetWindowPos().x + ImGui::GetWindowWidth())
      ImGui::SameLine();
    const auto& cloud = i < 2 ? scene_[i + 1] : checks_[i - 2];
    ImGui::BeginDisabled(cloud.empty());
    ImGui::PushStyleColor(ImGuiCol_Text, colors[i]);
    ImGui::Checkbox(legend[i], &enabled_[i]);
    ImGui::PopStyleColor();
    ImGui::EndDisabled();
  }
  DrawMap();
  ImGui::TextDisabled("Recovery counts hidden reference voxels. Confirmed, conflicting and unverified counts refer to added points.");
}

void BackgroundReview::DrawMap()
{
  const lidar_viewer::mapping::MethodResult geometry{};
  int inspected = 0;
  canvas::DrawMap(camera_, geometry, geometry, {}, scene_[0], false, 0, 0, inspected, 1.f);
  const auto min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
  auto* draw = ImGui::GetWindowDrawList();
  const auto [right, up] = camera_.Axes();
  const float scale = .86f * camera_.zoom * std::min((max.x-min.x)/camera_.fitted_width, (max.y-min.y)/camera_.fitted_height);
  draw->PushClipRect(min, max, true);
  for (std::size_t i = 0; i < enabled_.size(); ++i) {
    if (!enabled_[i]) continue;
    const auto& cloud = i < 2 ? scene_[i+1] : checks_[i-2];
    const auto color = ImGui::GetColorU32(colors[i]);
    for (const auto& point : cloud) {
      const auto delta = point - camera_.center;
      const ImVec2 pixel{(min.x + max.x)*.5f + canvas::Dot(delta, right)*scale,
                         (min.y + max.y)*.5f - canvas::Dot(delta, up)*scale};
      if (pixel.x < min.x || pixel.x >= max.x || pixel.y < min.y || pixel.y >= max.y) continue;
      const float radius = i == 0 ? 1.f : 1.8f;
      draw->AddRectFilled({pixel.x-radius, pixel.y-radius}, {pixel.x+radius, pixel.y+radius}, color);
    }
  }
  draw->PopClipRect();
}
}

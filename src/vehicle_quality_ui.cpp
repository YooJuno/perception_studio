#include "vehicle_quality_ui.hpp"
#include "perception/workspace.hpp"

#include <fstream>
#include <imgui.h>

namespace perception {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

constexpr const char* keys[] = {"", "icp", "oriented", "stationary"};

void ShowScores(const Json& result, int& method)
{
  const auto& excluded = result.at("excluded");
  ImGui::TextWrapped("nuScenes   ·   %d / %d pairs scored   ·   %d skipped   ·   %d without a verified match",
                     result.at("summary").at("pairs").get<int>(), result.at("requested").get<int>(),
                     excluded.value("skipped",0), excluded.value("no_verified_association",0));
  if (result.at("summary").at("pairs") == 0) return;
  const char* names[] = {"All methods", "ICP", "Axis only", "Center and axis"};
  ImGui::SetNextItemWidth(200.f);
  ImGui::Combo("##ReviewMethod", &method, names, 4);
  const auto& totals = method ? result.at("by_method").at(keys[method]) : result.at("summary");
  SameLineIfFits("100 scored pairs");
  ImGui::Text("%d scored pairs", totals.at("pairs").get<int>());
  if (totals.at("pairs") == 0) return;
  ImGui::TextWrapped("Mean error before and after review. Opposite counts heading errors above 150 degrees.");
  const auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollX;
  if (ImGui::BeginTable("Official pose errors", 5, flags, {0, ImGui::GetTextLineHeightWithSpacing()*4.8f}, 620.f)) {
    for (const auto label : {"Start", "Center (cm)", "Axis (deg)", "Heading (deg)", "Opposite"})
      ImGui::TableSetupColumn(label);
    ImGui::TableHeadersRow();
    for (const auto name : {"original", "proposed"}) {
      const auto& scores = totals.at(name);
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(name);
      for (const auto key : {"center_m", "axis_deg", "heading_deg"}) {
        const double scale = key[0]=='c' ? 100. : 1.;
        ImGui::TableNextColumn();
        ImGui::Text("%.2f -> %.2f", scale*scores.at("initial").at(key).get<double>(),
                    scale*scores.at("final").at(key).get<double>());
      }
      ImGui::TableNextColumn();
      ImGui::Text("%d -> %d", scores.at("initial").at("opposite_heading").get<int>(),
                  scores.at("final").at("opposite_heading").get<int>());
    }
    ImGui::EndTable();
  }
  if (ImGui::TreeNode("Effort on scored pairs")) {
    for (const auto key : {"original", "proposed"}) {
      const auto& group = totals.at(key);
      ImGui::Text("%s   ·   %d edits   ·   %.1f s", key, group.at("edits").get<int>(), group.at("seconds").get<double>());
      if (group.contains("camera_frames")) {
        SameLineIfFits("Camera 123 frames");
        ImGui::TextDisabled("Camera %d frames", group.at("camera_frames").get<int>());
      }
    }
    ImGui::TreePop();
  }
}
}

void VehicleQualityPanel::Reset()
{
  output_.clear();
  results_ = nullptr;
  method_ = 0;
  cases_.clear();
  current_ = 0;
  proposed_ = true;
  before_ = false;
}

const Json* VehicleQualityPanel::Inspect(bool& proposed, bool& before)
{
  if (ImGui::Button("Back to scores")) {
    cases_.clear();
    return nullptr;
  }
  SameLineIfFits("Previous");
  ImGui::BeginDisabled(current_ == 0);
  if (ImGui::Button("Previous")) --current_;
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::Text("%zu / %zu", current_ + 1, cases_.size());
  ImGui::SameLine();
  ImGui::BeginDisabled(current_ + 1 >= cases_.size());
  if (ImGui::Button("Next")) ++current_;
  ImGui::EndDisabled();
  if (ImGui::RadioButton("Original start", !proposed_)) proposed_ = false;
  SameLineIfFits("Proposed start");
  if (ImGui::RadioButton("Proposed start", proposed_)) proposed_ = true;
  SameLineIfFits("Before review");
  ImGui::Checkbox("Before review", &before_);
  const auto& rows = results_.at("observations");
  const auto start = proposed_ ? "proposed" : "original";
  const auto stage = before_ ? "initial" : "final";
  for (std::size_t offset = 1; offset < cases_.size(); ++offset) {
    const auto i = (current_ + offset) % cases_.size();
    if (rows.at(cases_[i]).at(start).at(stage).at("heading_deg").get<double>() <= 150.) continue;
    SameLineIfFits("Next reversed heading");
    if (ImGui::Button("Next reversed heading")) current_ = i;
    break;
  }
  proposed = proposed_;
  before = before_;
  return &results_.at("observations").at(cases_.at(current_));
}

void VehicleQualityPanel::Browse(const fs::path& draft, fs::path& effort, std::string& error)
{
  const auto root = draft.parent_path() / "studies";
  try {
    if (!picker_.Active() && (fs::is_symlink(root) || !fs::is_directory(root))) return;
    if (!picker_.Active() && ImGui::Button("Open saved comparison...")) picker_.OpenFile(root);
    if (const auto choice = picker_.Poll()) {
      if (!choice->error.empty()) throw std::runtime_error(choice->error);
      if (choice->path.empty()) return;
      const auto& path = choice->path;
      if (path.filename() != "effort.json" || fs::is_symlink(path) || fs::is_symlink(path.parent_path()) ||
          !fs::is_regular_file(path) || !fs::equivalent(path.parent_path().parent_path(), root))
        throw std::runtime_error("Choose this draft's studies/vN/effort.json");
      effort = path;
      error.clear();
    }
  } catch (const std::exception& issue) { error = issue.what(); }
}

void VehicleQualityPanel::Draw(const fs::path& effort, const std::string& draft_digest, std::string& error)
{
  try {
    if (auto file = job_.Poll()) {
      if (fs::file_size(*file) > 128*1024*1024) throw std::runtime_error("Oversized scoring results");
      auto report = Json::parse(std::ifstream(*file));
      if (report.at("type") != "VehicleStudyQuality" || report.at("schema_version") != 1 ||
          report.at("draft_sha256") != draft_digest)
        throw std::runtime_error("The scoring result belongs to a different comparison");
      results_ = std::move(report);
      output_ = *file;
    }
    if (job_.Active()) {
      ImGui::TextDisabled("Checking original scans and nuScenes boxes...");
      ImGui::SameLine();
      if (ImGui::Button("Cancel scoring")) job_.Cancel();
    } else if (!results_.is_null()) {
      ShowScores(results_, method_);
      const auto& totals = method_ ? results_.at("by_method").at(keys[method_]) : results_.at("summary");
      if (totals.at("pairs") != 0) {
        if (ImGui::Button("Inspect scored vehicles")) {
          const auto& rows = results_.at("observations");
          for (std::size_t i=0; i<rows.size(); ++i)
            if (!method_ || rows.at(i).at("method") == keys[method_]) cases_.push_back(i);
          current_ = 0;
        }
        SameLineIfFits("Copy scores path");
      }
      if (ImGui::SmallButton("Copy scores path")) ImGui::SetClipboardText(output_.u8string().c_str());
    } else if (!picker_.Active()) {
      if (ImGui::Button("Check final poses")) {
        error.clear();
        job_.StartVehicleQuality(effort, draft_digest);
      }
      SameLineIfFits("Choose nuScenes folder...");
      if (ImGui::Button("Choose nuScenes folder...")) picker_.OpenDirectory(effort.parent_path());
    } else if (const auto picked = picker_.Poll()) {
      if (!picked->error.empty()) throw std::runtime_error(picked->error);
      if (!picked->path.empty()) {
        error.clear();
        job_.StartVehicleQuality(effort, draft_digest, picked->path);
      }
    }
  } catch (const std::exception& issue) {
    Reset();
    error = issue.what();
  }
}
}

#include "surround_profile_ui.hpp"
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <string>

namespace perception::surround
{
using Json = nlohmann::json;

void CompareProfiles(const Json &single, const Json &parallel)
{
  if (single.is_null() && parallel.is_null())
    return;
  ImGui::Separator();
  const auto &ref = single.is_null() ? parallel : single;
  ImGui::TextWrapped("%s / %s   ·   OpenCV %s   ·   milliseconds per group",
                     ref.at("system").get_ref<const std::string &>().c_str(),
                     ref.at("machine").get_ref<const std::string &>().c_str(),
                     ref.at("opencv").get_ref<const std::string &>().c_str());
  if (!single.is_null() && !parallel.is_null()) {
    for (auto key : {"protocol", "weights", "samples_sha256", "machine", "system", "opencv"}) {
      if (single.at(key) != parallel.at(key)) {
        ImGui::TextWrapped("Incompatible runs. Repeat both profiles on the same inputs and machine.");
        return;
      }
    }
    if (single.at("tracks") != parallel.at("tracks") || single.at("measurements") != parallel.at("measurements"))
      ImGui::TextWrapped("Different track or observation counts. Check the two reports.");
  }
  if (ImGui::BeginTable("##Latency", 5, ImGuiTableFlags_RowBg)) {
    ImGui::TableSetupColumn("Stage", ImGuiTableColumnFlags_WidthFixed, 114);
    for (auto name : {"Off p50", "Off p95", "Auto p50", "Auto p95"})
      ImGui::TableSetupColumn(name);
    ImGui::TableHeadersRow();
    auto line = [&](const char *title, const char *key) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(title);
      for (const auto *report : {&single, &parallel})
        for (auto q : {"p50", "p95"}) {
          ImGui::TableNextColumn();
          if (report->is_null())
            ImGui::TextDisabled("-");
          else
            ImGui::Text("%.2f", report->at("ms").at(key).at(q).get<double>());
        }
    };
    line("Read images", "read");
    line("YOLOX-s", "detect");
    line("LiDAR fusion", "fuse");
    line("Tracking", "track");
    line("Total", "total");
    ImGui::EndTable();
  }
  for (const auto *r : {&single, &parallel}) {
    if (r->is_null())
      continue;
    const std::string peak = r->at("peak_mib").is_number()
        ? std::to_string(int(r->at("peak_mib").get<double>())) + " MiB peak" : "Peak unavailable";
    const char *mode = r == &single ? "Off" : "Auto";
    ImGui::PushID(mode);
    ImGui::Text("%s   %.2f groups/s   %s", mode, r->at("groups_per_second").get<double>(), peak.c_str());
    if (ImGui::GetContentRegionAvail().x > 375)
      ImGui::SameLine();
    if (ImGui::SmallButton("Copy report"))
      ImGui::SetClipboardText(r->dump(2).c_str());
    ImGui::PopID();
  }
  ImGui::TextDisabled("Off / Auto = OpenCV parallelism. Peak memory includes setup.");
}
}

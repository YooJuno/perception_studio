#pragma once

#include "driving_downloads.hpp"
#include <lidar_viewer/example_dataset.hpp>
#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>
#include <fstream>

namespace perception {

// Persist identifiers, never URLs, local paths, catalog indices or worker state.
// A cached clip can split one row into several rows between two launches.
class DownloadQueueFile {
public:
  void Restore(std::filesystem::path path, const DrivingDataCatalog& catalog, DatasetDownloads& queue)
  {
    if (!path_.empty()) return;
    path_ = std::move(path);
    std::ifstream file(path_);
    if (!file) return;
    const auto doc = nlohmann::json::parse(file, nullptr, false);
    if (!doc.is_object() || !doc.contains("version") || doc.at("version") != 1 ||
        !doc.contains("pending") || !doc.at("pending").is_array()) return;
    for (const auto& id : doc.at("pending")) {
      if (!id.is_string()) continue;
      const auto key = id.get<std::string>();
      saved_.push_back(key);
      for (const auto& row : catalog.entries) {
        if (row.Available() || row.source.empty() || row.parking) continue;
        std::size_t length = 0;
        if (row.example) {
          const auto clip = std::find_if(row.lengths.begin(), row.lengths.end(), [&](const auto* item) {
            return key == std::string("lidar-") + item->id;
          });
          if (clip == row.lengths.end()) continue;
          length = static_cast<std::size_t>(clip - row.lengths.begin());
        } else if (row.source != key) continue;
        queue.Add({row, {}, length, false});
        break;
      }
    }
    queue.Pause();
  }

  // Called after the UI and importer have both advanced. Only touch the
  // filesystem on a change to the ordered list of remaining downloads.
  void Sync(const DatasetDownloads& queue)
  {
    if (path_.empty()) return;
    std::size_t count = 0;
    for (const auto& job : queue.Items()) {
      if (!job.Pending() || job.phase == DownloadPhase::Stopping || job.item.row.cached) continue;
      const auto& row = job.item.row;
      if (pending_.size() == count) pending_.emplace_back();
      auto& key = pending_[count++];
      if (row.example) {
        key.assign("lidar-");
        key.append(row.lengths.at(job.item.length)->id);
      } else key = row.source;
    }
    pending_.resize(count);
    if (pending_ == saved_) return;
    const nlohmann::json doc{{"version", 1}, {"pending", pending_}};
    std::filesystem::create_directories(path_.parent_path());
    lidar_viewer::settings::AtomicWriteText(path_, doc.dump() + "\n");
    saved_ = pending_;
  }

private:
  std::filesystem::path path_;
  std::vector<std::string> pending_, saved_;
};

}  // namespace perception

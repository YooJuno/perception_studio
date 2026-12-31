#pragma once

#include "driving_data_catalog.hpp"
#include "driving_transfer.hpp"

#include <algorithm>
#include <list>
#include <utility>

namespace perception {

struct DatasetProgress {
  std::string stage{"Checking files"};
  std::uintmax_t done{}, total{}, received{};
  std::string unit{"bytes"};

  bool HasProgress() const { return total && done; }
  float Fraction() const
  {
    return total ? static_cast<float>(std::min(done, total)) / static_cast<float>(total) : 0.f;
  }
};

struct DatasetAction {
  DrivingDatasetEntry row;
  // A catalog refresh can replace every row while a confirmation is open.
  std::optional<DrivingSceneData> local;
  std::size_t length{};
  bool open_after{true};
};

enum class DownloadPhase { Queued, Running, Stopping, Cancelled, Failed, Ready };

struct DatasetTransfer {
  DatasetAction item;
  DownloadPhase phase{DownloadPhase::Queued};
  DatasetProgress progress;
  DownloadRate rate;
  double next_poll{};
  std::filesystem::path manifest;
  std::string error;

  bool Active() const { return phase == DownloadPhase::Running || phase == DownloadPhase::Stopping; }
  bool Pending() const { return Active() || phase == DownloadPhase::Queued; }

  void Fail(const std::string& reason)
  {
    error = reason;
    phase = DownloadPhase::Failed;
  }
};

// The native example loader and the Python importer share one slot. Keep
// finished requests accessible even when filtering hides their catalog rows.
class DatasetDownloads {
public:
  const std::list<DatasetTransfer>& Items() const { return items_; }

  DatasetTransfer* Find(const std::string& source)
  {
    for (auto& job : items_) if (job.item.row.source == source) return &job;
    return nullptr;
  }

  DatasetTransfer* Active()
  {
    for (auto& job : items_) if (job.Active()) return &job;
    return nullptr;
  }

  DatasetTransfer* Summary()
  {
    if (auto* active = Active()) return active;
    for (auto& job : items_) if (job.phase == DownloadPhase::Queued) return &job;
    return items_.empty() ? nullptr : &items_.back();
  }

  std::size_t Waiting() const
  {
    return std::count_if(items_.begin(), items_.end(), [](const auto& job) {
      return job.phase == DownloadPhase::Queued;
    });
  }

  bool Paused() const { return paused_; }
  void Pause() { paused_ = Waiting() != 0; }
  void Resume() { paused_ = false; }

  bool Add(DatasetAction item)
  {
    if (item.local || item.row.local || item.row.source.empty() || Find(item.row.source)) return false;
    if (Active() || Waiting()) {
      // Queueing a batch must not switch Scene between downloads.
      for (auto& job : items_) if (job.Pending()) job.item.open_after = false;
      item.open_after = false;
    }
    items_.emplace_back().item = std::move(item);
    return true;
  }

  DatasetTransfer* StartNext()
  {
    if (Paused() || Active()) return nullptr;
    for (auto& job : items_) {
      if (job.phase != DownloadPhase::Queued) continue;
      job.phase = DownloadPhase::Running;
      return &job;
    }
    return nullptr;
  }

  void MoveNext(const std::string& source)
  {
    auto first = items_.end();
    for (auto it = items_.begin(); it != items_.end(); ++it) {
      if (it->phase != DownloadPhase::Queued) continue;
      if (first == items_.end()) first = it;
      if (it->item.row.source == source) {
        items_.splice(first, items_, it);
        return;
      }
    }
  }

  bool Remove(const std::string& source)
  {
    for (auto it = items_.begin(); it != items_.end(); ++it) {
      if (it->item.row.source != source || it->Active()) continue;
      items_.erase(it);
      if (!Waiting()) Resume();
      return true;
    }
    return false;
  }

  bool Retry(const std::string& source)
  {
    auto* job = Find(source);
    if (!job || job->Pending() || job->phase == DownloadPhase::Ready) return false;
    auto item = job->item;
    Remove(source);
    return Add(std::move(item));
  }

  void ClearFinished()
  {
    items_.remove_if([](const auto& job) { return !job.Pending(); });
  }

private:
  bool paused_{};
  std::list<DatasetTransfer> items_;
};

}  // namespace perception

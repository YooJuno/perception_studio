#include "driving_downloads.hpp"

#include <stdexcept>

int main()
{
  using namespace perception;
  DatasetDownloads downloads;
  const auto request = [](const char* source) {
    DatasetAction action;
    action.row.source = source;
    return action;
  };
  auto first = request("av2-detroit");
  auto second = request("kradar");
  auto third = request("lidar-example");
  third.length = 1;
  auto local = request("local");
  local.row.local = 0;
  if (downloads.Add(local) || downloads.Add({}) || !downloads.Add(first) || downloads.Add(first))
    throw std::runtime_error("Queue must only admit distinct remote sources.");
  auto* active = downloads.StartNext();
  if (!active || !active->item.open_after || downloads.Remove(first.row.source))
    throw std::runtime_error("A single download keeps its automatic open setting and owns the worker.");
  if (!downloads.Add(second) || !downloads.Add(third) || downloads.StartNext() || downloads.Waiting() != 2 ||
      active->item.open_after || downloads.Find(second.row.source)->item.open_after)
    throw std::runtime_error("Batch downloads must be serialized and remain in the background.");
  downloads.MoveNext(third.row.source);
  active->phase = DownloadPhase::Stopping;
  if (downloads.StartNext() || downloads.Retry(first.row.source))
    throw std::runtime_error("Wait for cancellation before starting another transfer.");
  active->phase = DownloadPhase::Cancelled;
  auto* next = downloads.StartNext();
  if (!next || next->item.length != 1 || next->item.row.source != third.row.source || downloads.Summary() != next)
    throw std::runtime_error("Queue priority or selected clip length was lost.");
  next->Fail("offline");
  if (!downloads.Retry(third.row.source) || downloads.Find(third.row.source)->item.length != 1 ||
      !downloads.Find(third.row.source)->error.empty())
    throw std::runtime_error("Failed downloads must keep the selection and reset their progress on retry.");
  auto* k = downloads.StartNext();
  if (!k || k->item.row.source != second.row.source)
    throw std::runtime_error("A failed item must not block others or retry out of order.");
  k->phase = DownloadPhase::Ready;
  if (downloads.Retry(second.row.source)) throw std::runtime_error("Ready entries cannot be requeued.");
  downloads.ClearFinished();
  if (downloads.Items().size() != 1 || !downloads.Remove(third.row.source) || downloads.Summary())
    throw std::runtime_error("Removing a pending request must leave no hidden jobs.");
}

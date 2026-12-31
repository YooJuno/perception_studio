#include "driving_download_queue.hpp"
#include "driving_dataset_tools.hpp"

#include <chrono>

#include <stdexcept>

static void CheckDatasetTools()
{
  using namespace perception;
  DatasetAction action;
  action.row.sensors = SensorGroup::CameraOnly;
  const auto camera = DatasetToolsFor(action);
  if (!camera.camera || camera.lidar || camera.calibrate || camera.map)
    throw std::runtime_error("Camera-only samples cannot offer LiDAR tasks.");

  action.row.sensors = SensorGroup::CameraLidar;
  if (DatasetToolsFor(action).calibrate || DatasetToolsFor(action).map)
    throw std::runtime_error("Sensor names alone do not guarantee calibration or multiple scans.");
  action.row.info.paired = PairedSample::Frame;
  const auto single = DatasetToolsFor(action);
  if (!single.calibrate || single.map || single.Summary().find("Map") != std::string::npos)
    throw std::runtime_error("A single calibrated pair supports alignment but not mapping.");
  action.row.info.paired = PairedSample::Sequence;
  if (!DatasetToolsFor(action).map) throw std::runtime_error("Missing mapping on a paired sequence.");

  auto& local = action.local.emplace();
  local.images = 5;
  local.scans = 1;
  action.row.imu = true;
  if (DatasetToolsFor(action).calibrate || DatasetToolsFor(action).map)
    throw std::runtime_error("Local files take precedence over sample metadata and IMU availability.");
  local.scans = 2;
  local.paired_frames = 1;
  if (!DatasetToolsFor(action).map || !DatasetToolsFor(action).calibrate)
    throw std::runtime_error("Use the same calibration and map gates as the Scene sidebar.");

  action = {};
  action.row.sensors = SensorGroup::LidarOnly;
  lidar_viewer::ExampleDefinition one{}, many{};
  one.count = 1;
  many.archive = true;
  many.count = 1;
  many.scan_count = 10;
  action.row.example = &one;
  action.row.lengths = {&one, &many};
  if (DatasetToolsFor(action).map) throw std::runtime_error("A single scan cannot be mapped.");
  action.length = 1;
  const auto clip = DatasetToolsFor(action);
  if (!clip.map || clip.camera || clip.calibrate || !clip.lidar)
    throw std::runtime_error("Use the selected LiDAR clip's scan count, not its archive count.");
}

int main()
{
  CheckDatasetTools();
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

  namespace fs = std::filesystem;
  struct TempDir {
    fs::path root;
    ~TempDir() { std::error_code ec; fs::remove_all(root, ec); }
  } temp{fs::temp_directory_path() / ("mobius-queue-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};
  const auto path = temp.root / "dataset-downloads.json";
  lidar_viewer::ExampleDefinition short_clip{}, long_clip{};
  short_clip.id = "short";
  long_clip.id = "long";
  third.row.example = &short_clip;
  third.row.lengths = {&short_clip, &long_clip};
  third.row.source = "lidar-short";
  DownloadQueueFile file;
  file.Restore(path, {}, downloads);
  downloads.Add(first);
  downloads.StartNext();
  downloads.Add(second);
  downloads.Add(third);
  downloads.MoveNext(third.row.source);
  file.Sync(downloads);
  auto cached = third.row;
  cached.cached = true;
  cached.lengths = {&short_clip};
  auto remaining = third.row;
  remaining.example = &long_clip;
  remaining.source = "lidar-long";
  remaining.lengths = {&long_clip};
  DrivingDataCatalog catalog;
  catalog.entries = {second.row, cached, remaining, first.row};
  DatasetDownloads restored;
  DownloadQueueFile restart;
  restart.Restore(path, catalog, restored);
  restart.Restore(path, catalog, restored);
  if (!restored.Paused() || restored.Waiting() != 3 || restored.StartNext() ||
      restored.Summary()->item.row.source != first.row.source)
    throw std::runtime_error("Restoring the queue must not automatically use the network.");
  for (const auto& job : restored.Items())
    if (job.item.open_after) throw std::runtime_error("Resuming must keep the user in Scene.");
  restored.Resume();
  restored.StartNext()->phase = DownloadPhase::Stopping;
  restored.Remove(second.row.source);
  restart.Sync(restored);
  DatasetDownloads again;
  DownloadQueueFile saved;
  saved.Restore(path, catalog, again);
  if (again.Waiting() != 1 || again.Summary()->item.row.source != "lidar-long" || again.Summary()->item.length != 0)
    throw std::runtime_error("Keep the clip by ID after regrouping. Never restore cancelled or removed items.");
  again.Remove("lidar-long");
  saved.Sync(again);
  if (again.Paused() || !again.Add(first) || !again.StartNext())
    throw std::runtime_error("An emptied restored queue cannot block new downloads.");
  DatasetDownloads empty;
  DownloadQueueFile{}.Restore(path, catalog, empty);
  if (empty.Waiting()) throw std::runtime_error("An emptied queue must stay empty after restart.");
  std::ofstream(path) << R"({"version":1,"pending":["missing","lidar-short",false,"kradar","kradar","../file"]})";
  DownloadQueueFile{}.Restore(path, catalog, empty);
  if (empty.Waiting() != 1 || !empty.Find("kradar"))
    throw std::runtime_error("Only restore distinct known remote entries.");
  std::ofstream(path) << "{";
  DatasetDownloads corrupt;
  DownloadQueueFile{}.Restore(path, catalog, corrupt);
  if (corrupt.Waiting()) throw std::runtime_error("Ignore incomplete queue files.");
}

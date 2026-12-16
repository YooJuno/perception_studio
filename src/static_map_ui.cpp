#include "static_map_ui.hpp"
#include "av2_import_ui.hpp"
#include "static_map.hpp"
#include "mapping_canvas.hpp"
#include "object_gap_preview.hpp"
#include "gap_review_ui.hpp"
#include "object_alignment_ui.hpp"
#include "vehicle_revision.hpp"
#include "content_digest.hpp"
#include "perception/workspace.hpp"

#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/data_io.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <lidar_viewer/training_job.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <limits>
#include <map>
#include <utility>

namespace perception {
namespace {
namespace fs = std::filesystem;
namespace mapping = lidar_viewer::mapping;
namespace canvas = lidar_viewer::mapping_ui;
constexpr auto kTitle = "Static map and objects";
enum class PickInput { Tracks, Result, AnnotationDataset, AnnotationComparison, VehicleDraft };
lidar_viewer::FileDialog picker;
lidar_viewer::TrainingJob filtering;
lidar_viewer::TrainingJob auditing;
PickInput picking{};
std::future<MapPair> rebuilding;
std::shared_ptr<mapping::Progress> progress;
std::optional<StaticSceneSummary> summary;
std::optional<MapPair> result;
fs::path tracklets, runs, filtered;
std::string scene, error;
std::string profile;
std::future<std::vector<std::string>> reading_profiles;
std::future<fs::path> preparing_input;
std::vector<std::string> profiles;

void RefreshProfiles()
{
  profiles.clear();
  error.clear();
  if (!tracklets.empty())
    reading_profiles = std::async(std::launch::async, [file = tracklets, selected_scene = scene] {
      return TrackProfilesForScene(file, selected_scene);
    });
}
bool approved_only{}, show{}, accumulate_objects{}, can_audit{};
bool remove_object_ground{};
ImVec2 dialog_viewport_size{};
bool dialog_expanded{};
StaticMotionSettings motion;
fs::path annotation_dataset, audit_file, pending_audit;
std::string annotation_release;
nlohmann::json annotation_audit;
struct AnnotationComparison {
  fs::path file;
  nlohmann::json totals, instances, filter_settings;
};
std::optional<AnnotationComparison> annotation_comparison;
int annotation_table{};
float object_voxel = .03f, object_inset = .05f;
nlohmann::json object_report;
VehiclePicks vehicle_picks;
std::string object_digest;
fs::path vehicle_draft;
std::future<fs::path> saving_vehicle;
struct ObjectPurity {
  std::size_t evaluated{}, matching{}, ego{}, void_points{}, unknown{};
  std::string top_other_class{};
  std::size_t top_other_points{};
};
std::vector<std::optional<ObjectPurity>> object_purity;
std::array<char, 120> object_search{};
int object_index{}, observation_index{}, object_display = 1;
bool repeated_shape{}, has_gaps{};
struct ObjectPointSets {
  std::array<std::vector<Vec3>, 3> points;
  std::optional<ObjectAlignment> alignment;
  auto& operator[](std::size_t index) { return points.at(index); }
};
ObjectPointSets object_points;
std::future<ObjectPointSets> object_loading;
std::optional<ObjectGapPreview> object_gap;
canvas::MapView object_view;
float voxel = .4f;
int selected = 1, inspected{}, result_page{};
canvas::MapView view;

void FitBoth()
{
  std::vector<Vec3> bounds;
  bounds.reserve(result->maps[0].map.size() + result->maps[1].map.size());
  for (const auto& map : result->maps) bounds.insert(bounds.end(), map.map.begin(), map.map.end());
  view.Fit(bounds);
}

void Build()
{
  progress = std::make_shared<mapping::Progress>();
  try {
    rebuilding = std::async(std::launch::async, [capture = filtered, size = voxel, activity = progress] {
      return CompareStaticMaps(capture, size, *activity);
    });
  } catch (...) {
    progress.reset();
    throw;
  }
}

fs::path ObjectFile(const std::string& relative)
{
  const auto path = fs::u8path(relative);
  if (path.is_absolute() || path.empty()) throw std::runtime_error("Invalid object cloud path");
  for (const auto& part : path) if (part == "..") throw std::runtime_error("Invalid object cloud path");
  return filtered / path;
}

void LoadObjectPoints()
{
  const auto& track = object_report.at("tracks").at(object_index);
  const auto& row = track.at("observations").at(observation_index);
  if (object_display == 3 && !CanAlignVehicle(track)) object_display = 1;
  object_gap.reset();
  if (row.contains("visibility")) object_gap = ReadObjectGapPreview(row);
  else if (object_display == 2) object_display = 1;
  const auto accumulated = ObjectFile(track.at("cloud").get<std::string>());
  const auto single = row.value("points", 0) > 0 ? ObjectFile(row.at("cloud").get<std::string>()) : fs::path{};
  const auto repeat = track.contains("repeat_cloud") ? ObjectFile(track.at("repeat_cloud").get<std::string>()) : fs::path{};
  if (repeat.empty()) repeated_shape = false;
  const bool has_points = track.at("points").get<std::size_t>() > 0;
  object_points = {};
  const auto voxel = object_report.value("voxel_m", 0.);
  object_loading = std::async(std::launch::async, [accumulated, single, repeat, has_points, folder = filtered,
      vehicle = object_display == 3 ? track : nlohmann::json{}, voxel] {
    ObjectPointSets points;
    const std::array<fs::path, 3> paths{single, has_points ? accumulated : fs::path{}, repeat};
    for (std::size_t i = 0; i < paths.size(); ++i) {
      if (paths[i].empty()) continue;
      const auto frame = LoadFramePoints(FrameHandle{paths[i], InputFormat::Pcd});
      for (const auto& point : frame.points) points[i].push_back({point.x, point.y, point.z});
    }
    if (!vehicle.is_null()) points.alignment = AlignVehicle(folder, vehicle, voxel);
    return points;
  });
}

auto ObjectIdentity(const nlohmann::json& row)
{
  return std::array{row.at("scene").get<std::string>(), row.at("profile").get<std::string>(),
                    row.at("track_id").get<std::string>()};
}

std::size_t PurityCount(const nlohmann::json& row, const char* key)
{
  const auto& value = row.at(key);
  if (!value.is_number_unsigned() || value.get<std::uint64_t>() > std::numeric_limits<std::size_t>::max())
    throw std::runtime_error("Invalid point-purity count");
  return value.get<std::size_t>();
}

std::vector<std::optional<ObjectPurity>> ReadObjectPurity(const fs::path& file,
    std::string_view index_contents, const nlohmann::json& tracks)
{
  try {
    if (!fs::is_regular_file(file) || fs::file_size(file) > 32 * 1024 * 1024) return {};
    std::ifstream input(file, std::ios::binary);
    const auto report = nlohmann::json::parse(input);
    if (report.value("type", "") != "ObjectCloudSemanticPurity" || report.at("schema_version") != 1 ||
        !report.at("summary").is_object()) return {};
    const auto digest = ContentSha256(index_contents);
    const auto& rows = report.at("tracks");
    if (digest.empty() || report.at("source").at("index_sha256") != digest ||
        !rows.is_array() || rows.size() != tracks.size()) return {};
    std::map<std::array<std::string, 3>, std::size_t> indices;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
      if (!indices.emplace(ObjectIdentity(tracks[i]), i).second) return {};
    }
    std::vector<std::optional<ObjectPurity>> values(tracks.size());
    for (const auto& row : rows) {
      const auto found = indices.find(ObjectIdentity(row));
      if (found == indices.end() || values[found->second]) return {};
      const auto selected = PurityCount(row, "selected_points");
      ObjectPurity purity{PurityCount(row, "evaluated_points"), PurityCount(row, "matching_points"),
        PurityCount(row, "ego_points"), PurityCount(row, "void_points"), PurityCount(row, "unknown_points")};
      if (selected != tracks[found->second].at("measured_points") || purity.evaluated > selected ||
          purity.matching > purity.evaluated || purity.ego > purity.evaluated - purity.matching ||
          purity.void_points > selected - purity.evaluated ||
          purity.unknown != selected - purity.evaluated - purity.void_points) return {};
      if (const auto other = row.find("other_categories"); other != row.end() && other->is_object()) {
        for (auto category = other->begin(); category != other->end(); ++category) {
          const auto count = PurityCount(*other, category.key().c_str());
          if (count > purity.evaluated - purity.matching) return {};
          if (count > purity.top_other_points) {
            purity.top_other_class = category.key();
            purity.top_other_points = count;
          }
        }
      }
      values[found->second] = std::move(purity);
    }
    return values;
  } catch (const std::exception&) {
    return {};
  }
}

void ReadObjects(std::string_view selected_track = {}, std::string_view selected_frame = {})
{
  ResetGapReview();
  has_gaps = false;
  object_report = {};
  vehicle_picks.clear();
  vehicle_draft.clear();
  object_digest.clear();
  object_purity.clear();
  object_search.fill('\0');
  object_points = {};
  object_gap.reset();
  object_display = 1;
  repeated_shape = false;
  const auto path = filtered / "objects/index.json";
  if (!fs::is_regular_file(path)) {
    if (!selected_track.empty()) throw std::runtime_error("This result has no object cloud index");
    return;
  }
  const auto size = fs::file_size(path);
  if (size > 32 * 1024 * 1024) throw std::runtime_error("Object cloud index is too large");
  std::ifstream stream(path, std::ios::binary);
  std::string contents(static_cast<std::size_t>(size), '\0');
  if (!stream.read(contents.data(), static_cast<std::streamsize>(contents.size())) ||
      stream.peek() != std::istream::traits_type::eof()) throw std::runtime_error("Cannot read the object cloud index");
  auto report = nlohmann::json::parse(contents);
  if (report.value("type", "") != "ObjectClouds" || report.value("schema_version", 0) != 1 ||
      !report.at("tracks").is_array() || report.at("tracks").empty()) {
    throw std::runtime_error("Choose a reviewed object cloud result");
  }
  for (const auto& track : report.at("tracks")) {
    if (!track.at("observations").is_array() || track.at("observations").empty())
      throw std::runtime_error("An object cloud track has no observations");
    for (const auto& row : track.at("observations")) has_gaps |= row.contains("visibility");
  }
  object_purity = ReadObjectPurity(path.parent_path() / "point-purity.json", contents, report.at("tracks"));
  object_digest = ContentSha256(contents);
  object_report = std::move(report);
  object_index = observation_index = 0;
  const auto& tracks = object_report.at("tracks");
  if (!selected_track.empty()) {
    for (std::size_t i = 0; i < tracks.size(); ++i) {
      const auto& track = tracks[i];
      if (track.at("track_id").get_ref<const std::string&>() != selected_track) continue;
      if (selected_frame.empty() && CanAlignVehicle(track)) {
        object_index = static_cast<int>(i);
        object_display = 3;
        LoadObjectPoints();
        return;
      }
      const auto& rows = track.at("observations");
      for (std::size_t j = 0; j < rows.size(); ++j) {
        const auto& row = rows[j];
        if (row.at("frame").get_ref<const std::string&>() != selected_frame || !row.contains("visibility")) continue;
        object_index = static_cast<int>(i);
        observation_index = static_cast<int>(j);
        object_display = 2;
        LoadObjectPoints();
        return;
      }
    }
    if (selected_frame.empty()) throw std::runtime_error("Choose a vehicle track with at least three measured scans");
    throw std::runtime_error("This result has no ray evidence for the selected track and frame");
  }
  for (std::size_t i = 1; i < tracks.size(); ++i)
    if (tracks[i].at("points").get<std::size_t>() > tracks[object_index].at("points").get<std::size_t>())
      object_index = static_cast<int>(i);
  const auto& rows = tracks[object_index].at("observations");
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i].at("points").get<std::size_t>() == 0) continue;
    observation_index = static_cast<int>(i);
    break;
  }
  LoadObjectPoints();
}

nlohmann::json LoadAnnotationAudit(const fs::path& file)
{
  std::ifstream input(file);
  if (!input || fs::file_size(file) > 32 * 1024 * 1024) throw std::runtime_error("Cannot open the saved annotation evaluation");
  auto report = nlohmann::json::parse(input);
  if (report.value("type", "") != "StaticMapAnnotationAudit" || report.value("schema_version", 0) != 1 ||
      !report.at("frames").is_array() || !report.at("summary").is_object()) {
    throw std::runtime_error("Invalid nuScenes annotation evaluation");
  }
  if (report.contains("vehicle_alignment")) ValidateVehiclePoseAudit(report.at("vehicle_alignment"));
  return report;
}

void ReadAnnotationAudit(const fs::path& file)
{
  auto report = LoadAnnotationAudit(file);
  audit_file = file;
  annotation_audit = std::move(report);
  annotation_comparison.reset();
  annotation_table = 0;
}

bool IsAuditDigest(const nlohmann::json& value)
{
  if (!value.is_string()) return false;
  const auto& digest = value.get_ref<const std::string&>();
  return digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == std::string::npos;
}

void ReadAnnotationComparison(const fs::path& file)
{
  auto saved = LoadAnnotationAudit(file);
  const auto& current = annotation_audit;
  if (!current.value("dataset_only", false) || !saved.value("dataset_only", false) ||
      current.at("dataset_version") != saved.at("dataset_version") || current.at("scene") != saved.at("scene")) {
    throw std::runtime_error("Choose an audit from the same nuScenes release and scene selection");
  }
  const auto& reference = current.at("reference");
  const auto& other = saved.at("reference");
  const auto& tables = reference.at("tables_sha256");
  if (!tables.is_object() || tables.empty() || !std::all_of(tables.begin(), tables.end(), IsAuditDigest)) {
    throw std::runtime_error("The current audit has no verified annotation table hashes");
  }
  for (const auto* key : {"kind", "tables_sha256", "moving_attributes", "stationary_attributes"}) {
    if (reference.at(key) != other.at(key)) throw std::runtime_error("The saved audit uses different annotation tables or motion attributes");
  }

  const auto& frames = current.at("frames");
  const auto& saved_frames = saved.at("frames");
  if (frames.empty() || frames.size() != saved_frames.size()) throw std::runtime_error("The saved audit covers different source scans");
  std::map<std::string, const nlohmann::json*> source_scans;
  for (const auto& row : frames) {
    const auto& token = row.at("frame").get_ref<const std::string&>();
    if (token.empty() || !source_scans.emplace(token, &row).second || !IsAuditDigest(row.at("source_scan_sha256"))) {
      throw std::runtime_error("The current audit needs unique source scan tokens and verified scan hashes");
    }
  }
  constexpr std::array reference_counts{"source_points", "moving_box_points", "stationary_box_points",
                                        "unknown_box_points", "overlapping_boxes_points", "outside_boxes_points"};
  for (const auto& row : saved_frames) {
    const auto token = row.at("frame").get<std::string>();
    const auto match = source_scans.find(token);
    if (match == source_scans.end()) throw std::runtime_error("The saved audit has missing, repeated or different source scans");
    const auto& source = *match->second;
    for (const auto* key : {"scene", "sample_token", "timestamp_ns", "timestamp_domain", "source_scan_sha256", "reference_boxes"}) {
      if (source.at(key) != row.at(key)) throw std::runtime_error("The saved audit differs in source scan identity or annotations");
    }
    for (const auto* key : reference_counts) {
      if (source.at(key) != row.at(key)) throw std::runtime_error("The saved audit differs in source reference point counts");
    }
    source_scans.erase(match);
  }

  auto& totals = saved.at("summary");
  const auto& current_totals = current.at("summary");
  for (const auto* key : reference_counts) {
    if (totals.at(key) != current_totals.at(key)) throw std::runtime_error("The saved audit differs in source reference point totals");
  }
  for (const auto* group : {"moving_box", "stationary_box", "unknown_box", "overlapping_boxes", "outside_boxes"}) {
    const auto& count = totals.at(std::string("removed_") + group + "_points");
    const auto& limit = totals.at(std::string(group) + "_points");
    if (!count.is_number_unsigned() || count > limit) throw std::runtime_error("Invalid saved annotation removal totals");
  }
  for (const auto* key : {"moving_box_removal_rate", "stationary_box_retention_rate", "reference_coverage"}) {
    const auto& rate = totals.at(key);
    if (!rate.is_null() && (!rate.is_number() || rate < 0 || rate > 1)) throw std::runtime_error("Invalid saved annotation rate");
  }
  nlohmann::json instances;
  if (current.contains("instance_summary") && saved.contains("instance_summary")) {
    const auto& a = current.at("instance_summary");
    const auto& b = saved.at("instance_summary");
    const auto comparable = [&](const char* state, const char* metric) {
      const auto& first = a.at(state);
      const auto& second = b.at(state);
      const auto& mean = second.at(metric);
      return first.at("reference_instances") == second.at("reference_instances") &&
             first.at("measured_instances") == second.at("measured_instances") &&
             (mean.is_null() || (mean.is_number() && mean >= 0 && mean <= 1));
    };
    if (a.at("policy") == b.at("policy") && comparable("moving", "mean_instance_removal_rate") &&
        comparable("stationary", "mean_instance_retention_rate")) {
      instances = b;
    }
  }
  auto settings = saved.value("inputs", nlohmann::json::object()).value("filter_settings", nlohmann::json::object());
  annotation_comparison = AnnotationComparison{file, std::move(totals), std::move(instances), std::move(settings)};
}

void ReadAnnotationContext()
{
  annotation_audit = {};
  annotation_comparison.reset();
  audit_file.clear();
  annotation_dataset.clear();
  annotation_release.clear();
  can_audit = false;
  std::ifstream frames(filtered / "frames.jsonl");
  std::string first;
  if (!std::getline(frames, first)) return;
  can_audit = nlohmann::json::parse(first).value("dataset", "") == "nuscenes";
  if (!can_audit) return;
  std::ifstream import(summary->original.parent_path() / "import.json");
  if (import) {
    const auto record = nlohmann::json::parse(import, nullptr, false);
    if (record.is_object() && record.value("type", "") == "NuScenesImport") {
      const auto& source = record.at("source");
      annotation_dataset = fs::u8path(source.value("dataset", ""));
      annotation_release = source.value("release", "");
    }
  }
  const auto folder = filtered / "annotation-audit";
  std::error_code status;
  fs::path latest_file;
  fs::file_time_type latest{};
  for (const auto& run : fs::directory_iterator(folder, status)) {
    const auto file = run.path() / "result/report.json";
    std::error_code stamp_error;
    const auto stamp = fs::last_write_time(file, stamp_error);
    if (!stamp_error && (latest_file.empty() || stamp > latest)) {
      latest_file = file;
      latest = stamp;
    }
  }
  if (!latest_file.empty()) {
    try { ReadAnnotationAudit(latest_file); }
    catch (const std::exception& problem) { error = problem.what(); }
  }
}

void AuditAnnotations(const fs::path& dataset)
{
  pending_audit = StartStaticAnnotationAudit(auditing, filtered, dataset, annotation_release);
  error.clear();
}

fs::path StaticResultFolder(const fs::path& source)
{
  const auto path = fs::absolute(source);
  std::error_code status;
  if (fs::is_directory(path, status)) return path;
  if (path.filename() == "summary.json") return path.parent_path();
  if (path.filename() == "index.json" && path.parent_path().filename() == "objects")
    return path.parent_path().parent_path();
  return path;
}

void LoadStaticResult(const fs::path& source, std::string_view selected_track = {}, std::string_view selected_frame = {})
{
  const auto folder = StaticResultFolder(source);
  auto loaded = ReadStaticSceneSummary(folder);
  filtered = folder;
  summary = std::move(loaded);
  error.clear();
  result.reset();
  ReadObjects(selected_track, selected_frame);
  ReadAnnotationContext();
  result_page = object_report.is_null() ? 0 : selected_frame.empty() ? 1 : 3;
  if (summary->posed_frames >= 2) Build();
}

void Poll()
{
  if (reading_profiles.valid() && reading_profiles.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    profiles = reading_profiles.get();
    if (std::find(profiles.begin(), profiles.end(), profile) == profiles.end())
      profile = profiles.size() == 1 ? profiles.front() : std::string{};
  }
  if (saving_vehicle.valid() && saving_vehicle.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    vehicle_draft = saving_vehicle.get();
    vehicle_picks.clear();
    error.clear();
  }
  if (object_loading.valid() && object_loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    object_points = object_loading.get();
    std::vector<Vec3> bounds = object_points[1];
    bounds.insert(bounds.end(), object_points[0].begin(), object_points[0].end());
    if (object_gap) {
      const auto evidence = object_display == 2 ? object_gap->NearbyBounds() : object_gap->box;
      bounds.insert(bounds.end(), evidence.begin(), evidence.end());
    }
    object_view.Fit(bounds);
  }
  if (auto picked = picker.Poll()) {
    if (!picked->error.empty()) throw std::runtime_error(picked->error);
    if (!picked->path.empty()) {
      if (picking == PickInput::AnnotationDataset) {
        annotation_dataset = std::move(picked->path);
        AuditAnnotations(annotation_dataset);
      } else if (picking == PickInput::AnnotationComparison) {
        ReadAnnotationComparison(picked->path);
      } else if (picking == PickInput::VehicleDraft) {
        if (!fs::equivalent(picked->path.parent_path().parent_path(), filtered / "alignment-reviews"))
          throw std::runtime_error("Select a draft from this result's alignment-reviews folder");
        vehicle_draft = std::move(picked->path);
      } else if (picking == PickInput::Result) {
        LoadStaticResult(picked->path);
      } else {
        tracklets = std::move(picked->path);
        RefreshProfiles();
        accumulate_objects = tracklets.extension() == ".json";
        approved_only = false;
        motion.use_nuscenes_sweeps = false;
      }
      error.clear();
    }
  }
  if (filtering.Running()) {
    const bool cancelled = filtering.Stopping();
    filtering.Poll();
    if (!filtering.Running() && !cancelled) {
      if (filtering.ExitCode().value_or(1) != 0) {
        const auto log = filtering.LogTail(1200);
        throw std::runtime_error(log.empty() ? "Could not create the filtered recording" : log);
      }
      summary = ReadStaticSceneSummary(filtered);
      ReadObjects();
      result_page = object_report.is_null() ? 0 : 1;
      ReadAnnotationContext();
      if (summary->posed_frames >= 2) Build();
    }
  }
  if (auditing.Running()) {
    const bool cancelled = auditing.Stopping();
    auditing.Poll();
    if (!auditing.Running() && !cancelled) {
      if (auditing.ExitCode().value_or(1) != 0) {
        const auto log = auditing.LogTail(1200);
        throw std::runtime_error(log.empty() ? "The annotation evaluation failed" : log);
      }
      ReadAnnotationAudit(pending_audit);
    }
  }
  if (rebuilding.valid() && rebuilding.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    progress.reset();
    auto completed = rebuilding.get();
    if (!completed.directory.empty()) {
      result = std::move(completed);
      view = {};
      FitBoth();
    }
  }
}

void DrawInput(const std::shared_ptr<const PreparedSession>& recording, bool busy)
{
  const auto& session = *recording;
  const bool nu_scenes = HasNuScenesStaticScans(session, scene);
  const auto start = [&](const fs::path& input) {
    filtered = StartStaticScene(filtering, session, scene, input, profile, approved_only, runs,
                                motion, accumulate_objects, object_voxel, object_inset,
                                nu_scenes && accumulate_objects && !approved_only && remove_object_ground);
  };
  if (preparing_input.valid()) {
    if (preparing_input.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
      start(preparing_input.get());
    else ImGui::TextDisabled("Preparing a copy of the original tracks…");
    return;
  }
  if (filtering.Running()) return;
  ImGui::BeginDisabled(busy || filtering.Running() || rebuilding.valid() || object_loading.valid() ||
                       picker.Active() || reading_profiles.valid());
  const auto* name = Argoverse2RecordingName(scene);
  ImGui::TextUnformatted(name ? name : scene.c_str());
  const bool choose = ImGui::Button(tracklets.empty() ? "Choose track file…" : "Change tracks…");
  if (!tracklets.empty()) {
    ImGui::SameLine();
    ImGui::TextUnformatted(tracklets.filename().u8string().c_str());
    ImGui::SetItemTooltip("%s", tracklets.u8string().c_str());
  }
  if (reading_profiles.valid()) ImGui::TextDisabled("Reading tracker profiles…");
  if (profiles.size() > 1) {
    ImGui::SetNextItemWidth(260.f);
    if (ImGui::BeginCombo("Tracker profile", profile.empty() ? "Choose a profile" : profile.c_str())) {
      for (const auto& name : profiles)
        if (ImGui::Selectable(name.c_str(), name == profile)) profile = name;
      ImGui::EndCombo();
    }
  }
  const bool revision = tracklets.extension() == ".json";
  if (!profiles.empty()) {
    if (ImGui::Checkbox("Build object clouds and review gaps", &accumulate_objects) && accumulate_objects)
      motion.use_nuscenes_sweeps = false;
    if (!revision && accumulate_objects)
      ImGui::TextDisabled("Uses a separate copy. No detections will be approved.");
  }
  if (!profiles.empty() && ImGui::TreeNode("Map and filter settings")) {
    if (profiles.size() == 1) ImGui::TextDisabled("Profile   %s", profile.c_str());
    if (revision) ImGui::Checkbox("Approved detections only", &approved_only);
    if (accumulate_objects) {
      ImGui::SetNextItemWidth(150.f);
      ImGui::SliderFloat("Object voxel (m)", &object_voxel, .01f, .5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
      ImGui::SetNextItemWidth(150.f);
      ImGui::SliderFloat("Box inset (m)", &object_inset, 0.f, .5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
      if (nu_scenes && !approved_only) {
        ImGui::Checkbox("Remove road points from object crops", &remove_object_ground);
        ImGui::SetItemTooltip("LineFit ground removal near the bottom of unreviewed vehicle boxes.");
      }
    }
    ImGui::SetNextItemWidth(150.f);
    ImGui::SliderFloat("Map voxel (m)", &voxel, .2f, 2.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SetNextItemWidth(160.f);
    ImGui::InputDouble("Stationary speed (m/s)", &motion.stationary_m_s, .05, 0., "%.3f");
    ImGui::SetNextItemWidth(160.f);
    ImGui::InputDouble("Moving speed (m/s)", &motion.moving_m_s, .05, 0., "%.3f");
    ImGui::SetNextItemWidth(160.f);
    ImGui::InputDouble("Box padding (m)", &motion.padding_m, .05, 0., "%.3f");
    if (!accumulate_objects && nu_scenes && !NuScenesSweepDetectionRun(tracklets).empty())
      ImGui::Checkbox("Use measured nuScenes sweeps for motion", &motion.use_nuscenes_sweeps);
    ImGui::TreePop();
  }
  const bool valid_motion = motion.Valid();
  if (!valid_motion) ImGui::TextWrapped("In Map and filter settings, use increasing nonnegative speeds and nonnegative box padding.");
  ImGui::BeginDisabled(profiles.empty() || profile.empty() || !valid_motion);
  const bool run = PrimaryAction(accumulate_objects ? "Build map and objects" : "Create filtered recording");
  ImGui::EndDisabled();
  SameLineIfFits("Open saved result…");
  if (ImGui::Button("Open saved result…")) {
    picking = PickInput::Result;
    picker.OpenFile(runs);
  }
  ImGui::EndDisabled();
  if (choose) {
    picking = PickInput::Tracks;
    picker.OpenFile(tracklets.empty() ? session.manifest.parent_path() : tracklets.parent_path());
  }
  if (run) {
    error.clear();
    if (accumulate_objects && !revision)
      preparing_input = std::async(std::launch::async, SnapshotUnreviewedTracks, recording, tracklets, runs);
    else start(tracklets);
  }
}

std::string ObjectName(const nlohmann::json& track)
{
  auto name = track.at("scene").get<std::string>() + " / " + track.at("profile").get<std::string>() +
              " / " + track.at("track_id").get<std::string>();
  if (const auto classes = track.find("class_names"); classes != track.end() && classes->is_array() && !classes->empty()) {
    const char* separator = " · ";
    for (const auto& category : *classes) {
      if (!category.is_string()) continue;
      name += separator;
      name += category.get_ref<const std::string&>();
      separator = ", ";
    }
  }
  return name;
}

const char* ObjectObservationLabel(std::string_view status, std::string_view evidence)
{
  if (status == "measured") return "Measured scan";
  if (status == "ego_vehicle") return "Ego vehicle crop skipped";
  if (status == "empty") return "No returns inside crop";
  if (status == "rejected") return "Rejected crop";
  if (status == "unapproved") return "Crop awaits approval";
  if (evidence == "predicted_gap") return "Tracker prediction";
  if (evidence == "interpolated") return "Interpolated position";
  return "No measured returns";
}

bool DrawObjects(bool busy, void (*open_recording)(fs::path, std::string_view))
{
  ImGui::BeginDisabled(object_loading.valid());
  const auto& tracks = object_report.at("tracks");
  if (ImGui::BeginCombo("Object", ObjectName(tracks.at(object_index)).c_str())) {
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    ImGui::SetNextItemWidth(-1.f);
    ImGui::InputTextWithHint("##ObjectSearch", "Find a track or class", object_search.data(), object_search.size());
    ImGuiTextFilter filter(object_search.data());
    bool any = false;
    for (std::size_t i = 0; i < tracks.size(); ++i) {
      const auto name = ObjectName(tracks[i]);
      if (!filter.PassFilter(name.c_str())) continue;
      any = true;
      if (ImGui::Selectable(name.c_str(), object_index == static_cast<int>(i))) {
        object_index = static_cast<int>(i);
        observation_index = 0;
        LoadObjectPoints();
      }
    }
    if (!any) ImGui::TextDisabled("No matching tracks");
    ImGui::EndCombo();
  }
  const auto& track = tracks.at(object_index);
  const auto& observations = track.at("observations");
  const auto count = static_cast<int>(observations.size());
  if (object_display != 3 && count > 1) {
    auto scan = observation_index + 1;
    const auto format = "%d of " + std::to_string(count);
    ImGui::SetNextItemWidth(220.f);
    if (ImGui::SliderInt("Track scan", &scan, 1, count, format.c_str(), ImGuiSliderFlags_AlwaysClamp)) {
      observation_index = scan - 1;
      LoadObjectPoints();
    }
  } else if (count == 1) {
    ImGui::TextDisabled("1 track scan");
  }
  if (object_display != 3 && observations.at(observation_index).contains("visibility")) {
    SameLineIfFits("Review this gap");
    if (ImGui::SmallButton("Review this gap")) {
      ResetGapReview();
      result_page = 3;
    }
  }
  ImGui::RadioButton("Single scan", &object_display, 0);
  ImGui::SameLine();
  ImGui::RadioButton("Accumulated", &object_display, 1);
  if (CanAlignVehicle(track)) {
    SameLineIfFits("Vehicle alignment");
    if (ImGui::RadioButton("Vehicle alignment", &object_display, 3) && !object_points.alignment && !object_loading.valid())
      LoadObjectPoints();
    ImGui::SetItemTooltip("Compare earlier crops against the last measured scan without changing reviewed labels.");
  }
  if (object_gap) {
    SameLineIfFits("Ray evidence");
    ImGui::RadioButton("Ray evidence", &object_display, 2);
  }
  SameLineIfFits("Top view");
  if (ImGui::Checkbox("Top view", &object_view.top))
    object_view.Fit(object_display == 2 && object_gap ? object_gap->box : object_points[1]);
  if ((object_display == 1 || object_display == 2) && track.value("repeat_points", std::size_t{})) {
    SameLineIfFits("Seen in 2+ scans");
    ImGui::Checkbox("Seen in 2+ scans", &repeated_shape);
    if (const auto radius = object_report.value("repeat_support_radius_m", 0.); radius > 0.)
      ImGui::SetItemTooltip("Keeps geometry with another scan within %.0f mm.", 1000. * radius);
  }
  ImGui::EndDisabled();
  if (saving_vehicle.valid()) ImGui::TextDisabled("Checking selected vehicle corrections...");
  else if (!vehicle_picks.empty()) {
    if (ImGui::Button("Save draft")) {
      saving_vehicle = std::async(std::launch::async, SaveVehicleDraft, filtered, vehicle_picks, object_digest);
    }
    ImGui::SameLine();
    ImGui::Text("%zu selected across all tracks", vehicle_picks.size());
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear selection")) vehicle_picks.clear();
  } else if (!vehicle_draft.empty()) {
    ImGui::BeginDisabled(busy || TrackReviewBusy() || object_loading.valid() || progress || auditing.Running() || picker.Active());
    const bool open = ImGui::Button("Review saved corrections");
    SameLineIfFits("Compare effort");
    const bool compare = ImGui::Button("Compare effort");
    ImGui::SetItemTooltip("Edit original and proposed vehicle poses in two blind passes. Does not change the labels.");
    ImGui::EndDisabled();
    if (open || compare) {
      OpenVehicleDraft(vehicle_draft, compare);
      return true;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("%s", vehicle_draft.parent_path().filename().u8string().c_str());
    SameLineIfFits("Copy draft path");
    if (ImGui::SmallButton("Copy draft path")) ImGui::SetClipboardText(vehicle_draft.u8string().c_str());
  }
  if (object_display == 3 && vehicle_picks.empty() && !saving_vehicle.valid()) {
    if (!vehicle_draft.empty()) SameLineIfFits("Browse drafts...");
    ImGui::BeginDisabled(picker.Active());
    if (ImGui::SmallButton("Browse drafts...")) {
      picking = PickInput::VehicleDraft;
      picker.OpenFile(fs::is_directory(filtered / "alignment-reviews") ? filtered / "alignment-reviews" : filtered);
    }
    ImGui::EndDisabled();
  }
  if (object_display == 3) {
    if (object_loading.valid()) ImGui::TextDisabled("Aligning vehicle scans...");
    else if (object_points.alignment) DrawVehicleAlignment(*object_points.alignment, object_view, vehicle_picks, saving_vehicle.valid());
    return false;
  }
  const auto& observation = observations.at(observation_index);
  if (object_display == 0 && observations.at(observation_index).at("status") != "measured")
    ImGui::TextDisabled("%s", ObjectObservationLabel(observation.at("status").get_ref<const std::string&>(),
                         observation.at("evidence").get_ref<const std::string&>()));
  if (ImGui::TreeNode("Scan details")) {
    ImGui::Text("%zu measured returns from %zu scans · %zu accumulated voxels",
      track.at("measured_points").get<std::size_t>(), track.at("measured_scans").get<std::size_t>(),
      track.at("points").get<std::size_t>());
    if (static_cast<std::size_t>(object_index) < object_purity.size() && object_purity[object_index]) {
      const auto& purity = *object_purity[object_index];
      if (purity.evaluated) {
        ImGui::TextWrapped("Semantic purity %.1f%% | %zu ego returns",
          100. * purity.matching / purity.evaluated, purity.ego);
      } else ImGui::TextWrapped("Semantic purity unavailable (no labeled returns)");
      if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 32.f);
        ImGui::TextWrapped("nuScenes Panoptic labels · %zu of %zu labeled returns match their reported class",
          purity.matching, purity.evaluated);
        if (purity.top_other_points)
          ImGui::TextWrapped("Most common other label %s · %zu returns", purity.top_other_class.c_str(), purity.top_other_points);
        if (purity.void_points || purity.unknown)
          ImGui::TextWrapped("%zu void and %zu unknown returns excluded", purity.void_points, purity.unknown);
        if (const auto without_ego = purity.evaluated - purity.ego; purity.ego && without_ego)
          ImGui::Text("Purity excluding ego %.1f%% (%zu labeled returns)", 100. * purity.matching / without_ego, without_ego);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
      }
    }
    ImGui::TextUnformatted(ObjectObservationLabel(observation.at("status").get_ref<const std::string&>(),
      observation.at("evidence").get_ref<const std::string&>()));
    ImGui::SetItemTooltip("LiDAR frame %s", observation.at("frame").get_ref<const std::string&>().c_str());
    if (object_gap) {
      SameLineIfFits("Open source scan");
      ImGui::BeginDisabled(busy || object_loading.valid());
      const bool open = ImGui::SmallButton("Open source scan");
      ImGui::EndDisabled();
      if (open) {
        ImGui::TreePop();
        open_recording(summary->original, observation.at("frame").get_ref<const std::string&>());
        return true;
      }
    }
    if (observation.value("overlap_points", 0) > 0)
      ImGui::TextDisabled("%zu ambiguous overlapping returns excluded", observation.at("overlap_points").get<std::size_t>());
    if (const auto removed = observation.value("ground_points_removed", std::size_t{}))
      ImGui::TextDisabled("%zu ground-classified returns removed", removed);
    if (const auto check = track.find("held_out_shape"); check != track.end() && check->is_object() &&
        ImGui::TreeNode("Held-out scan check")) {
      const auto n = check->at("reference_voxels").get<std::size_t>();
      ImGui::TextDisabled("%zu test voxels · %.0f mm match radius", n, check->at("tolerance_m").get<double>() * 1000.);
      for (const auto* name : {"all_observed", "repeat_observed"}) {
        const auto& score = check->at(name);
        const auto label = std::string_view(name) == "all_observed" ? "All measured voxels" : "Seen in 2+ training scans";
        if (!score.is_null()) {
          ImGui::Text("%s · %zu / %zu matched · %.0f mm median", label, score.at("within_tolerance").get<std::size_t>(),
                      n, score.at("median_distance_m").get<double>() * 1000.);
        }
      }
      ImGui::BeginDisabled(busy || object_loading.valid());
      const bool open = ImGui::SmallButton("Open held-out scan");
      ImGui::EndDisabled();
      ImGui::TreePop();
      if (open) {
        ImGui::TreePop();
        open_recording(summary->original, check->at("frame").get_ref<const std::string&>());
        return true;
      }
    }
  ImGui::TreePop();
  }
  if (object_loading.valid()) ImGui::TextDisabled("Reading object clouds...");
  const auto& shape = object_points[repeated_shape ? 2 : 1];
  if (object_display == 2 && object_gap) {
    DrawObjectGapPreview(*object_gap, shape, object_view, inspected);
  } else {
    const mapping::MethodResult geometry{mapping::Method::Gicp, {}, {}};
    const auto& points = object_display == 0 ? object_points[0] : shape;
    canvas::DrawMap(object_view, geometry, geometry, {}, points, false, 0, 0, inspected, 1.f);
  }
  const auto file = repeated_shape ? "repeat_cloud" : "cloud";
  if (track.at("points").get<std::size_t>() && ImGui::SmallButton("Copy object PCD path"))
    ImGui::SetClipboardText(ObjectFile(track.at(file).get<std::string>()).u8string().c_str());
  return false;
}

struct AnnotationScanTarget {
  std::string_view frame;
  bool original{};
};

AnnotationScanTarget DrawMissedMovingObjects(const nlohmann::json& missed, float height, bool busy)
{
  AnnotationScanTarget target;
  const auto& cases = missed.at("cases");
  if (!ImGui::BeginTable("Moving objects with retained points", 4,
        ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp, {0, height})) return target;
  ImGui::TableSetupColumn("Object", ImGuiTableColumnFlags_WidthStretch);
  ImGui::TableSetupColumn("Left across scans");
  ImGui::TableSetupColumn("Left in selected scan");
  const auto& style = ImGui::GetStyle();
  const auto action_width = ImGui::CalcTextSize("Original").x + ImGui::CalcTextSize("Filtered").x +
                            4.f * style.FramePadding.x + style.ItemSpacing.x;
  ImGui::TableSetupColumn("Open scan", ImGuiTableColumnFlags_WidthFixed, action_width);
  ImGui::TableSetupScrollFreeze(0, 1);
  ImGui::TableHeadersRow();
  for (const auto& row : cases) {
    const auto& instance = row.at("instance_token").get_ref<const std::string&>();
    const auto& scan = row.at("scan");
    const auto& frame = scan.at("frame").get_ref<const std::string&>();
    const auto status = row.value("status", "") == "untouched" ? "Untouched" : "Partially removed";
    ImGui::PushID(instance.c_str());
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::Text("%s · %s", row.at("category").get_ref<const std::string&>().c_str(), status);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s · %s", row.at("scene").get_ref<const std::string&>().c_str(), instance.c_str());
    ImGui::TableSetColumnIndex(1);
    ImGui::Text("%zu / %zu", row.at("retained_points").get<std::size_t>(), row.at("reference_points").get<std::size_t>());
    ImGui::TableSetColumnIndex(2);
    ImGui::Text("%zu / %zu", scan.at("retained_points").get<std::size_t>(), scan.at("reference_points").get<std::size_t>());
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Scan %s", frame.c_str());
    ImGui::TableSetColumnIndex(3);
    ImGui::BeginDisabled(busy);
    if (ImGui::Button("Original")) target = {frame, true};
    SameLineIfFits("Filtered");
    if (ImGui::Button("Filtered")) target = {frame, false};
    ImGui::EndDisabled();
    ImGui::PopID();
  }
  ImGui::EndTable();
  return target;
}

bool DrawAnnotationAudit(bool busy, void (*open_recording)(fs::path, std::string_view))
{
  ImGui::TextWrapped("Score points inside exactly one official moving or stationary nuScenes object box.");
  ImGui::BeginDisabled(auditing.Running() || progress || picker.Active());
  const bool source_available = !annotation_dataset.empty() && fs::is_directory(annotation_dataset);
  const char* choose_folder = source_available ? "Choose dataset folder..." : "Choose nuScenes folder...";
  if (source_available) {
    if (PrimaryAction("Evaluate official boxes")) AuditAnnotations(annotation_dataset);
    SameLineIfFits(choose_folder);
  }
  if (ImGui::Button(choose_folder)) {
    picking = PickInput::AnnotationDataset;
    picker.OpenDirectory(source_available ? annotation_dataset : summary->original.parent_path());
  }
  ImGui::EndDisabled();
  if (auditing.Running()) {
    ImGui::TextDisabled("%s", auditing.Stopping() ? "Canceling evaluation..." : "Checking scan points against official boxes...");
    ImGui::SameLine();
    ImGui::BeginDisabled(auditing.Stopping());
    if (ImGui::Button("Cancel evaluation")) auditing.Cancel();
    ImGui::EndDisabled();
  }
  if (annotation_audit.is_null()) return false;

  const auto rate = [](const nlohmann::json& row, const char* key) {
    const auto& value = row.at(key);
    if (value.is_number()) ImGui::Text("%.2f%%", value.get<double>() * 100.);
    else ImGui::TextDisabled("—");
  };
  const auto& totals = annotation_audit.at("summary");
  const auto& scene_value = annotation_audit.at("scene");
  const auto scene_name = scene_value.is_string() ? scene_value.get<std::string>() : "Selected scenes";
  ImGui::Text("%s · %s · %zu evaluated scans", scene_name.c_str(),
    annotation_audit.at("dataset_version").get_ref<const std::string&>().c_str(), totals.at("frames").get<std::size_t>());
  if (annotation_audit.contains("vehicle_alignment")) {
    DrawVehiclePoseAudit(annotation_audit.at("vehicle_alignment"));
    if (const auto path = audit_file.parent_path() / "vehicle-alignment.json"; fs::is_regular_file(path)) {
      if (ImGui::SmallButton("Copy vehicle report path")) ImGui::SetClipboardText(path.u8string().c_str());
    }
  }
  ImGui::BeginDisabled(busy || auditing.Running() || progress || picker.Active());
  if (ImGui::Button("Browse saved audit...")) {
    picking = PickInput::AnnotationComparison;
    picker.OpenFile(annotation_comparison ? annotation_comparison->file.parent_path() : audit_file.parent_path());
  }
  ImGui::EndDisabled();
  if (annotation_comparison) {
    SameLineIfFits("Clear comparison");
    if (ImGui::Button("Clear comparison")) annotation_comparison.reset();
  }
  const bool compare_instances = annotation_comparison && !annotation_comparison->instances.is_null();
  if (annotation_comparison) {
    const auto& comparison = *annotation_comparison;
    if (ImGui::BeginTable("Matched annotation audits", 3, ImGuiTableFlags_SizingStretchProp)) {
      ImGui::TableSetupColumn("Metric");
      ImGui::TableSetupColumn("A · Current");
      ImGui::TableSetupColumn("B · Saved");
      ImGui::TableHeadersRow();
      const auto compare_rate = [&](const char* label, const char* key, const nlohmann::json& a, const nlohmann::json& b) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(label);
        ImGui::TableSetColumnIndex(1); rate(a, key);
        ImGui::TableSetColumnIndex(2); rate(b, key);
      };
      compare_rate("Moving box removal", "moving_box_removal_rate", totals, comparison.totals);
      compare_rate("Stationary box retention", "stationary_box_retention_rate", totals, comparison.totals);
      compare_rate("Scored point coverage", "reference_coverage", totals, comparison.totals);
      const auto unscored = [](const nlohmann::json& counts) {
        return counts.at("removed_unknown_box_points").get<std::size_t>() +
          counts.at("removed_overlapping_boxes_points").get<std::size_t>() +
          counts.at("removed_outside_boxes_points").get<std::size_t>();
      };
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted("Unscored removals");
      ImGui::TableSetColumnIndex(1); ImGui::Text("%zu", unscored(totals));
      ImGui::TableSetColumnIndex(2); ImGui::Text("%zu", unscored(comparison.totals));
      if (compare_instances) {
        const auto& current_instances = annotation_audit.at("instance_summary");
        compare_rate("Mean moving removal per object", "mean_instance_removal_rate", current_instances.at("moving"), comparison.instances.at("moving"));
        compare_rate("Mean stationary retention per object", "mean_instance_retention_rate", current_instances.at("stationary"), comparison.instances.at("stationary"));
      }
      ImGui::EndTable();
    }
    ImGui::TextDisabled("Paired on %zu source scans and the same annotations", totals.at("frames").get<std::size_t>());
    if (ImGui::IsItemHovered()) {
      ImGui::BeginTooltip();
      const auto show_filter = [](const char* label, const nlohmann::json& settings) {
        if (settings.contains("moving_speed_m_s") && settings.at("moving_speed_m_s").is_number() &&
            settings.contains("padding_m") && settings.at("padding_m").is_number()) {
          const auto source = settings.value("motion_source", "") == "nuscenes_confirmed_measured_sweeps" ? "measured sweeps" : "keyframes";
          ImGui::Text("%s · %.2f m/s moving threshold · %.2f m box padding · %s", label,
            settings.at("moving_speed_m_s").get<double>(), settings.at("padding_m").get<double>(), source);
        }
      };
      show_filter("A", annotation_audit.value("inputs", nlohmann::json::object()).value("filter_settings", nlohmann::json::object()));
      show_filter("B", comparison.filter_settings);
      ImGui::TextUnformatted(comparison.file.u8string().c_str());
      ImGui::EndTooltip();
    }
  } else if (ImGui::BeginTable("Annotation totals", 3, ImGuiTableFlags_SizingStretchSame)) {
    ImGui::TableSetupColumn("Moving box removal");
    ImGui::TableSetupColumn("Stationary box retention");
    ImGui::TableSetupColumn("Point coverage by scored boxes");
    ImGui::TableHeadersRow();
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0); rate(totals, "moving_box_removal_rate");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%zu of %zu points removed", totals.at("removed_moving_box_points").get<std::size_t>(), totals.at("moving_box_points").get<std::size_t>());
    ImGui::TableSetColumnIndex(1); rate(totals, "stationary_box_retention_rate");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%zu of %zu points removed", totals.at("removed_stationary_box_points").get<std::size_t>(), totals.at("stationary_box_points").get<std::size_t>());
    ImGui::TableSetColumnIndex(2); rate(totals, "reference_coverage");
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("%zu source points. Removed without a scored box: %zu.",
      totals.at("source_points").get<std::size_t>(), totals.at("removed_unknown_box_points").get<std::size_t>() +
      totals.at("removed_overlapping_boxes_points").get<std::size_t>() + totals.at("removed_outside_boxes_points").get<std::size_t>());
    ImGui::EndTable();
  }
  const bool show_objects = annotation_audit.contains("instance_summary") && ImGui::TreeNode("Object-level results");
  if (show_objects) {
    const auto& instances = annotation_audit.at("instance_summary");
    const auto& moving = instances.at("moving");
    const auto& stationary = instances.at("stationary");
    if (compare_instances) {
      ImGui::Text("A · Moving objects untouched %zu / %zu", moving.at("zero_removal_instances").get<std::size_t>(),
        moving.at("measured_instances").get<std::size_t>());
    } else if (ImGui::BeginTable("Annotation instances", 3, ImGuiTableFlags_SizingStretchSame)) {
      ImGui::TableSetupColumn("Mean moving removal");
      ImGui::TableSetupColumn("Mean stationary retention");
      ImGui::TableSetupColumn("Moving objects untouched");
      ImGui::TableHeadersRow();
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0); rate(moving, "mean_instance_removal_rate");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%zu of %zu moving objects scored · %zu fully removed",
        moving.at("measured_instances").get<std::size_t>(), moving.at("reference_instances").get<std::size_t>(),
        moving.at("full_removal_instances").get<std::size_t>());
      ImGui::TableSetColumnIndex(1); rate(stationary, "mean_instance_retention_rate");
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("%zu of %zu stationary objects scored",
        stationary.at("measured_instances").get<std::size_t>(), stationary.at("reference_instances").get<std::size_t>());
      ImGui::TableSetColumnIndex(2);
      ImGui::Text("%zu / %zu", moving.at("zero_removal_instances").get<std::size_t>(),
        moving.at("measured_instances").get<std::size_t>());
      ImGui::EndTable();
    }
    ImGui::TextDisabled("Each object contributes equally within its annotated motion state.");
    if (ImGui::SmallButton("Copy object CSV path"))
      ImGui::SetClipboardText((audit_file.parent_path() / "instances.csv").u8string().c_str());
    ImGui::TreePop();
  }
  const auto instances = annotation_audit.find("instance_summary");
  const nlohmann::json* missed = nullptr;
  if (instances != annotation_audit.end() && instances->contains("missed_moving")) {
    const auto& index = instances->at("missed_moving");
    if (!index.at("cases").empty()) missed = &index;
  }
  if (missed) {
    ImGui::RadioButton("Scans", &annotation_table, 0);
    ImGui::SameLine();
    ImGui::RadioButton("Missed moving objects", &annotation_table, 1);
    if (annotation_table == 1) {
      ImGui::TextDisabled("%zu untouched · %zu partially removed · showing up to %zu per group by points left",
        missed->at("untouched_instances").get<std::size_t>(), missed->at("partial_instances").get<std::size_t>(),
        missed->at("limit_per_status").get<std::size_t>());
    }
  }
  AnnotationScanTarget target;
  const bool scan_busy = busy || auditing.Running() || progress;
  const float available = ImGui::GetContentRegionAvail().y - ImGui::GetFrameHeightWithSpacing() * (error.empty() ? 2.5f : 3.5f);
  const float scan_table_height = std::clamp(available, 80.f, show_objects ? 170.f : 235.f);
  if (missed && annotation_table == 1) {
    target = DrawMissedMovingObjects(*missed, scan_table_height, scan_busy);
  } else if (ImGui::BeginTable("Annotation results per scan", 5,
        ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp, {0, scan_table_height})) {
    for (const auto* title : {"Scan", "Moving removal", "Stationary retention", "Reference coverage", "Removed"})
      ImGui::TableSetupColumn(title);
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableHeadersRow();
    std::size_t index = 0;
    for (const auto& row : annotation_audit.at("frames")) {
      const auto& token = row.at("frame").get_ref<const std::string&>();
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      ImGui::BeginDisabled(scan_busy);
      if (ImGui::Selectable(std::to_string(++index).c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) target = {token, false};
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Open filtered scan %s", token.c_str());
      ImGui::EndDisabled();
      ImGui::TableSetColumnIndex(1); rate(row, "moving_box_removal_rate");
      ImGui::TableSetColumnIndex(2); rate(row, "stationary_box_retention_rate");
      ImGui::TableSetColumnIndex(3); rate(row, "reference_coverage");
      ImGui::TableSetColumnIndex(4); ImGui::Text("%zu", row.at("removed_points").get<std::size_t>());
    }
    ImGui::EndTable();
  }
  if (annotation_table == 0 && ImGui::SmallButton("Copy scan CSV path"))
    ImGui::SetClipboardText((audit_file.parent_path() / "frames.csv").u8string().c_str());
  if (target.frame.empty()) return false;
  open_recording(target.original ? summary->original : filtered, target.frame);
  return true;
}

void DrawResultTabs()
{
  if (!object_report.is_null() || can_audit) {
    ImGui::BeginDisabled(auditing.Running());
    const auto page = [&](const char* name, int value) {
      if (value != 0) SameLineIfFits(name);
      ImGui::PushStyleColor(ImGuiCol_Button, result_page == value ? ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive) : ImVec4{});
      if (ImGui::Button(name)) result_page = value;
      ImGui::PopStyleColor();
    };
    page("Maps", 0);
    if (!object_report.is_null()) {
      page("Object clouds", 1);
      if (has_gaps) page("Review gaps", 3);
    }
    if (can_audit) page("Annotation check", 2);
    ImGui::EndDisabled();
    if (!vehicle_picks.empty() && result_page != 1)
      ImGui::TextWrapped("Save or clear the selected corrections in Object clouds before opening another recording.");
    ImGui::Separator();
  }
}

bool DrawResult(bool busy, void (*open_recording)(fs::path, std::string_view))
{
  if (!object_report.is_null() || can_audit) {
    if (result_page == 3 && has_gaps && !object_report.is_null())
      return DrawGapReview(filtered, object_report.at("tracks"), object_digest, object_index, observation_index,
                           !busy,
                           summary->original, open_recording);
    if (result_page == 1) return DrawObjects(busy, open_recording);
    if (result_page == 2) return DrawAnnotationAudit(busy, open_recording);
  }
  if (!result) return false;
  ImGui::RadioButton("Original", &selected, 0);
  ImGui::SameLine();
  ImGui::RadioButton("Filtered", &selected, 1);
  ImGui::SameLine();
  if (ImGui::Checkbox("Top", &view.top)) FitBoth();
  ImGui::SameLine();
  if (ImGui::SmallButton("Fit both")) FitBoth();
  ImGui::SameLine();
  ImGui::TextDisabled("%zu shared scan poses", summary->posed_frames);
  const auto& map = result->maps[static_cast<std::size_t>(selected)];
  ImGui::Text("%zu map points", map.map.size());
  if (map.map_limit_reached) {
    ImGui::SameLine();
    ImGui::TextDisabled("Map voxel limit reached");
  }
  canvas::DrawMap(view, map, result->maps[0], {}, map.map, false, 0, 0, inspected, 1.f);
  if (ImGui::SmallButton("Copy PCD path")) {
    const auto path = result->directory / (selected == 0 ? "original.pcd" : "filtered.pcd");
    ImGui::SetClipboardText(path.u8string().c_str());
  }
  return false;
}
}

void OpenStaticResult(const fs::path& folder, std::string_view selected_track, std::string_view selected_frame)
{
  if (preparing_input.valid() || filtering.Running() || auditing.Running() || rebuilding.valid() || object_loading.valid() || saving_vehicle.valid())
    throw std::runtime_error("Wait for the current static background job");
  LoadStaticResult(folder, selected_track, selected_frame);
  show = true;
}

bool TryOpenStaticResult(const fs::path& source)
{
  std::error_code status;
  if (!fs::exists(source, status)) return false;
  const auto folder = StaticResultFolder(source);
  const auto summary_path = folder / "summary.json";
  if (!fs::is_regular_file(summary_path, status)) return false;
  if (fs::file_size(summary_path, status) > 32 * 1024 * 1024 || status) return false;
  std::ifstream input(summary_path);
  const auto report = nlohmann::json::parse(input, nullptr, false);
  if (!report.is_object() || !report.contains("type") || report.at("type") != "StaticScene") return false;
  OpenStaticResult(folder);
  return true;
}

void OpenStaticMap(std::string selected_scene, fs::path tracks, std::string_view selected_profile, fs::path location)
{
  scene = std::move(selected_scene);
  tracklets = std::move(tracks);
  runs = std::move(location);
  filtered.clear();
  vehicle_picks.clear();
  vehicle_draft.clear();
  error.clear();
  approved_only = false;
  motion = {};
  accumulate_objects = tracklets.extension() == ".json";
  remove_object_ground = false;
  object_report = {};
  object_purity.clear();
  annotation_audit = {};
  annotation_comparison.reset();
  can_audit = false;
  object_points = {};
  object_gap.reset();
  result_page = 0;
  profile = selected_profile;
  RefreshProfiles();
  summary.reset();
  result.reset();
  selected = 1;
  inspected = 0;
  show = true;
}

void DrawStaticMap(const std::shared_ptr<const PreparedSession>& session, bool busy,
                   void (*open_recording)(fs::path, std::string_view))
{
  const bool opening = std::exchange(show, false);
  if (opening) ImGui::OpenPopup(kTitle);
  if (!ImGui::IsPopupOpen(kTitle)) return;
  const auto* viewport = ImGui::GetMainViewport();
  const auto size = viewport->WorkSize;
  const bool viewport_changed = size.x != dialog_viewport_size.x || size.y != dialog_viewport_size.y;
  const ImVec2 limit{std::max(1.f, size.x - 24.f), std::max(1.f, size.y - 24.f)};
  const bool expanded = summary.has_value();
  const bool resize = opening || viewport_changed || expanded != dialog_expanded;
  if (resize) ImGui::SetNextWindowPos(viewport->GetWorkCenter(),ImGuiCond_Always,{.5f,.5f});
  if (expanded) {
    ImGui::SetNextWindowSizeConstraints({0.f,0.f},limit);
    ImGui::SetNextWindowSize({std::min(1030.f,limit.x),std::min(object_report.is_null() ? 680.f : 790.f,limit.y)},
                             resize ? ImGuiCond_Always : ImGuiCond_Appearing);
  } else {
    const float width = std::min(520.f,limit.x);
    ImGui::SetNextWindowSizeConstraints({width,0.f},{width,limit.y});
  }
  if (!ImGui::BeginPopupModal(kTitle,nullptr,expanded ? ImGuiWindowFlags_None : ImGuiWindowFlags_AlwaysAutoResize)) return;
  dialog_viewport_size = size;
  dialog_expanded = expanded;
  try {
    Poll();
    if (!summary && session) DrawInput(session, busy);
    if (filtering.Running()) {
      ImGui::TextDisabled("%s", filtering.Stopping() ? "Canceling..." : "Filtering moving-object points...");
      ImGui::BeginDisabled(filtering.Stopping());
      if (ImGui::Button("Cancel")) filtering.Cancel();
      ImGui::EndDisabled();
    }
    if (summary) DrawResultTabs();
    const bool cannot_leave = busy || !vehicle_picks.empty() || saving_vehicle.valid() ||
                              progress || object_loading.valid() || picker.Active();
    if (summary && (result_page == 0 || (object_report.is_null() && !can_audit))) {
      ImGui::Text("%zu points removed across %zu / %zu scans", summary->removed_points, summary->changed_scans, summary->frames);
      if (summary->motion_support_sweeps)
        ImGui::TextDisabled("Motion estimated with %zu measured sweeps", summary->motion_support_sweeps);
      if (summary->missing_geometry_or_pose)
        ImGui::TextDisabled("%zu observations skipped because the scan pose or LiDAR box is missing", summary->missing_geometry_or_pose);
      if (summary->posed_frames != summary->frames) ImGui::TextDisabled("%zu scans have a reference pose", summary->posed_frames);
      if (!filtering.Running() && !auditing.Running() && !progress) {
        ImGui::BeginDisabled(cannot_leave);
        const bool open = PrimaryAction("Open filtered session");
        ImGui::EndDisabled();
        if (open) {
          open_recording(filtered, {});
          ImGui::CloseCurrentPopup();
        }
      }
    }
    if (progress && result_page == 0) {
      const auto total = summary->posed_frames * 2;
      const auto count = progress->completed.load();
      ImGui::Text("Building maps from shared poses · %zu / %zu", count, total);
      ImGui::ProgressBar(static_cast<float>(count) / static_cast<float>(total));
      ImGui::BeginDisabled(progress->cancel.load() || count >= total);
      if (ImGui::Button("Cancel map build")) progress->cancel.store(true);
      ImGui::EndDisabled();
    }
    if ((result || !object_report.is_null() || can_audit) && DrawResult(cannot_leave, open_recording)) ImGui::CloseCurrentPopup();
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  ImGui::BeginDisabled(preparing_input.valid() || reading_profiles.valid() || filtering.Running() || auditing.Running() || progress || object_loading.valid() || saving_vehicle.valid());
  if (ImGui::Button(vehicle_picks.empty() ? "Close" : "Discard selection and close")) {
    picker.Cancel();
    ImGui::CloseCurrentPopup();
  }
  ImGui::EndDisabled();
  ImGui::EndPopup();
}
}

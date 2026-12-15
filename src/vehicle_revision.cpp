#include "vehicle_revision.hpp"
#include "object_alignment.hpp"

#include <openssl/evp.h>
#include <fstream>
#include <iostream>
#include <set>

namespace perception {
namespace {
using Json = nlohmann::json;
using Identity = std::array<std::string, 3>;

std::string ReadBytes(const fs::path& path, std::uintmax_t limit_mb = 128)
{
  if (fs::is_symlink(path) || !fs::is_regular_file(path) || fs::file_size(path) > limit_mb * 1024 * 1024)
    throw std::runtime_error("Missing or oversized vehicle review input: " + path.u8string());
  std::ifstream input(path, std::ios::binary);
  std::string contents(fs::file_size(path), '\0');
  if (!input.read(contents.data(), static_cast<std::streamsize>(contents.size())) ||
      input.peek() != std::istream::traits_type::eof()) throw std::runtime_error("Cannot read vehicle review input");
  return contents;
}

Identity Key(const Json& row)
{
  return {row.at("scene").get<std::string>(), row.at("profile").get<std::string>(), row.at("track_id").get<std::string>()};
}

VehiclePicks ParsePicks(const Json& rows, bool draft)
{
  VehiclePicks picks;
  if (!rows.is_array() || rows.empty()) throw std::runtime_error("Select at least one vehicle correction");
  for (const auto& row : rows) {
    const auto key = Key(row);
    VehicleFrame frame{key[0], key[1], key[2], row.at("frame").get<std::string>()};
    VehiclePick pick{row.at("method").get<std::string>(), {}};
    if (draft) pick.preview = row.at("corrected_from_crop");
    if ((!draft && row.size() != 5) || !picks.emplace(frame, pick).second)
      throw std::runtime_error("Expected one method per frame and no external transforms");
  }
  return picks;
}

Eigen::Isometry3d Transform(const Json& matrix)
{
  Eigen::Isometry3d delta;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) delta.matrix()(r,c) = matrix.at(r).at(c).get<double>();
  if (!delta.matrix().allFinite() || !delta.matrix().row(3).isApprox(Eigen::RowVector4d(0,0,0,1), 1e-8) ||
      !(delta.linear().transpose() * delta.linear()).isApprox(Eigen::Matrix3d::Identity(), 1e-6) ||
      delta.linear().determinant() < 0.) throw std::runtime_error("Invalid vehicle correction");
  return delta;
}

void CorrectBox(Json& box, const Json& matrix, const std::string& method)
{
  const auto delta = Transform(matrix);
  const auto [shift, angle] = VehicleDelta(matrix);
  if (shift > (method == "icp" ? .2 : .35) + 1e-8 || angle > (method == "icp" ? 7. : 24.1) ||
      (method == "oriented" && shift != 0.)) throw std::runtime_error("Vehicle correction outside fitting limits");
  const auto q = box.at("orientation_xyzw").get<std::array<double,4>>();
  const auto t = box.at("center_m").get<std::array<double,3>>();
  // A point in the original crop becomes delta * p. Its LiDAR coordinates
  // must stay fixed, so the new box pose is the old pose times inverse(delta).
  const Eigen::Quaterniond rotation(q[3], q[0], q[1], q[2]);
  const auto result = (rotation * Eigen::Quaterniond(delta.linear()).conjugate()).normalized();
  box["orientation_xyzw"] = {result.x(), result.y(), result.z(), result.w()};
  if (method != "oriented") {
    const Eigen::Vector3d center = Eigen::Map<const Eigen::Vector3d>(t.data()) - result * delta.translation();
    box["center_m"] = {center.x(), center.y(), center.z()};
  }
}

fs::path ReviewFolder(const fs::path& folder)
{
  const auto root = folder / "alignment-reviews";
  if (fs::is_symlink(root) || fs::is_symlink(folder / "objects"))
    throw std::runtime_error("Vehicle review folders must not be symbolic links");
  return root;
}

Json BuildDraft(const fs::path& folder, const VehiclePicks& picks, std::string_view expected_index,
                TrackReview& original)
{
  if (picks.empty()) throw std::runtime_error("Select at least one vehicle correction");
  const auto bytes = ReadBytes(folder / "objects/index.json", 32);
  const auto digest = IndexSha256(bytes);
  if (!expected_index.empty() && digest != expected_index) throw std::runtime_error("Object index changed. Reopen the result.");
  const auto index = Json::parse(bytes);
  if (index.at("type") != "ObjectClouds" || index.at("schema_version") != 1 ||
      index.at("track_revision") != "objects/tracks.json" || index.at("frame_id") != "object" ||
      index.at("units") != "meters" || !index.at("tracks").is_array())
    throw std::runtime_error("Expected reviewed metric object clouds");
  const auto path = folder / "objects/tracks.json";
  const auto source = ReadBytes(path);
  if (IndexSha256(source) != index.at("track_revision_sha256")) throw std::runtime_error("Parent track revision changed");
  auto document = Json::parse(source);
  const auto manifest = fs::u8path(index.at("source_recording").get<std::string>());
  if (document.at("units") != "meters" || document.at("frame_id") != "lidar_flu" ||
      document.at("version") != index.at("revision") || !document.at("accepted_labels").is_array() ||
      !fs::equivalent(manifest, fs::u8path(document.at("recording").get<std::string>())) ||
      IndexSha256(ReadBytes(manifest, 512)) != index.at("source_manifest_sha256"))
    throw std::runtime_error("Parent recording or revision does not match the object clouds");
  original = ReadTrackReview(std::make_shared<PreparedSession>(ReadPreparedSession(manifest)), path);
  std::map<Identity, const Json*> clouds;
  for (const auto& track : index.at("tracks"))
    if (!clouds.emplace(Key(track), &track).second) throw std::runtime_error("Duplicate vehicle track");
  Json changes = Json::array();
  for (auto& track : document.at("tracks")) {
    const auto key = Key(track);
    auto pick = picks.lower_bound({key[0], key[1], key[2], ""});
    if (pick == picks.end() || !std::equal(key.begin(), key.end(), pick->first.begin())) continue;
    if (!clouds.count(key) || track.value("source", "detector") != "detector")
      throw std::runtime_error("Only detector tracks in the object index may be corrected");
    const auto& cloud = *clouds.at(key);
    auto& observations = track.at("observations");
    const auto& crops = cloud.at("observations");
    if (observations.size() != crops.size()) throw std::runtime_error("Incomplete vehicle track");
    std::map<std::string, std::pair<Json*, const Json*>> editable;
    std::set<std::string> anchors;
    for (std::size_t i = 0; i < observations.size(); ++i) {
      auto& row = observations[i];
      const auto& crop = crops[i];
      for (const auto* field : {"frame", "timestamp_ns", "timestamp_domain", "class_name", "evidence", "state"})
        if (row.at(field) != crop.at(field)) throw std::runtime_error("Vehicle observations disagree with revision");
      if (row.contains("anchors"))
        for (const auto& anchor : row.at("anchors")) anchors.insert(anchor.at("frame").get<std::string>());
      if (crop.at("status") != "measured") continue;
      if (row.at("box_lidar") != crop.at("box_lidar")) throw std::runtime_error("Vehicle box changed since accumulation");
      if (row.at("state") == "unreviewed" && row.at("evidence") == "observed")
        editable.emplace(row.at("frame").get<std::string>(), std::make_pair(&row, &crop));
    }
    const auto report = AlignVehicle(folder, cloud, index.at("voxel_m").get<double>()).report;
    for (const auto& scan : report.at("scans")) {
      const auto frame = scan.at("frame").get<std::string>();
      const auto found = picks.find({key[0], key[1], key[2], frame});
      if (found == picks.end()) continue;
      const auto& choice = found->second;
      const auto* field = VehicleTransform(choice.method);
      if (!editable.count(frame) || anchors.count(frame) || !scan.contains(field))
        throw std::runtime_error("Frame is locked or has no eligible correction");
      const auto& matrix = scan.at(field);
      if (!choice.preview.is_null() && matrix != choice.preview)
        throw std::runtime_error("Correction changed. Reopen the result.");
      const auto [row, crop] = editable.at(frame);
      auto& box = row->at("box_lidar");
      const auto [shift, angle] = VehicleDelta(matrix);
      changes.push_back({{"scene", key[0]}, {"profile", key[1]}, {"track_id", key[2]}, {"frame", frame},
                         {"source_scan_sha256", crop->at("source_scan_sha256")},
                         {"method", choice.method}, {"before", box}, {"corrected_from_crop", matrix},
                         {"translation_m", shift}, {"rotation_deg", angle}, {"held_out", report.at("held_out")}});
      CorrectBox(box, matrix, choice.method);
    }
  }
  if (changes.size() != picks.size()) throw std::runtime_error("Unknown vehicle or ineligible frame, including held-out scans");
  document["vehicle_alignment"] = {{"parent_version", document.at("version")}, {"index_sha256", digest},
      {"parent_sha256", index.at("track_revision_sha256")}, {"changes", std::move(changes)}};
  return document;
}
}

std::string IndexSha256(std::string_view contents)
{
  std::array<unsigned char, EVP_MAX_MD_SIZE> bytes{};
  unsigned count{};
  if (EVP_Digest(contents.data(), contents.size(), bytes.data(), &count, EVP_sha256(), nullptr) != 1 || count != 32)
    throw std::runtime_error("SHA-256 unavailable");
  constexpr std::string_view digits = "0123456789abcdef";
  std::string hex(count * 2, '0');
  for (unsigned i = 0; i < count; ++i) {
    hex[2 * i] = digits[bytes[i] >> 4];
    hex[2 * i + 1] = digits[bytes[i] & 15];
  }
  return hex;
}

const char* VehicleTransform(std::string_view method)
{
  if (method == "icp") return "anchor_from_crop";
  if (method == "oriented") return "oriented_from_crop";
  if (method == "stationary") return "stationary_from_crop";
  throw std::runtime_error("Choose icp, oriented or stationary");
}

std::pair<double, double> VehicleDelta(const Json& matrix)
{
  const auto delta = Transform(matrix);
  return {delta.translation().norm(), Eigen::AngleAxisd(delta.linear()).angle() * 180. / kPi};
}

fs::path SaveVehicleDraft(const fs::path& folder, const VehiclePicks& picks, std::string_view expected_index)
{
  const auto root = ReviewFolder(folder);
  TrackReview original;
  return WriteVersionedReview(root, "tracks.json", BuildDraft(folder, picks, expected_index, original));
}

VehicleReview ReadVehicleDraft(const fs::path& path)
{
  const auto folder = path.parent_path().parent_path().parent_path();
  if (path.filename() != "tracks.json" || path.parent_path().parent_path() != ReviewFolder(folder) ||
      fs::is_symlink(path.parent_path())) throw std::runtime_error("Choose an alignment draft inside the object result");
  const auto contents = ReadBytes(path);
  const auto document = Json::parse(contents);
  const auto& meta = document.at("vehicle_alignment");
  const auto picks = ParsePicks(meta.at("changes"), true);
  TrackReview original;
  auto expected = BuildDraft(folder, picks, meta.at("index_sha256").get<std::string>(), original);
  expected["version"] = document.at("version");
  if (expected != document) throw std::runtime_error("Vehicle draft does not match the original proposals");
  VehicleReview result{ReadTrackReview(original.session, path), {}, path, IndexSha256(contents)};
  for (std::size_t i = 0; i < original.tracks.size(); ++i) {
    const auto& track = original.tracks[i];
    for (std::size_t j = 0; j < track.observations.size(); ++j) {
      const auto& row = track.observations[j];
      const auto& frame = original.session->frames.at(row.frame).token;
      const auto pick = picks.find({track.scene, track.profile, track.id, frame});
      if (pick == picks.end()) continue;
      const auto [shift, angle] = VehicleDelta(pick->second.preview);
      const auto& edit = meta.at("changes").at(result.changes.size());
      if (edit.at("frame") != frame || Key(edit) != Identity{track.scene, track.profile, track.id})
        throw std::runtime_error("Vehicle draft changed order");
      result.changes.push_back({{i,j}, row.box, pick->second.method, edit.at("source_scan_sha256"), shift, angle});
    }
  }
  if (result.changes.size() != picks.size()) throw std::runtime_error("Cannot locate the selected vehicle frames");
  return result;
}

fs::path ExportVehicleDecisions(const VehicleReview& review)
{
  const auto root = ReviewFolder(review.file.parent_path().parent_path().parent_path());
  const auto contents = ReadBytes(review.file);
  if (IndexSha256(contents) != review.digest) throw std::runtime_error("Draft changed during review");
  auto document = Json::parse(contents);
  auto& meta = document.at("vehicle_alignment");
  meta["draft_sha256"] = review.digest;
  meta["draft_version"] = document.at("version");
  std::size_t cursor = 0;
  std::size_t accepted = 0;
  double shift_sum = 0., angle_sum = 0.;
  Json methods = Json::object();
  for (auto& track : document.at("tracks")) {
    const auto key = Key(track);
    for (auto& row : track.at("observations")) {
      if (cursor >= review.changes.size()) break;
      auto& edit = meta.at("changes").at(cursor);
      if (Key(edit) != key || edit.at("frame") != row.at("frame")) continue;
      const auto decision = review.changes[cursor++].decision;
      if (decision == VehicleChange::Decision::Pending) throw std::runtime_error("Finish reviewing the selected frames");
      auto& method = methods[edit.at("method").get<std::string>()];
      if (method.is_null()) method = {{"accepted", 0}, {"kept", 0}};
      if (decision == VehicleChange::Decision::Restore) {
        row["box_lidar"] = edit.at("before");
        edit["decision"] = "restored";
        method["kept"] = method.at("kept").get<std::size_t>() + 1;
      } else {
        ++accepted;
        shift_sum += edit.at("translation_m").get<double>();
        angle_sum += edit.at("rotation_deg").get<double>();
        method["accepted"] = method.at("accepted").get<std::size_t>() + 1;
        row["state"] = "accepted";
        Json label = row;
        for (auto field : {"scene", "profile", "track_id"}) label[field] = track.at(field);
        document["accepted_labels"].push_back(std::move(label));
        edit["decision"] = "accepted";
      }
    }
  }
  if (cursor != review.changes.size()) throw std::runtime_error("Draft frames do not match the review");
  meta["summary"] = {{"reviewed", cursor}, {"accepted", accepted}, {"kept", cursor - accepted},
                     {"by_method", std::move(methods)}, {"total_center_change_m", shift_sum},
                     {"total_rotation_change_deg", angle_sum}};
  return WriteVersionedReview(root, "tracks.json", std::move(document));
}

int DraftVehicleCommand(const fs::path& folder, const fs::path& choices)
{
  const auto picks = ParsePicks(Json::parse(ReadBytes(choices, 8)), false);
  const auto path = SaveVehicleDraft(folder, picks, {});
  const auto review = ReadVehicleDraft(path);
  std::cout << Json{{"draft", path.u8string()}, {"changes", review.changes.size()}}.dump() << '\n';
  return 0;
}
}

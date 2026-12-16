#include "camera_image_labels.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
using FrameIndex = std::map<std::pair<std::string,std::string>,const SessionFrame*>;

bool SameCaptureTime(const Json& row, const char* time_key, const char* clock_key,
                     std::optional<std::int64_t> stamp, const std::string& clock)
{
  const auto time = row.value(time_key,Json(nullptr));
  const auto domain = row.value(clock_key,Json(nullptr));
  const bool same_time = stamp ? time.is_number_integer() && time == *stamp : time.is_null();
  return same_time && (domain.is_null() ? clock.empty() : domain == clock);
}

void CheckView(const Json& row, const SessionFrame& frame, const SessionCamera& camera,
               const std::filesystem::path& root)
{
  if (!camera.geometry || row.at("image_size") != camera.geometry->image_size ||
      (root / std::filesystem::u8path(row.at("image").get<std::string>())).lexically_normal() != camera.image ||
      !SameCaptureTime(row,"lidar_timestamp_ns","lidar_timestamp_domain",frame.timestamp_ns,frame.timestamp_domain) ||
      !SameCaptureTime(row,"camera_timestamp_ns","camera_timestamp_domain",camera.timestamp_ns,camera.timestamp_domain)) {
    throw std::runtime_error("Projected labels do not belong to this camera capture.");
  }
  if ((row.contains("intrinsics_row_major") && row.at("intrinsics_row_major") != camera.geometry->intrinsics) ||
      (row.contains("camera_from_lidar_row_major") && row.at("camera_from_lidar_row_major") != camera.geometry->camera_from_lidar)) {
    throw std::runtime_error("Camera calibration changed since these labels were projected.");
  }
}

std::vector<CameraImageLabel> ReadBoxes(const Json& boxes, const std::array<int,2>& size)
{
  if (!boxes.is_array()) throw std::runtime_error("Projected boxes must be a list.");
  std::vector<CameraImageLabel> result;
  result.reserve(boxes.size());
  for (const auto& box : boxes) {
    const auto& pixels = box.at("bbox_xyxy");
    if (!pixels.is_array() || pixels.size() != 4 ||
        !std::all_of(pixels.begin(),pixels.end(),[](const auto& value) { return value.is_number(); })) {
      throw std::runtime_error("Invalid projected box coordinates.");
    }
    CameraImageLabel label{box.at("id").get<std::string>(),box.at("class_name").get<std::string>(),
                           pixels.get<std::array<double,4>>()};
    const auto [x1,y1,x2,y2] = label.box;
    if (label.id.empty() || label.class_name.empty() ||
        !(x1 >= 0. && y1 >= 0. && x2 > x1 && y2 > y1 && x2 <= size[0] && y2 <= size[1])) {
      throw std::runtime_error("Projected box lies outside its image.");
    }
    result.push_back(std::move(label));
  }
  return result;
}

void AddView(CameraImageLabels& labels, const Json& row, const SessionFrame& frame,
             const std::filesystem::path& root)
{
  const auto channel = row.at("camera").get<std::string>();
  const auto camera = std::find_if(frame.cameras.begin(),frame.cameras.end(),[&](const auto& entry) {
    return entry.channel == channel;
  });
  if (camera == frame.cameras.end()) throw std::runtime_error("Projected label camera is absent from this frame.");
  CheckView(row,frame,*camera,root);
  const auto status = row.value("review_state","unreviewed");
  if (status != "unreviewed" && status != "accepted") throw std::runtime_error("Invalid projected label review state.");
  CameraImageLabelView view{status == "accepted",ReadBoxes(row.at("boxes"),camera->geometry->image_size)};
  if (!labels.emplace(CameraImageLabelKey{frame.scene,frame.token,channel},std::move(view)).second) {
    throw std::runtime_error("Repeated camera label view.");
  }
}

CameraImageLabels ReadReviewedBundleLabels(std::istream& stream, const PreparedSession& session)
{
  const auto bundle = Json::parse(stream);
  if (bundle.at("type") != "ReviewedSceneBundle" || bundle.at("schema_version") != 1) {
    throw std::runtime_error("Unsupported reviewed scene bundle.");
  }
  const auto root = session.manifest.parent_path();
  CameraImageLabels labels;
  for (const auto& frame : session.frames) {
    const auto file = SessionLabelDirectory(frame,root / "labels") / "cameras.json";
    std::ifstream source(file);
    if (!source) throw std::runtime_error("Cannot open the reviewed camera labels for frame " + frame.token);
    const auto views = Json::parse(source);
    if (!views.is_array()) throw std::runtime_error("Reviewed camera labels must be a list.");
    for (auto view : views) {
      view["camera"] = view.at("camera_id");
      view["camera_timestamp_ns"] = view.at("image_timestamp_ns");
      view["camera_timestamp_domain"] = view.at("image_timestamp_domain");
      view["lidar_timestamp_ns"] = frame.timestamp_ns ? Json(*frame.timestamp_ns) : Json(nullptr);
      view["lidar_timestamp_domain"] = frame.timestamp_domain;
      view["review_state"] = "accepted";
      AddView(labels,view,frame,root);
    }
  }
  return labels;
}
}

CameraImageLabels ReadCameraImageLabels(const std::filesystem::path& file, const PreparedSession& session)
{
  std::ifstream stream(file);
  if (!stream) throw std::runtime_error("Cannot open projected image labels.");
  if (file.filename() == "bundle.json") return ReadReviewedBundleLabels(stream,session);
  FrameIndex frames;
  for (const auto& frame : session.frames) frames.emplace(std::make_pair(frame.scene,frame.token),&frame);
  CameraImageLabels labels;
  std::string line;
  std::size_t line_number{};
  while (std::getline(stream,line)) {
    ++line_number;
    if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
    try {
      const auto row = Json::parse(line);
      if (row.at("type") != "CameraImageLabelProjection" || row.at("schema_version") != 1) {
        throw std::runtime_error("Unsupported projected label format.");
      }
      const auto scene = row.at("scene").get<std::string>();
      const auto token = row.at("frame").get<std::string>();
      const auto frame = frames.find({scene,token});
      if (frame == frames.end()) throw std::runtime_error("Projected labels refer to a frame outside this recording.");
      AddView(labels,row,*frame->second,session.manifest.parent_path());
    } catch (const std::exception& error) {
      throw std::runtime_error("Projected image labels line " + std::to_string(line_number) + ": " + error.what());
    }
  }
  if (stream.bad()) throw std::runtime_error("Cannot read the complete projected image labels.");
  return labels;
}
}

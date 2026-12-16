#include "camera_coco_export.hpp"

#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/settings_io.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace perception {
std::filesystem::path ExportCameraCoco(const PreparedSession& session, const CameraImageLabels& labels)
{
  namespace fs = std::filesystem;
  using Json = nlohmann::json;
  const bool approved_only = std::any_of(labels.begin(),labels.end(),[](const auto& view) { return view.second.approved; });
  std::map<std::string,std::size_t> categories;
  for (const auto& [key,view] : labels) {
    if (approved_only && !view.approved) continue;
    for (const auto& box : view.boxes) categories.try_emplace(box.class_name,0);
  }
  if (categories.empty()) throw std::runtime_error("This recording has no 2D labels to export.");

  Json category_rows = Json::array();
  for (auto& [name,id] : categories) {
    id = category_rows.size() + 1;
    category_rows.push_back({{"id",id},{"name",name}});
  }
  Json images = Json::array(), annotations = Json::array();
  const auto root = session.manifest.parent_path();
  const auto status = approved_only ? "accepted" : "unreviewed";
  for (const auto& frame : session.frames) {
    for (const auto& camera : frame.cameras) {
      const auto found = labels.find({frame.scene,frame.token,camera.channel});
      if (found == labels.end() || found->second.boxes.empty() || (approved_only && !found->second.approved)) continue;
      if (!camera.geometry || !fs::is_regular_file(camera.image)) {
        throw std::runtime_error("An image with exported labels is unavailable: " + camera.channel);
      }
      const auto image_path = fs::relative(camera.image,root);
      if (image_path.empty() || image_path.is_absolute() || *image_path.begin() == "..") {
        throw std::runtime_error("Export COCO from a recording that contains its camera images.");
      }
      const auto image_id = images.size() + 1;
      const auto [width,height] = camera.geometry->image_size;
      images.push_back({{"id",image_id},{"file_name",image_path.generic_u8string()},{"width",width},{"height",height},
                        {"scene",frame.scene},{"frame",frame.token},{"camera",camera.channel},{"review_state",status}});
      for (const auto& box : found->second.boxes) {
        const auto [x,y,right,bottom] = box.box;
        const auto box_width = right - x, box_height = bottom - y;
        annotations.push_back({{"id",annotations.size() + 1},{"image_id",image_id},
          {"category_id",categories.at(box.class_name)},{"bbox",{x,y,box_width,box_height}},
          {"area",box_width*box_height},{"iscrowd",0},{"source_3d_box_id",box.id},{"review_state",status}});
      }
    }
  }
  if (annotations.empty()) throw std::runtime_error("No labeled camera images could be exported.");

  const Json export_data{{"info",{{"description","LiDAR cuboids projected onto recorded camera images"},
      {"version","1"},{"review_state",status},{"coverage","positive_image_views_only"}}},
    {"licenses",Json::array()},{"images",std::move(images)},{"annotations",std::move(annotations)},
    {"categories",std::move(category_rows)}};
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto output = root / ("camera-labels-coco-" + std::to_string(stamp) + "-" +
                              std::to_string(lidar_viewer::ProcessId()) + ".json");
  lidar_viewer::settings::AtomicWriteText(output,export_data.dump(2) + "\n");
  return output;
}
}

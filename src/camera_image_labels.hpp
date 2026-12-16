#pragma once

#include "perception/session.hpp"

#include <map>
#include <tuple>

namespace perception {
struct CameraImageLabel {
  std::string id;
  std::string class_name;
  std::array<double,4> box;
};

struct CameraImageLabelView {
  bool approved;
  std::vector<CameraImageLabel> boxes;
};

using CameraImageLabelKey = std::tuple<std::string,std::string,std::string>;
using CameraImageLabels = std::map<CameraImageLabelKey,CameraImageLabelView>;

CameraImageLabels ReadCameraImageLabels(const std::filesystem::path& file, const PreparedSession& session);
}

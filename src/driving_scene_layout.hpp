#pragma once

#include <nlohmann/json.hpp>
#include <optional>

namespace perception {

enum class ScenePane { Camera, Lidar, Scene3D };

struct ScenePanes {
  bool camera{true}, lidar{true}, scene{};

  int Count() const { return int(camera) + int(lidar) + int(scene); }

  bool Visible(ScenePane pane) const
  {
    return pane == ScenePane::Camera ? camera : pane == ScenePane::Lidar ? lidar : scene;
  }

  static ScenePanes Only(ScenePane pane)
  {
    return {pane == ScenePane::Camera, pane == ScenePane::Lidar, pane == ScenePane::Scene3D};
  }

  bool Toggle(ScenePane pane)
  {
    if (Count() == 1 && Visible(pane)) return false;
    auto& visible = pane == ScenePane::Camera ? camera : pane == ScenePane::Lidar ? lidar : scene;
    visible = !visible;
    return true;
  }
};

// Persist explicit choices. A tool may reveal a pane temporarily and a single-sensor
// recording may restrict the layout, without overwriting the multi-sensor preference.
struct SceneLayout {
  ScenePanes panes;
  std::optional<float> sensor_width, sensor_height, pair_width, context_width, scene_height;

  ScenePanes ForSensors(bool camera, bool lidar) const
  {
    return camera && lidar ? panes : ScenePanes{camera, lidar, false};
  }

  nlohmann::json Save() const
  {
    nlohmann::json value{{"camera", panes.camera}, {"lidar", panes.lidar}, {"scene3d", panes.scene}};
    const auto put = [&](const char* key, std::optional<float> fraction) {
      if (fraction) value[key] = *fraction;
    };
    put("sensor_width", sensor_width);
    put("sensor_height", sensor_height);
    put("pair_width", pair_width);
    put("context_width", context_width);
    put("scene_height", scene_height);
    return value;
  }

  static SceneLayout Load(const nlohmann::json& value)
  {
    SceneLayout layout;
    if (!value.is_object()) return layout;
    const auto flag = [&](const char* key) { return value.contains(key) && value.at(key).is_boolean(); };
    if (flag("camera") && flag("lidar") && flag("scene3d")) {
      ScenePanes panes{value.at("camera").get<bool>(), value.at("lidar").get<bool>(), value.at("scene3d").get<bool>()};
      if (panes.Count()) layout.panes = panes;
    }
    const auto ratio = [&](const char* key) -> std::optional<float> {
      const auto it = value.find(key);
      if (it == value.end() || !it->is_number()) return {};
      const auto v = it->get<float>();
      return v > 0.f && v < 1.f ? std::optional<float>{v} : std::nullopt;
    };
    layout.sensor_width = ratio("sensor_width");
    layout.sensor_height = ratio("sensor_height");
    layout.pair_width = ratio("pair_width");
    layout.context_width = ratio("context_width");
    layout.scene_height = ratio("scene_height");
    return layout;
  }
};
}

#include "driving_live_lidar.hpp"

#include "lidar_viewer/config.hpp"
#include "lidar_viewer/platform.hpp"

#include <imgui.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace perception {
namespace {
using Model = lidar_viewer::DirectLidarModel;
constexpr std::array Models{
  Model::Auto, Model::HesaiXt32, Model::HesaiXt16, Model::HesaiXt32M2X, Model::HesaiAt128,
  Model::VelodyneVlp16, Model::VelodynePuckHiRes, Model::VelodyneHdl32e, Model::VelodyneVlp32c,
  Model::LivoxMid360, Model::OusterOs, Model::RobosenseM1, Model::RobosenseM2, Model::RobosenseM3
};

template<std::size_t N>
void InputSetting(const char* label, const char* id, std::string& value)
{
  ImGui::TextDisabled("%s", label);
  std::array<char, N> buffer{};
  std::snprintf(buffer.data(), buffer.size(), "%s", value.c_str());
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::InputText(id, buffer.data(), buffer.size())) value = buffer.data();
}

std::filesystem::path NewRecording(const std::filesystem::path& root)
{
  const auto now = std::chrono::system_clock::now();
  const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
  return root / ("lidar-" + std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
}
}

std::unique_ptr<lidar_viewer::LiveFrame> DrivingLiveLidar::TakeLatest()
{
  auto frame = frozen_ ? nullptr : session_.TakeLatest();
  has_frame_ |= bool(frame);
  return frame;
}

void DrivingLiveLidar::Disconnect()
{
  session_.Disconnect();
  frozen_ = has_frame_ = false;
}

void DrivingLiveLidar::DrawControls(const std::filesystem::path& recording_root)
{
  const auto stats = session_.Stats();
  if (!stats.connected) {
    if (lidar_viewer::LiveSession::Available()) {
      ImGui::SetNextItemWidth(-1.f);
      ImGui::Combo("##LiveSource", &source_, "Ethernet LiDAR\0ROS 2\0");
    }
    if (source_ == 0) {
      ImGui::TextDisabled("Ethernet LiDAR");
      ImGui::SetNextItemWidth(-1.f);
      if (ImGui::BeginCombo("##LiveSensor", model_ == 0 ? "Auto-detect" : lidar_viewer::DirectLidarModelName(Models[model_]))) {
        for (std::size_t i = 0; i < Models.size(); ++i)
          if (ImGui::Selectable(i == 0 ? "Auto-detect" : lidar_viewer::DirectLidarModelName(Models[i]),
                                model_ == static_cast<int>(i))) model_ = static_cast<int>(i);
        ImGui::EndCombo();
      }
      ImGui::TextDisabled("UDP port");
      ImGui::SetNextItemWidth(-1.f);
      ImGui::InputInt("##LivePort", &port_, 0);
      ImGui::SetItemTooltip("0 uses the model's default port.");
      if (ImGui::TreeNode("Connection settings")) {
        InputSetting<96>("Sensor IPv4", "##LiveAddress", direct_.sensor_ipv4);
        InputSetting<96>("Multicast IPv4", "##LiveMulticast", direct_.multicast_ipv4);
        ImGui::TextDisabled("Auxiliary port");
        ImGui::SetNextItemWidth(-1.f);
        ImGui::InputInt("##LiveAuxPort", &auxiliary_port_, 0);
        auto file = direct_.calibration_file.u8string();
        InputSetting<1024>("Calibration file", "##LiveCalibration", file);
        direct_.calibration_file = std::filesystem::u8path(file);
        ImGui::TreePop();
      }
    } else {
      InputSetting<256>("Point cloud topic", "##LivePointsTopic", ros_.points_topic);
      InputSetting<256>("IMU topic", "##LiveImuTopic", ros_.imu_topic);
    }
    if (ImGui::Button("Connect")) {
      try {
        error_.clear();
        if (source_ == 0) {
          if (port_ < 0 || port_ > 65535 || auxiliary_port_ < 0 || auxiliary_port_ > 65535)
            throw std::runtime_error("Ports must be between 0 and 65535.");
          auto options = direct_;
          options.model = Models[model_];
          options.udp_port = static_cast<std::uint16_t>(port_);
          options.auxiliary_port = static_cast<std::uint16_t>(auxiliary_port_);
          const auto path = options.calibration_file.u8string();
          if (path.rfind("~/", 0) == 0) options.calibration_file = lidar_viewer::UserHome() / std::filesystem::u8path(path.substr(2));
          session_.ConnectDirect(options);
        } else session_.Connect(ros_);
        frozen_ = has_frame_ = false;
      } catch (const std::exception& error) { error_ = error.what(); }
    }
  } else {
    ImGui::TextWrapped("%s", source_ != 0 ? ros_.points_topic.c_str() :
                       stats.sensor_model == Model::Auto ? "Waiting for LiDAR packets" :
                       lidar_viewer::DirectLidarModelName(stats.sensor_model));
    if (!stats.sensor_address.empty()) ImGui::TextDisabled("%s", stats.sensor_address.c_str());
    if (stats.clouds) ImGui::TextDisabled("%llu scans · %.1f Hz", static_cast<unsigned long long>(stats.clouds), stats.cloud_hz);
    else if (source_ == 0 && port_) ImGui::TextDisabled("Listening on UDP %d", port_);
    if (stats.imu_samples) ImGui::TextDisabled("%llu IMU messages", static_cast<unsigned long long>(stats.imu_samples));
    ImGui::BeginDisabled(!has_frame_);
    if (ImGui::Button(frozen_ ? "Resume display" : "Freeze display")) frozen_ = !frozen_;
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Freeze the Scene scan while the receiver continues.");
    if (stats.record_busy) {
      ImGui::BeginDisabled(stats.record_stopping);
      if (ImGui::Button(stats.record_stopping ? "Saving capture…" : "Stop recording")) session_.StopRecording();
      ImGui::EndDisabled();
      ImGui::TextDisabled("%llu messages saved", static_cast<unsigned long long>(stats.recorded_messages));
    } else {
      ImGui::BeginDisabled(recording_root.empty());
      if (ImGui::Button("Record raw data")) {
        try {
          error_.clear();
          session_.StartRecording(NewRecording(recording_root));
        } catch (const std::exception& error) { error_ = error.what(); }
      }
      ImGui::EndDisabled();
      ImGui::SetItemTooltip("Write the original sensor stream into %s", recording_root.u8string().c_str());
    }
    if (ImGui::SmallButton("Disconnect")) {
      Disconnect();
      error_.clear();
    }
  }
  if (!stats.record_busy && stats.recorded_messages && stats.record_error.empty() && !stats.recording_path.empty()) {
    ImGui::TextDisabled("Capture saved");
    ImGui::SetItemTooltip("%s", stats.recording_path.u8string().c_str());
    if (ImGui::SmallButton("Copy capture path")) ImGui::SetClipboardText(stats.recording_path.u8string().c_str());
  }
  const std::array<const std::string*, 4> messages{&error_, &stats.error, &stats.record_error, &stats.auxiliary_error};
  for (const auto* message : messages)
    if (!message->empty()) ImGui::TextWrapped("%s", message->c_str());
}
}

#pragma once

#include <cstddef>
#include <cstdint>

namespace perception {

enum class ParkingRecording { Data1, Data3 };

struct ParkingRecordingInfo {
  ParkingRecording recording;
  const char* id;
  const char* title;
  std::size_t frames;
  double seconds;
  std::uintmax_t download_bytes;
};

inline constexpr ParkingRecordingInfo ParkingRecordings[]{
    {ParkingRecording::Data1, "parkrecon3d-data1", "Data 1", 1426, 147., 385097605},
    {ParkingRecording::Data3, "parkrecon3d-data3", "Data 3", 1870, 188., 480164864},
};

inline constexpr const ParkingRecordingInfo& ParkingInfo(ParkingRecording recording)
{
  return ParkingRecordings[recording == ParkingRecording::Data1 ? 0 : 1];
}

}  // namespace perception

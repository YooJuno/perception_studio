#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace perception {
inline constexpr auto kPreparedImuFile = "timed-imu.tsv";
inline constexpr auto kImuFromLidarFile = "imu-from-lidar.txt";

inline std::filesystem::path PreparedTimingPath(std::filesystem::path scan)
{
  return scan.replace_extension(".times");
}

inline bool HasPreparedTiming(const std::filesystem::path& scan)
{
  std::error_code error;
  return std::filesystem::is_regular_file(PreparedTimingPath(scan), error);
}

struct PreparedScanTime {
  std::int64_t first_ns{};
  std::int64_t center_ns{};
  std::vector<std::uint32_t> offsets_ns;
};

template<class Unsigned>
Unsigned PreparedLittleEndian(const unsigned char* bytes)
{
  Unsigned value = 0;
  for (std::size_t i = 0; i < sizeof(value); ++i) value |= Unsigned(bytes[i]) << (i * 8);
  return value;
}

inline std::array<std::int64_t, 2> ReadPreparedTimeHeader(std::istream& stream)
{
  constexpr std::uint64_t limit = 4'000'000'000'000'000'000ULL;
  constexpr std::array<char, 8> expected{'S', 'C', 'A', 'N', 'T', 'I', 'M', 'E'};
  std::array<char, 8> signature{};
  std::array<unsigned char, 16> bytes{};
  if (!stream.read(signature.data(), signature.size()) || signature != expected ||
      !stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    throw std::runtime_error("Invalid prepared scan timestamp file");
  }
  const auto first = PreparedLittleEndian<std::uint64_t>(bytes.data());
  const auto center = PreparedLittleEndian<std::uint64_t>(bytes.data() + 8);
  if (first == 0 || center >= limit || center <= first || center - first >= 1'000'000'000ULL) {
    throw std::runtime_error("Invalid prepared scan time bounds");
  }
  return {static_cast<std::int64_t>(first), static_cast<std::int64_t>(center)};
}

inline PreparedScanTime ReadPreparedScanTime(const std::filesystem::path& scan, std::size_t point_count)
{
  const auto path = PreparedTimingPath(scan);
  if (point_count == 0 || point_count > 5'000'000 || std::filesystem::file_size(path) != 24 + point_count * 4) {
    throw std::runtime_error("Prepared scan point and timestamp counts differ");
  }
  std::ifstream stream(path, std::ios::binary);
  const auto [first, center] = ReadPreparedTimeHeader(stream);
  std::vector<unsigned char> bytes(point_count * 4);
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    throw std::runtime_error("Incomplete prepared point timestamps");
  }
  PreparedScanTime result{first, center, {}};
  result.offsets_ns.reserve(point_count);
  for (std::size_t i = 0; i < point_count; ++i) {
    const auto offset = PreparedLittleEndian<std::uint32_t>(bytes.data() + i * 4);
    if (offset >= 1'000'000'000U) throw std::runtime_error("Invalid prepared point timestamp");
    result.offsets_ns.push_back(offset);
  }
  const auto [low, high] = std::minmax_element(result.offsets_ns.begin(), result.offsets_ns.end());
  if (*low != 0 || *high <= center - first) throw std::runtime_error("Prepared timestamps do not span the scan midpoint");
  return result;
}
}

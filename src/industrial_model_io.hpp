#pragma once

#include "model_process.hpp"
#include <perception/industrial.hpp>

#include <array>
#include <cstdint>
#include <stdexcept>

namespace perception::industrial {
inline void SendModelJson(studio::runtime::ModelProcess& process, const Json& json)
{
  const auto value = json.dump();
  if (value.empty() || value.size() > 65'536) throw std::runtime_error("Invalid model request size");
  const auto size = static_cast<std::uint32_t>(value.size());
  const std::array<unsigned char, 4> header{static_cast<unsigned char>(size), static_cast<unsigned char>(size >> 8),
                                           static_cast<unsigned char>(size >> 16), static_cast<unsigned char>(size >> 24)};
  process.Write(header.data(), header.size());
  process.Write(value.data(), value.size());
}

inline Json ReceiveModelJson(studio::runtime::ModelProcess& process)
{
  std::array<unsigned char, 4> header{};
  process.Read(header.data(), header.size());
  const auto size = std::uint32_t(header[0]) | (std::uint32_t(header[1]) << 8) |
                    (std::uint32_t(header[2]) << 16) | (std::uint32_t(header[3]) << 24);
  if (size == 0 || size > 65'536) throw std::runtime_error("Invalid model reply size");
  std::string value(size, '\0');
  process.Read(value.data(), value.size());
  auto reply = Json::parse(value);
  if (reply.contains("error")) throw std::runtime_error(reply.at("error").get<std::string>());
  return reply;
}
}

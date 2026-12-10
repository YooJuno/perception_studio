#pragma once

#include "perception/workspace.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace perception {
struct SessionCamera {
  std::string channel;
  std::filesystem::path image;
  std::optional<std::int64_t> timestamp_ns;
  std::string timestamp_domain;
};

struct SessionFrame {
  std::string scene;
  std::string token;
  std::string dataset;
  std::filesystem::path scan;
  std::optional<std::int64_t> timestamp_ns;
  std::string timestamp_domain;
  std::vector<SessionCamera> cameras;
};

struct PreparedSession {
  std::filesystem::path manifest;
  std::vector<SessionFrame> frames;
};

PreparedSession ReadPreparedSession(const std::filesystem::path& source);
std::vector<std::string> SessionInput(const SessionFrame& frame, Workspace workspace,
                                      const std::filesystem::path& review_root = {});
void DrawSessionMenu(bool busy);
std::optional<Workspace> DrawSessionDialog(Workspace current, bool busy);
int MapPreparedSession(const std::vector<std::string>& args);
}

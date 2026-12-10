#pragma once

#include "perception/workspace.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace perception {
struct SessionCamera {
  std::string channel;
  std::filesystem::path image;
};

struct SessionFrame {
  std::string scene;
  std::string token;
  std::filesystem::path scan;
  std::vector<SessionCamera> cameras;
};

struct PreparedSession {
  std::filesystem::path manifest;
  std::vector<SessionFrame> frames;
};

PreparedSession ReadPreparedSession(const std::filesystem::path& source);
std::vector<std::string> SessionInput(const SessionFrame& frame, Workspace workspace);
void DrawSessionMenu(bool busy);
bool DrawSessionDialog(bool busy);
}

#include "perception/workspace.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

int RunVisionWorkspace(int argc, char** argv);
int RunLidarWorkspace(int argc, char** argv);

namespace {
using perception::Workspace;

void SetVisionStateDirectory()
{
#ifdef _WIN32
  if (_wgetenv(L"VISION_STUDIO_STATE_DIR")) return;
  if (const auto* path = _wgetenv(L"LOCALAPPDATA")) {
    const auto state = std::filesystem::path(path) / L"Vision Studio";
    _wputenv_s(L"VISION_STUDIO_STATE_DIR", state.c_str());
  }
#else
  if (std::getenv("VISION_STUDIO_STATE_DIR")) return;
  if (const auto* path = std::getenv("HOME")) {
#ifdef __APPLE__
    const auto state = std::filesystem::path(path) / "Library/Application Support/Vision Studio";
#else
    const auto* base = std::getenv("XDG_DATA_HOME");
    const auto state = base && std::filesystem::path(base).is_absolute()
      ? std::filesystem::path(base) / "vision-studio"
      : std::filesystem::path(path) / ".local/share/vision-studio";
#endif
    setenv("VISION_STUDIO_STATE_DIR", state.c_str(), 0);
  }
#endif
}

int Run(std::vector<std::string> args)
{
  auto workspace = Workspace::Vision;
  if (args.size() > 1) {
    const std::string_view mode = args[1];
    if (mode == "--help" || mode == "-h") {
      std::cout << "Perception Studio " PERCEPTION_VERSION "\n"
                << "Usage: perception_studio [vision|lidar] [workspace options]\n"
                << "Run either workspace with --help to list its options.\n";
      return 0;
    }
    if (mode == "--version") {
      std::cout << "Perception Studio " PERCEPTION_VERSION "\n";
      return 0;
    }
    if (mode == "lidar" || mode == "--benchmark-backend") workspace = Workspace::Lidar;
    else if (mode != "vision") {
      std::cerr << "Unknown workspace. Use vision or lidar.\n";
      return 2;
    }
    if (mode != "--benchmark-backend") args.erase(args.begin() + 1);
  }

  SetVisionStateDirectory();
  for (;;) {
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    const auto entry = workspace == Workspace::Vision ? RunVisionWorkspace : RunLidarWorkspace;
    const int status = entry(static_cast<int>(args.size()), argv.data());
    const auto next = perception::TakeNextWorkspace();
    if (status != 0 || !next) return status;
    workspace = *next;
    args.resize(1);
  }
}
}

int main(int argc, char** argv)
{
#ifdef _WIN32
  int count = 0;
  auto** wide = CommandLineToArgvW(GetCommandLineW(), &count);
  if (!wide) return 1;
  std::vector<std::string> args;
  for (int i = 0; i < count; ++i) args.push_back(std::filesystem::path(wide[i]).u8string());
  LocalFree(wide);
  return Run(std::move(args));
#else
  return Run(std::vector<std::string>(argv, argv + argc));
#endif
}

#include "perception/workspace.hpp"
#include "perception/loop_review.hpp"
#include "perception/mapping_review.hpp"
#include "perception/session.hpp"

#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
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

void InsertSessionInput(std::vector<std::string>& args, Workspace workspace)
{
  auto input = perception::WorkspaceSessionInput(workspace);
  args.insert(args.begin() + 1, input.begin(), input.end());
}

void OpenSessionArgument(std::vector<std::string>& args, Workspace workspace)
{
  if (args.size() < 2 || args[1] != "--session") return;
  if (args.size() < 3) throw std::runtime_error("--session needs a prepared recording directory or frames.jsonl");

  std::optional<std::size_t> frame;
  bool open_scene = false;
  std::filesystem::path review_root;
  std::filesystem::path mapping_report;
  std::size_t consumed = 3;
  while (consumed < args.size()) {
    const auto& option = args[consumed];
    if (option == "--session-scene") {
      if (workspace != Workspace::Lidar) throw std::runtime_error("Use --session-scene with the LiDAR workspace");
      open_scene = true;
      ++consumed;
      continue;
    }
    if (option != "--session-frame" && option != "--session-labels" && option != "--session-report") break;
    if (consumed + 1 >= args.size()) throw std::runtime_error("Missing value for " + option);
    const auto& value = args[consumed + 1];
    if (option == "--session-frame") {
      const auto end = value.data() + value.size();
      std::size_t number{};
      const auto result = std::from_chars(value.data(), end, number);
      if (result.ec != std::errc{} || result.ptr != end || number == 0) {
        throw std::runtime_error("--session-frame needs a positive frame number");
      }
      frame = number;
    } else if (option == "--session-report") {
      if (value.empty()) throw std::runtime_error("--session-report needs a mapping summary JSON");
      mapping_report = std::filesystem::u8path(value);
    } else {
      review_root = std::filesystem::absolute(std::filesystem::u8path(value));
    }
    consumed += 2;
  }
  auto session = perception::ReadPreparedSession(std::filesystem::u8path(args[2]));
  if (!mapping_report.empty()) {
    if (frame) throw std::runtime_error("Use --session-report or --session-frame to select a frame");
    const auto report = perception::ReadMappingReview(mapping_report, session);
    double highest_error = -1;
    for (const auto& method : report.methods) {
      for (const auto& row : method.frames) {
        if (row.position_error_m > highest_error) {
          highest_error = row.position_error_m;
          frame = row.index + 1;
        }
      }
    }
  }
  perception::SetPreparedSession(std::move(session), frame.value_or(1) - 1, std::move(review_root), open_scene);
  args.erase(args.begin() + 1, args.begin() + consumed);
  InsertSessionInput(args, workspace);
}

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
                << "       perception_studio [vision|lidar] --session PATH [--session-frame N | --session-report FILE] [--session-labels DIR]\n"
                << "       perception_studio lidar --session PATH --session-scene [--session-frame N]\n"
                << "       perception_studio lidar --map-session PATH --output DIR [--scene NAME] [--first N] [--last N] [--method ICP|GICP|NDT]\n"
                << "       perception_studio lidar --inspect-loop FILE\n"
                << "Run either workspace with --help to list its options.\n";
      return 0;
    }
    if (mode == "--version") {
      std::cout << "Perception Studio " PERCEPTION_VERSION "\n";
      return 0;
    }
    if (mode == "lidar" || mode == "--benchmark-backend") workspace = Workspace::Lidar;
    else if (mode != "vision" && mode != "--session") {
      std::cerr << "Unknown workspace. Use vision or lidar.\n";
      return 2;
    }
    if (mode == "vision" || mode == "lidar") args.erase(args.begin() + 1);
  }

  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--map-session") {
    return perception::MapPreparedSession(args);
  }
  if (workspace == Workspace::Lidar && args.size() > 1 && args[1] == "--inspect-loop") {
    if (args.size() != 3) throw std::runtime_error("--inspect-loop needs a loop review JSON report");
    const auto candidates = perception::ReadLoopReview(std::filesystem::u8path(args[2]));
    std::cout << "Loop candidates: " << candidates.size() << '\n';
    if (!candidates.empty()) {
      const auto& first = candidates.front();
      const auto scan = perception::BuildLoopOverlay(first);
      std::cout << "Anchor " << first.anchor.label << " | " << scan.anchor.points.size() << " points\n"
                << "Query " << first.query.label << " | " << scan.query.points.size() << " points\n"
                << "Query in anchor coordinates: " << scan.query.origin.x << ' ' << scan.query.origin.y << ' '
                << scan.query.origin.z << " m\n";
    }
    return 0;
  }
  OpenSessionArgument(args, workspace);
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
    InsertSessionInput(args, workspace);
  }
}
}

int main(int argc, char** argv) try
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
catch (const std::exception& error) {
  std::cerr << "Perception Studio: " << error.what() << '\n';
  return 1;
}

#include "perception/runtime_paths.hpp"

#include <cstdlib>

#ifdef __linux__
#include <lidar_viewer/platform.hpp>
#endif

namespace perception {
namespace {

const std::filesystem::path& PackageDirectory()
{
  static const auto directory = [] {
#ifdef __linux__
    const auto candidate = lidar_viewer::ExecutablePath().parent_path();
    std::error_code error;
    if (!candidate.empty() && std::filesystem::is_regular_file(candidate / "release.json", error))
      return candidate;
#endif
    return std::filesystem::path{};
  }();
  return directory;
}

} // namespace

const std::filesystem::path& ToolsDirectory()
{
  static const auto tools = PackageDirectory().empty()
    ? std::filesystem::u8path(PERCEPTION_SOURCE_TOOLS)
    : PackageDirectory() / "tools";
  return tools;
}

std::filesystem::path PythonExecutable()
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  if (configured && *configured) return std::filesystem::path(configured);
  if (!PackageDirectory().empty()) return PackageDirectory() / "runtime/bin/python3";
  return std::filesystem::u8path(PERCEPTION_BUILD_PYTHON);
}

} // namespace perception

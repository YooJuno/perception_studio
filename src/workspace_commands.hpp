#pragma once

#include <algorithm>
#include <cctype>
#include <string_view>

namespace perception {

enum class CommandGroup { Search, Scene, Datasets, Examples, Camera, Models, Analysis, Map, CameraMap, Research, Settings };

constexpr bool IncludesCommands(CommandGroup menu, CommandGroup section)
{
  return menu == CommandGroup::Search || menu == section ||
         (menu == CommandGroup::Datasets && section == CommandGroup::Examples) ||
         ((menu == CommandGroup::Map || menu == CommandGroup::Camera) && section == CommandGroup::CameraMap) ||
         ((menu == CommandGroup::Camera || menu == CommandGroup::Settings) && section == CommandGroup::Models);
}

// Request a menu at the last item's edge, or the centered command search.
void RequestCommands(CommandGroup group, bool from_rail = false);

enum class SceneCommand { Calibration, Evaluation, Alpamayo };
bool CanRunSceneCommand(SceneCommand command);
void RunSceneCommand(SceneCommand command);

// Every search word must occur, but the order and field do not matter.
inline bool CommandMatches(std::string_view query, std::string_view section,
                           std::string_view title, std::string_view description)
{
  while (!query.empty()) {
    const auto token = query.substr(0, query.find_first_of(" \t"));
    const auto contains = [&](std::string_view text) {
      return std::search(text.begin(), text.end(), token.begin(), token.end(),
        [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); }) != text.end();
    };
    if (!token.empty() && !contains(title) && !contains(section) && !contains(description)) return false;
    if (token.size() == query.size()) break;
    query.remove_prefix(token.size() + 1);
  }
  return true;
}

}

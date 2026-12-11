#include "loop_graph_worker.hpp"
#include "model_process.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace perception {
namespace {
std::filesystem::path Python()
{
#ifdef _WIN32
  const auto* configured = _wgetenv(L"VISION_STUDIO_PYTHON");
#else
  const auto* configured = std::getenv("VISION_STUDIO_PYTHON");
#endif
  return configured && *configured ? std::filesystem::path(configured) : std::filesystem::u8path(PERCEPTION_PYTHON);
}
}

LoopOptimizationResult RunLoopGraphTool(const char* script, const std::filesystem::path& source,
                                        const std::filesystem::path& runs, const char* output_directory,
                                        const std::vector<std::filesystem::path>& options)
{
  std::filesystem::create_directories(runs);
  std::size_t index = 1;
  auto run = runs / "run1";
  while (!std::filesystem::create_directory(run)) run = runs / ("run" + std::to_string(++index));
  const auto output = run / output_directory;
  std::vector<std::filesystem::path> args{"-u", std::filesystem::u8path(PERCEPTION_TOOLS) / script,
                                          source, "--output", output, "--worker"};
  args.insert(args.end(), options.begin(), options.end());
  studio::runtime::ModelProcess process;
  process.Open(Python(), args, run / "worker.log");
#ifndef _WIN32
  process.SetDeadline(std::chrono::seconds(180));
#endif
  std::array<unsigned char, 4> header;
  process.Read(header.data(), header.size());
  std::size_t length{};
  for (std::size_t i = 0; i < header.size(); ++i) length |= std::size_t(header[i]) << (i * 8);
  if (!length || length > 4'000'000) throw std::runtime_error("Invalid pose graph worker reply");
  std::string payload(length, '\0');
  process.Read(payload.data(), payload.size());
  auto report = nlohmann::json::parse(payload);
  if (report.contains("error")) throw std::runtime_error(report.at("error").get<std::string>());
  return {output, std::move(report)};
}

LoopOptimizationResult ReadStoredLoopGraph(const std::filesystem::path& filename,
                                           const std::filesystem::path& review, std::size_t approved)
{
  const auto summary = std::filesystem::canonical(filename);
  std::ifstream source(summary);
  if (!source || summary.filename() != "summary.json") throw std::runtime_error("Choose a pose graph summary.json");
  auto report = nlohmann::json::parse(source);
  if (report.value("type", "") != "LoopPoseGraph" || report.value("schema_version", 0) != 1) {
    throw std::runtime_error("Expected a saved pose graph summary");
  }
  const auto approved_source = std::filesystem::u8path(report.at("review").get<std::string>());
  if (std::filesystem::weakly_canonical(approved_source) != std::filesystem::weakly_canonical(review) ||
      report.at("approved_loops").get<std::size_t>() != approved) {
    throw std::runtime_error("The saved graph belongs to a different loop approval revision");
  }
  if (report.at("pose_count").get<std::size_t>() < 2 || !report.at("solver_success").is_boolean() ||
      !report.at("solver_message").is_string() || !report.at("trajectory_inputs").is_array() ||
      report.at("trajectory_inputs").empty() || !report.at("reference_position_checks").is_array()) {
    throw std::runtime_error("The saved graph summary is incomplete");
  }
  for (const char* field : {"initial_loop_errors", "optimized_loop_errors"}) {
    const auto& checks = report.at(field);
    if (!checks.is_array() || checks.size() != approved) throw std::runtime_error("Saved loop residuals are incomplete");
    for (const auto& check : checks) check.at("translation_m").get<double>();
  }
  for (const auto& check : report.at("reference_position_checks")) {
    check.at("scene").get<std::string>();
    check.at("matched_scans").get<std::size_t>();
    check.at("initialized_ape_rmse_m").get<double>();
    check.at("optimized_ape_rmse_m").get<double>();
  }
  report.erase("scan_poses");
  return {summary.parent_path(), std::move(report)};
}
}

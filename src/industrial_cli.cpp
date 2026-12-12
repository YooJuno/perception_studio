#include "industrial_segmentation.hpp"
#include "industrial_study.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>

namespace perception::industrial {
namespace {
int Number(const std::string& value)
{
  int number{};
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, number);
  if (parsed.ec != std::errc{} || parsed.ptr != end || number < 0) {
    throw std::runtime_error("Expected a nonnegative integer");
  }
  return number;
}

cv::Point Pixel(const std::string& value, const std::string& flag)
{
  const auto comma = value.find(',');
  if (comma == std::string::npos) throw std::runtime_error("Use " + flag + " X,Y");
  return {Number(value.substr(0, comma)), Number(value.substr(comma + 1))};
}

void Output(const Json& report, const std::filesystem::path& destination)
{
  if (!destination.empty()) SaveReport(destination, report);
  std::cout << report.dump(2) << '\n';
}
}

std::optional<int> RunCommand(const std::vector<std::string>& args)
{
  if (args.size() < 2) return std::nullopt;
  const bool job = args[1] == "--industrial-job";
  const bool bop = args[1] == "--bop";
  const bool exporting = args[1] == "--industrial-export";
  if (!job && !bop && !exporting) return std::nullopt;
  if (args.size() < 3) throw std::runtime_error("Provide an industrial job file or a BOP dataset folder");
  const auto path = std::filesystem::u8path(args[2]);
  int view = 0;
  std::optional<int> image, instance, candidate, model;
  std::optional<cv::Point> target_pixel, prompt_pixel;
  std::optional<MaskMethod> method;
  bool compare = false, foundationpose = false;
  std::filesystem::path destination, predictions;
  int rank = 0;
  for (std::size_t i = 3; i < args.size();) {
    const auto& flag = args[i++];
    if (bop && flag == "--compare") {
      compare = true;
      continue;
    }
    if (bop && flag == "--foundationpose") {
      foundationpose = true;
      continue;
    }
    if (i >= args.size()) throw std::runtime_error("Missing value for " + flag);
    const auto& value = args[i++];
    if (flag == "--output") destination = std::filesystem::u8path(value);
    else if (flag == "--foundationpose-backend") SetFoundationPoseBackend(value);
    else if (bop && flag == "--view") view = Number(value);
    else if (bop && flag == "--image") image = Number(value);
    else if (bop && flag == "--instance") instance = Number(value);
    else if (bop && flag == "--segmentation") method = ParseMaskMethod(value);
    else if (bop && flag == "--candidate") candidate = Number(value);
    else if (bop && flag == "--target-pixel") target_pixel = Pixel(value, flag);
    else if (bop && flag == "--prompt-pixel") prompt_pixel = Pixel(value, flag);
    else if (bop && flag == "--model") model = Number(value);
    else if (bop && flag == "--pose-csv") predictions = std::filesystem::u8path(value);
    else if (bop && flag == "--rank") rank = Number(value);
    else throw std::runtime_error("Unknown industrial option " + flag);
  }
  if (exporting) {
    if (destination.empty() || !std::filesystem::is_directory(destination))
      throw std::runtime_error("Use --industrial-export REPORT --output EXISTING_DIRECTORY");
    const auto report = ReadDatasetStudy(ReadJson(path), std::filesystem::absolute(path).parent_path());
    const auto completed = ExportDatasetStudy(report.report, destination);
    Output({{"report", (std::filesystem::u8path(completed.report.at("dataset_study").at("output").get<std::string>()) / "report.json").u8string()}}, {});
  } else if (job) {
    Output(RunJob(path).report, destination);
  } else {
    const auto dataset = OpenBop(path);
    if (prompt_pixel && (!method || !SupportsPointPrompts(*method) || target_pixel || compare)) {
      throw std::runtime_error("Use --prompt-pixel with --segmentation sam2.1-tiny or sam2.1-meta-tiny");
    }
    const bool selected = candidate || target_pixel || (prompt_pixel && foundationpose);
    if ((method && !image) || (compare && (!method || selected || model)) ||
        (selected && (!model || !method)) || (model && !selected && !prompt_pixel) ||
        (method && instance && !compare && !foundationpose)) {
      throw std::runtime_error("Use --segmentation with a frame and either --compare [--instance N] or --candidate N --model N");
    }
    if ((!predictions.empty() && (!image || method)) || (rank && predictions.empty())) {
      throw std::runtime_error("Use --pose-csv with a frame, optional reference instance and prediction rank");
    }
    if ((foundationpose && (!image || compare || !predictions.empty() || (method && !selected))) ||
        (target_pixel && (!foundationpose || candidate))) {
      throw std::runtime_error("Use --foundationpose with an annotated instance or with --segmentation, --model and one candidate or target pixel");
    }
    if (image) {
      if ((!method || compare) && !instance) {
        const auto options = BopInstances(dataset.views.at(view), *image);
        if (options.empty()) throw std::runtime_error("No visible object instances in this frame");
        instance = options.front().id;
      }
      if (foundationpose && !method) {
        Output(CompareFoundationPose(dataset, view, *image, *instance).report, destination);
      } else if (!predictions.empty()) {
        Output(ReviewBopPrediction(dataset, view, *image, *instance, predictions, rank).report, destination);
      } else if (!method) {
        Output(FitBop(dataset, view, *image, *instance).report, destination);
      } else {
        const auto automatic = prompt_pixel ? PromptBop(dataset, view, *image, *method, prompt_pixel, model) :
                                              SegmentBop(dataset, view, *image, *method);
        if (foundationpose) {
          std::optional<std::size_t> selection;
          if (target_pixel) {
            const cv::Rect bounds({0, 0}, automatic.depth.metres.size());
            if (!bounds.contains(*target_pixel)) throw std::runtime_error("Target pixel is outside the image");
            selection = CandidateAtPixel(automatic, *target_pixel);
          } else if (candidate) {
            selection = static_cast<std::size_t>(*candidate);
          } else if (!automatic.candidates.empty()) {
            selection = 0;
          }
          auto result = CompareFoundationPoseCandidate(dataset, view, *image, *model, automatic, selection, instance);
          if (target_pixel) result.report["target_pixel"] = {target_pixel->x, target_pixel->y};
          if (prompt_pixel) result.report["target_pixel"] = {prompt_pixel->x, prompt_pixel->y};
          Output(result.report, destination);
        } else if (compare) {
          Output(CompareBop(dataset, view, *image, *instance, automatic).report, destination);
        } else if (candidate) {
          Output(FitBopCandidate(dataset, view, *image, *model, automatic, *candidate).report, destination);
        } else {
          Output(DescribeMasks(automatic), destination);
        }
      }
    } else {
      Json entries = Json::array();
      for (std::size_t i = 0; i < dataset.views.size(); ++i) {
        const auto& entry = dataset.views[i];
        entries.push_back({{"view", i}, {"split", entry.scene.parent_path().filename().u8string()},
                           {"scene", entry.scene.filename().u8string()}, {"sensor", entry.sensor.empty() ? "default" : entry.sensor.substr(1)},
                           {"images", entry.images.size()}, {"first_image", entry.images.front()},
                           {"last_image", entry.images.back()}, {"image_ids", entry.images}});
      }
      Output(entries, destination);
    }
  }
  return 0;
}
}

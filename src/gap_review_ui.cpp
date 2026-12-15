#include "gap_review_ui.hpp"
#include "gap_reconstruction.hpp"
#include "object_gaps.hpp"
#include "object_gap_preview.hpp"
#include "perception/workspace.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <Eigen/Geometry>
#include <lidar_viewer/data_io.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>

namespace perception {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
namespace canvas = lidar_viewer::mapping_ui;

struct InstancePixel {
  GapPixel pixel;
  std::array<bool,2> matches;
};
constexpr ImU32 matched_color = IM_COL32(88,239,168,255);
constexpr ImU32 missed_color = IM_COL32(255,123,103,255);
constexpr ImU32 instance_color = IM_COL32(255,194,93,255);

struct Photo {
  cv::Mat pixels;
  std::string label;
  std::string channel;
  std::string message;
  double offset_ms{};
  GapPixels samples;
  std::vector<InstancePixel> instance;
  bool has_matches{}, has_instance{};
  std::vector<std::array<double, 4>> edges, estimated;
};
struct Context {
  std::array<Photo, 3> photos;
  std::vector<Vec3> shape;
  ObjectGapPreview preview;
  float side_yaw{};
};
struct Browser {
  std::optional<GapIndex> index;
  std::unique_ptr<GapReconstruction> recovery;
  std::future<GapIndex> preparing;
  std::future<Context> reading;
  std::optional<Context> data;
  std::vector<std::size_t> visible;
  int filter{}, position{}, inspected{};
  std::size_t row{};
  bool outline = true;
  int enlarged = -1;
  std::optional<std::size_t> oriented_run;
  std::string error;
  canvas::MapView view;
  std::array<std::unique_ptr<studio::render::Renderer>, 3> renderers;
  std::array<studio::render::Texture, 3> textures{};
} state;

Photo ReadPhoto(std::string label, const std::vector<GapImage>& options, const Json* gap = nullptr,
                const RebuiltGap* reconstruction = nullptr)
{
  Photo output;
  output.label = std::move(label);
  output.message = "No synchronized view";
  for (const auto& option : options) {
    try {
      if (!fs::is_regular_file(option.image) || fs::file_size(option.image) > 40'000'000) continue;
      std::ifstream input(option.image, std::ios::binary);
      const std::vector<unsigned char> encoded{std::istreambuf_iterator<char>(input), {}};
      if (encoded.empty()) continue;
      const auto image = cv::imdecode(encoded, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
      if (image.cols != option.dimensions[0] || image.rows != option.dimensions[1] || image.empty()) continue;
      auto box = option.projection.bounds;
      std::optional<BoxProjection> estimated;
      if (reconstruction) {
        estimated = ProjectReviewBox(reconstruction->box, {SessionCamera{}, option.geometry, "gap"});
        if (estimated) {
          for (int i = 0; i < 2; ++i) {
            box[i] = std::min(box[i],estimated->bounds[i]);
            box[i+2] = std::max(box[i+2],estimated->bounds[i+2]);
          }
        }
      }
      const double width = std::max({200., (box[2] - box[0]) * 1.8, (box[3] - box[1]) * 2.25});
      const int w = std::min(image.cols, int(std::ceil(width)));
      const int h = std::min(image.rows, int(std::ceil(width * .65)));
      const int x = std::clamp(int((box[0] + box[2] - w) / 2), 0, image.cols - w);
      const int y = std::clamp(int((box[1] + box[3] - h) / 2), 0, image.rows - h);
      cv::Mat crop = image(cv::Rect(x, y, w, h));
      if (w > 800) cv::resize(crop, crop, {800, std::max(1, 800 * h / w)}, 0, 0, cv::INTER_AREA);
      cv::cvtColor(crop, output.pixels, cv::COLOR_BGR2RGBA);
      for (const auto& e : option.projection.edges)
        output.edges.push_back({(e[0]-x)/w, (e[1]-y)/h, (e[2]-x)/w, (e[3]-y)/h});
      if (estimated)
        for (const auto& e : estimated->edges)
          output.estimated.push_back({(e[0]-x)/w, (e[1]-y)/h, (e[2]-x)/w, (e[3]-y)/h});
      if (gap) {
        output.samples = ProjectGapReturns(*gap, option);
        for (auto& group : output.samples)
          for (auto& point : group) point = {(point[0]-x)/w, (point[1]-y)/h};
      }
      if (gap && reconstruction && !reconstruction->reference.empty()) {
        output.has_instance = true;
        output.has_matches = !reconstruction->reference_matches.empty();
        std::vector<std::array<float,3>> local;
        local.reserve(reconstruction->reference.size());
        for (const auto& point : reconstruction->reference) local.push_back({point.x,point.y,point.z});
        const auto image_points = ProjectGapPoints(*gap, option, local);
        for (std::size_t j = 0; j < image_points.size(); ++j) {
          if (!image_points[j]) continue;
          const auto& uv = *image_points[j];
          const GapPixel pixel{(uv[0]-x)/w,(uv[1]-y)/h};
          if (pixel[0] < 0. || pixel[0] >= 1. || pixel[1] < 0. || pixel[1] >= 1.) continue;
          const auto matches = output.has_matches ? reconstruction->reference_matches[j] : std::array<bool,2>{};
          output.instance.push_back({pixel,matches});
        }
      }
      output.channel = option.channel;
      output.offset_ms = option.offset_ms;
      break;
    } catch (const std::exception&) {
      output.message = "Image unavailable";
    }
  }
  return output;
}

Context LoadContext(const fs::path& folder, Json track, GapRun run, std::size_t row, const GapIndex& index,
                    std::optional<RebuiltGap> reconstruction)
{
  Context result;
  const auto& rows = track.at("observations");
  result.preview = ReadObjectGapPreview(rows.at(row));
  // Place the sensor to the left so the depth ordering is visible across the wide canvas.
  const auto& box = rows.at(row).at("box_lidar");
  const auto center = box.at("center_m").get<std::array<double,3>>();
  const auto q = box.at("orientation_xyzw").get<std::array<double,4>>();
  const Eigen::Quaterniond rotation(q[3], q[0], q[1], q[2]);
  if (!std::isfinite(rotation.norm()) || std::abs(rotation.norm() - 1.) > 1e-5)
    throw std::runtime_error("Invalid box orientation");
  const Eigen::Vector3d ray = rotation.conjugate() * Eigen::Map<const Eigen::Vector3d>(center.data());
  result.side_yaw = static_cast<float>(std::atan2(ray.y(), -ray.x()));
  auto cameras = index.Cameras(track, row);
  result.photos[1] = ReadPhoto("Gap", cameras, &rows.at(row), reconstruction ? &*reconstruction : nullptr);
  const auto adjacent = [&](std::optional<std::size_t> neighbor, std::string label) {
    if (!neighbor) {
      Photo missing;
      missing.label = label;
      missing.message = "No adjacent measurement";
      return missing;
    }
    auto options = index.Cameras(track, *neighbor);
    const auto& channel = result.photos[1].channel;
    std::stable_partition(options.begin(), options.end(), [&](const auto& image) { return image.channel == channel; });
    const long double dt = static_cast<long double>(rows.at(*neighbor).at("timestamp_ns").get<std::int64_t>()) -
                             rows.at(row).at("timestamp_ns").get<std::int64_t>();
    label += "   " + std::to_string(std::llround(dt / 1e6L)) + " ms";
    return ReadPhoto(std::move(label), options);
  };
  result.photos[0] = adjacent(run.before, "Before");
  result.photos[2] = adjacent(run.after, "After");
  if (track.at("points") != 0) {
    const auto file = fs::u8path(track.at("cloud").get<std::string>());
    if (file.has_root_path() || file.empty() || file.lexically_normal() != file ||
        *file.begin() != "objects" || file.extension() != ".pcd" || fs::is_symlink(folder / file) ||
        fs::file_size(folder / file) > 128 * 1024 * 1024) throw std::runtime_error("Invalid gap object cloud");
    const auto frame = LoadFramePoints(FrameHandle{folder / file, InputFormat::Pcd});
    for (const auto& p : frame.points) result.shape.push_back({p.x, p.y, p.z});
  }
  return result;
}

const GapRun& Current()
{
  return state.index->runs.at(state.visible.at(state.position));
}

bool Matches(const GapRun& run, std::size_t row)
{
  const auto* frame = state.recovery->Find(run.track, row);
  if (!frame) return false;
  if (state.filter == 5) return frame->status != "id_change" && !frame->predicted.empty();
  if (state.filter == 6) return frame->status == "scored";
  if (state.filter == 7) return frame->status == "id_change";
  return frame->recovered_hits < frame->original_hits;
}

void Request(const Json& tracks, std::optional<std::size_t> selected = {})
{
  const auto& run = Current();
  const auto& track = tracks.at(run.track);
  state.row = selected.value_or(run.focus);
  if (!selected && state.filter == 3) {
    for (auto j = run.first; j <= run.last; ++j) {
      if (track.at("observations").at(j).at("visibility").at("status") == "through") {
        state.row = j;
        break;
      }
    }
  }
  if (!selected && state.filter >= 5)
    for (auto j = run.first; j <= run.last; ++j)
      if (Matches(run, j)) { state.row = j; break; }
  state.error.clear();
  state.data.reset();
  state.enlarged = -1;
  state.textures = {};
  std::optional<RebuiltGap> reconstruction;
  if (state.recovery) {
    const auto* frame = state.recovery->Find(run.track, state.row);
    if (frame && !frame->predicted.empty() && frame->status != "id_change") reconstruction = *frame;
  }
  state.reading = std::async(std::launch::async, LoadContext, state.index->session.manifest.parent_path(),
                             track, run, state.row, std::cref(*state.index), std::move(reconstruction));
}

void Filter(const Json& tracks, int track = -1, int row = -1)
{
  state.visible.clear();
  state.position = 0;
  std::optional<std::size_t> target;
  const auto& runs = state.index->runs;
  for (std::size_t i = 0; i < runs.size(); ++i) {
    const auto& run = runs[i];
    const auto& rows = tracks.at(run.track).at("observations");
    bool foreground = false, through = false, matched = false;
    for (auto j = run.first; j <= run.last; ++j) {
      const auto& kind = rows.at(j).at("visibility").at("status");
      if (state.filter >= 5) matched |= Matches(run, j);
      foreground |= kind == "foreground";
      through |= kind == "through";
    }
    if (state.filter >= 5 && !matched) continue;
    if ((state.filter == 1 && !foreground) || (state.filter == 2 && !run.Bracketed()) ||
        (state.filter == 3 && !through) || (state.filter == 4 && (foreground || through))) continue;
    if (track == int(run.track) && row >= int(run.first) && row <= int(run.last)) {
      state.position = static_cast<int>(state.visible.size());
      target = row;
    }
    state.visible.push_back(i);
  }
  if (!state.visible.empty()) Request(tracks, target);
}

void DrawPhoto(int i, float w, float h, bool comparing)
{
  const auto& photo = state.data->photos[i];
  const bool interpolated = comparing && i == 1 && !state.recovery->original_pose;
  const auto label = interpolated ? "Reconstructed" : comparing && i == 1 ? "Original pose" : photo.label;
  const int pose = interpolated ? 1 : 0;
  auto& texture = state.textures[i];
  if (!texture.handle && !photo.pixels.empty()) {
    auto& renderer = state.renderers[i];
    if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
    const auto& image = photo.pixels;
    texture = renderer->UploadImage({image.datastart, image.dataend}, image.cols, image.rows);
  }
  ImGui::BeginGroup();
  const bool compact = ImGui::CalcTextSize(label.c_str()).x + ImGui::GetStyle().ItemSpacing.x +
                       ImGui::CalcTextSize(photo.channel.c_str()).x > w;
  ImGui::TextUnformatted(label.c_str());
  if (texture.handle && compact)
    ImGui::SetItemTooltip("%s   %+.1f ms relative to LiDAR", photo.channel.c_str(), photo.offset_ms);
  if (texture.handle && !compact) {
    ImGui::SameLine();
    ImGui::TextDisabled("%s", photo.channel.c_str());
    ImGui::SetItemTooltip("Camera relative to LiDAR   %+.1f ms", photo.offset_ms);
  }
  const auto lo = ImGui::GetCursorScreenPos();
  const ImVec2 hi{lo.x + w, lo.y + h};
  ImGui::PushID(i);
  if (ImGui::InvisibleButton("##Gap image", {w,h}) && texture.handle)
    state.enlarged = state.enlarged == i ? -1 : i;
  ImGui::PopID();
  if (texture.handle && ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  auto* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(lo, hi, IM_COL32(19,26,35,255), 4.f);
  if (texture.handle) {
    const float scale = std::min(w / texture.width, h / texture.height);
    const float width = scale * texture.width, height = scale * texture.height;
    const auto project = [&](double x, double y) {
      return ImVec2{lo.x + .5f*(w-width) + float(x)*width, lo.y + .5f*(h-height) + float(y)*height};
    };
    draw->AddImage(ImTextureID(texture.handle), project(0,0), project(1,1));
    if (state.outline) {
      draw->PushClipRect(project(0,0), project(1,1), true);
      const auto color = i == 1 && !interpolated ? IM_COL32(255,181,72,255) : IM_COL32(80,237,197,255);
      for (const auto& line : (interpolated ? photo.estimated : photo.edges)) {
        const auto a = project(line[0],line[1]), b = project(line[2],line[3]);
        draw->AddLine(a,b,IM_COL32(0,0,0,155),3.f);
        draw->AddLine(a,b,color,1.4f);
      }
      constexpr ImU32 colors[]{IM_COL32(255,160,54,255), IM_COL32(88,239,168,255), IM_COL32(84,185,255,255)};
      for (int group = 0; !comparing && group < 3; ++group) {
        for (const auto& pixel : photo.samples[group]) {
          const auto pos = project(pixel[0], pixel[1]);
          draw->AddCircleFilled(pos, 2.5f, IM_COL32(0,0,0,215), 8);
          draw->AddCircleFilled(pos, 1.65f, colors[group], 8);
        }
      }
      if (comparing && i == 1) {
        for (const auto& point : photo.instance) {
          const auto pos = project(point.pixel[0], point.pixel[1]);
          const auto color = !photo.has_matches ? instance_color : point.matches[pose] ? matched_color : missed_color;
          draw->AddCircleFilled(pos, 3.f, IM_COL32(0,0,0,215), 8);
          draw->AddCircleFilled(pos, 2.f, color, 8);
        }
      }
      draw->PopClipRect();
    }
    if (comparing && i == 1 && state.outline && photo.has_instance) {
      if (photo.instance.empty()) ImGui::TextDisabled("No instance returns in this crop");
      else if (!photo.has_matches) {
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(instance_color), "%zu instance returns", photo.instance.size());
      } else {
        const auto hits = std::count_if(photo.instance.begin(), photo.instance.end(),
                                        [&](const auto& point) { return point.matches[pose]; });
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(matched_color), "%zu within 20 cm", std::size_t(hits));
        if (w >= 180.f) ImGui::SameLine();
        ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(missed_color), "%zu farther", photo.instance.size()-hits);
        ImGui::SetItemTooltip("Labeled LiDAR samples visible in this crop. The 3D score uses every measured point.");
      }
    }
  } else {
    draw->PushClipRect(lo, hi, true);
    draw->AddText(nullptr, 0.f, {lo.x+8,lo.y+h*.5f-12.f}, IM_COL32(173,185,199,255),
                  photo.message.c_str(), nullptr, std::max(1.f, w-16.f));
    draw->PopClipRect();
  }
  ImGui::EndGroup();
}
}

void ReleaseGapImages()
{
  state.textures = {};
  for (auto& renderer : state.renderers) renderer.reset();
}

void ResetGapReview()
{
  // The image reader borrows the immutable index until it returns.
  if (state.reading.valid()) state.reading.wait();
  if (state.recovery) state.recovery->job.Cancel();
  state = {};
}

bool DrawGapReview(const fs::path& folder, const Json& tracks, const std::string& digest, int track, int observation,
                   bool allow_open, const fs::path& source, void (*open_recording)(fs::path, std::string_view))
{
  using namespace std::chrono_literals;
  if (!state.index) {
    if (!state.preparing.valid()) state.preparing = std::async(std::launch::async, [folder, tracks] {
      return IndexObjectGaps(ReadPreparedSession(folder), tracks);
    });
    if (state.preparing.wait_for(0s) != std::future_status::ready) {
      ImGui::TextDisabled("Finding gaps…");
      return false;
    }
    try { state.index = state.preparing.get(); }
    catch (const std::exception& e) {
      state.index.emplace();
      state.error = e.what();
      return false;
    }
    if (std::any_of(state.index->runs.begin(), state.index->runs.end(), [](const auto& r){ return r.Bracketed(); })) {
      state.recovery = std::make_unique<GapReconstruction>();
      state.recovery->Restore(folder, *state.index, tracks, digest);
    }
    Filter(tracks, track, observation);
  }
  if (state.reading.valid() && state.reading.wait_for(0s) == std::future_status::ready) {
    try {
      state.data = state.reading.get();
      const auto run = state.visible.at(state.position);
      if (state.oriented_run != run) {
        state.view.yaw = state.data->side_yaw;
        state.view.pitch = .62f;
        state.oriented_run = run;
      }
      state.view.Fit(state.data->preview.NearbyBounds());
    } catch (const std::exception& e) { state.error = e.what(); }
  }
  ImGui::BeginDisabled(state.reading.valid());
  const float available = ImGui::GetContentRegionAvail().x;
  const bool compact = available < 690.f;
  auto* recovery = state.recovery.get();
  if (recovery && recovery->Controls(folder, *state.index, tracks, digest)) {
    const int active = state.visible.empty() ? -1 : int(Current().track);
    const auto* selected = active < 0 ? nullptr : recovery->Find(active, state.row);
    state.filter = selected ? 2 : 5;
    Filter(tracks, active, int(state.row));
    if (state.visible.empty()) {
      state.filter = 2;
      Filter(tracks);
    }
  }
  const char* options[] = {"All gaps", "Foreground blocks", "Before and after", "Rays through box", "Other gaps",
                           "Reconstructed", "ID verified", "ID changed", "Lower coverage"};
  ImGui::SetNextItemWidth(compact ? 170.f : 190.f);
  const int count = !recovery || recovery->frames.empty() ? 5 : recovery->verified ? 9 : 6;
  if (ImGui::Combo("##Filter", &state.filter, options, count)) {
    if (state.filter >= 5) recovery->show = true;
    Filter(tracks);
  }
  if (!state.visible.empty()) {
    if (available > 435.f) ImGui::SameLine();
    int position = state.position + 1;
    ImGui::SetNextItemWidth(compact ? 150.f : 198.f);
    const auto format = "Gap %d of " + std::to_string(state.visible.size());
    bool changed = ImGui::SliderInt("##Gap", &position, 1, int(state.visible.size()), format.c_str(), ImGuiSliderFlags_AlwaysClamp);
    ImGui::SameLine();
    if (ImGui::ArrowButton("##Previous gap", ImGuiDir_Left)) {
      position = position == 1 ? int(state.visible.size()) : position - 1;
      changed = true;
    }
    ImGui::SameLine();
    if (ImGui::ArrowButton("##Next gap", ImGuiDir_Right)) {
      position = position == int(state.visible.size()) ? 1 : position + 1;
      changed = true;
    }
    if (changed) {
      state.position = position - 1;
      Request(tracks);
    }
    const auto& run = Current();
    if (run.first != run.last) {
      const float width = compact ? 145.f : 178.f;
      if (ImGui::GetItemRectMax().x + width + ImGui::GetStyle().ItemSpacing.x <=
          ImGui::GetCursorScreenPos().x + available) ImGui::SameLine();
      ImGui::SetNextItemWidth(width);
      int frame = int(state.row - run.first + 1);
      const auto label = "Frame %d of " + std::to_string(run.last - run.first + 1);
      if (ImGui::SliderInt("##Gap frame", &frame, 1, int(run.last-run.first+1), label.c_str(), ImGuiSliderFlags_AlwaysClamp))
        Request(tracks, run.first + frame - 1);
    }
  }
  ImGui::EndDisabled();
  if (state.visible.empty()) {
    ImGui::TextWrapped("%s", state.error.empty() ? "No gaps match this filter." : state.error.c_str());
    return false;
  }
  if (state.reading.valid()) { ImGui::TextDisabled("Loading camera and LiDAR views…"); return false; }
  if (!state.error.empty()) { ImGui::TextWrapped("%s", state.error.c_str()); return false; }
  const auto& run = Current();
  const auto& current = tracks.at(run.track);
  const auto& row = current.at("observations").at(state.row);
  const auto& data = *state.data;
  const auto frame = state.index->Find(current, state.row);
  ImGui::AlignTextToFramePadding();
  ImGui::Text("%s #%s    ·    %s", row.at("class_name").get_ref<const std::string&>().c_str(),
              current.at("track_id").get_ref<const std::string&>().c_str(),
              row.at("evidence") == "predicted_gap" ? "Tracker prediction" :
              row.at("evidence") == "interpolated" ? "Interpolated box" : "Empty crop");
  if (frame) {
    ImGui::SameLine();
    ImGui::TextDisabled("Scan %zu", *frame + 1);
  }
  const bool show = recovery && recovery->show;
  const auto* rebuilt = show ? recovery->Find(run.track, state.row) : nullptr;
  const bool comparing = rebuilt && rebuilt->status != "id_change" && !rebuilt->predicted.empty();
  const bool photos = std::any_of(data.photos.begin(), data.photos.end(), [](const Photo& p) { return !p.pixels.empty(); });
  if (photos) {
    SameLineIfFits("Overlay");
    ImGui::Checkbox("Overlay", &state.outline);
  }
  if (comparing) {
    SameLineIfFits("Original pose");
    ImGui::Checkbox("Original pose", &recovery->original_pose);
    ImGui::SetItemTooltip("Switch the pose in the image and 3D view.");
  }
  if (frame && allow_open) {
    SameLineIfFits("Open source scan");
    if (ImGui::SmallButton("Open source scan")) {
      open_recording(source, row.at("frame").get_ref<const std::string&>());
      return true;
    }
  }
  if (photos && state.enlarged >= 0) {
    SameLineIfFits("All views");
    if (ImGui::Button("All views")) state.enlarged = -1;
    if (state.enlarged >= 0) {
      DrawPhoto(state.enlarged, std::max(1.f, ImGui::GetContentRegionAvail().x),
                std::clamp(ImGui::GetContentRegionAvail().y - 85.f, 160.f, 525.f), comparing);
      return false;
    }
  }
  if (photos) {
    const float w = std::max(1.f, (ImGui::GetContentRegionAvail().x - 2*ImGui::GetStyle().ItemSpacing.x)/3);
    const float h = std::clamp(std::min(w*.65f, ImGui::GetContentRegionAvail().y - 300.f), 85.f, 195.f);
    for (int i = 0; i < 3; ++i) {
      if (i) ImGui::SameLine();
      DrawPhoto(i, w, h, comparing);
    }
  }
  if (show) {
    const char* message = nullptr;
    if (!rebuilt) message = "Needs a measurement on both sides of the gap.";
    else if (rebuilt->status == "missing_pose") message = "Missing sensor pose at this scan.";
    else if (rebuilt->status == "class_change") message = "Object class changed across the gap.";
    else if (rebuilt->status == "uncertain") message = "No score. Too few points agree on the endpoint ID.";
    else if (rebuilt->status == "id_change") message = "Different objects before and after. Do not merge these crops.";
    else if (rebuilt->status == "no_returns") message = "No labeled returns for this object in the gap scan.";
    else if (rebuilt->status == "unverified") message = "Estimated from adjacent scans. Identity not verified.";
    if (message) ImGui::TextWrapped("%s", message);
  }
  static const std::vector<Vec3> empty;
  const bool different = rebuilt && (rebuilt->status == "id_change" || rebuilt->status == "class_change");
  DrawObjectGapPreview(data.preview, different ? empty : data.shape, state.view, state.inspected,
                       comparing ? rebuilt : nullptr, recovery ? &recovery->original_pose : nullptr);
  return false;
}
}

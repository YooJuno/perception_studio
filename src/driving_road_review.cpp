#include "driving_road_review.hpp"
#include "driving_sign_text.hpp"
#include "perception/runtime_paths.hpp"
#include "perception/workspace.hpp"

#include <imgui.h>
#include <lidar_viewer/platform.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace perception {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

void Require(bool ok)
{
  if (!ok) throw std::runtime_error("Road data does not match this recording or calibration.");
}

Json Read(const fs::path& file)
{
  Require(fs::file_size(file) <= 2 * 1024 * 1024);
  std::ifstream stream(file, std::ios::binary);
  return Json::parse(stream);
}

RoadObservation Decode(const Json& data, const SessionFrame& frame, std::size_t index, const std::string& channel)
{
  Require(data.at("type") == "RoadFrame" && data.at("schema_version") == 1 && data.at("scene") == frame.scene &&
          data.at("frame") == frame.token && data.at("index") == index && frame.timestamp_ns &&
          data.at("timestamp_ns") == *frame.timestamp_ns && data.at("camera") == channel);
  RoadObservation layer;
  layer.channel = channel;
  layer.available = data.at("available").get<bool>();
  if (!layer.available) return layer;
  const auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(),
                                   [&](const SessionCamera& item) { return item.channel == channel; });
  Require(camera != frame.cameras.end() && camera->geometry && camera->timestamp_ns &&
          data.at("camera_timestamp_ns") == *camera->timestamp_ns && data.at("image_size") == camera->geometry->image_size);
  const auto [w, h] = camera->geometry->image_size;
  layer.image_size = camera->geometry->image_size;
  const auto inside = [&](double u, double v) { return u >= 0 && u <= w && v >= 0 && v <= h; };
  const auto points = data.at("point_count").get<std::size_t>();
  layer.forward = data.at("lanes").get<bool>();
  Require(points <= 10'000'000 && data.at("objects").is_array() && data.at("objects").size() <= 48 &&
          data.at("markings").is_array() && data.at("markings").size() <= (layer.forward ? 32u : 0u));
  const auto& excluded = data.at("ground_signs");
  Require(excluded.is_array() && excluded.size() + data.at("objects").size() <= 48 &&
          (excluded.empty() || layer.forward));
  for (const auto& raw : excluded) {
    GroundSign sign;
    sign.bounds = raw.at("bounds").get<std::array<double,4>>();
    const auto& [x, y, r, b] = sign.bounds;
    sign.ground = raw.at("ground").get<std::size_t>();
    sign.returns = raw.at("returns").get<std::size_t>();
    sign.score = raw.at("score").get<double>();
    sign.spread = raw.at("spread_m").get<double>();
    sign.coverage = raw.at("coverage").get<double>();
    sign.road_share = raw.at("road_share").get<double>();
    Require(inside(x,y) && inside(r,b) && r > x && b > y && sign.score >= 0 && sign.score <= 1 &&
            sign.spread >= .45 && sign.spread <= 42. && sign.coverage >= .30 && sign.coverage <= 1. &&
            sign.road_share >= .5 && sign.road_share <= 1. && sign.ground >= 8 &&
            sign.ground <= sign.returns && sign.returns <= points && sign.ground >= .55 * sign.returns);
    layer.ground_signs.push_back(sign);
  }
  if (const auto cones = data.find("cones"); cones != data.end()) {
    Require(cones->is_array() && cones->size() <= 64);
    for (const auto& raw : *cones) {
      RoadCone cone;
      cone.bounds = raw.at("bounds").get<std::array<double, 4>>();
      const auto& [x, y, right, bottom] = cone.bounds;
      cone.score = raw.at("score").get<double>();
      cone.returns = raw.at("returns").get<std::size_t>();
      Require(raw.at("kind") == "cone" && inside(x,y) && inside(right,bottom) &&
              right > x && bottom > y && cone.score >= 0. && cone.score <= 1. && cone.returns <= points);
      if (raw.contains("range_m")) {
        cone.base = raw.at("ego_xyz").get<std::array<double, 3>>();
        cone.range = raw.at("range_m").get<double>();
        const auto source = raw.at("position_source").get<std::string>();
        Require(source == "returns" || source == "ground");
        cone.ground = source == "ground";
        cone.support = raw.at(cone.ground ? "ground" : "cluster").get<std::size_t>();
        Require(cone.support >= (cone.ground ? 3u : 2u) && cone.support <= (cone.ground ? points : cone.returns) &&
                cone.range >= 1.5 && cone.range <= 45. && std::abs(cone.base[2]) <= 2.001 &&
                std::abs(std::hypot(cone.base[0], cone.base[1])-cone.range) < .001);
      }
      layer.cones.push_back(cone);
    }
  }
  for (const auto& raw : data.at("objects")) {
    RoadObject object;
    object.bounds = raw.at("bounds").get<std::array<double, 4>>();
    const auto& [x, y, r, b] = object.bounds;
    object.score = raw.at("score").get<double>();
    object.returns = raw.at("returns").get<std::size_t>();
    Require(inside(x,y) && inside(r,b) && r > x && b > y && object.score >= 0 && object.score <= 1 && object.returns <= points);
    if (raw.at("kind") == "signal") {
      object.state = raw.at("state").get<std::string>();
      object.state_score = raw.at("state_score").get<double>();
      object.evidence = raw.at("state_evidence").get<std::string>();
      const auto& reason = object.evidence;
      if (object.state == "unknown")
        Require(reason == "small" || reason == "shape" || reason == "arrows" || reason == "uncertain" ||
                reason == "pixels" || reason == "third_green" || reason == "compound");
      else Require(reason == "direct" || reason == "horizontal" || (object.state == "red" && reason == "inset") ||
                   (object.state == "green" && reason == "cyan_pixels" && object.state_score == 0.));
      Require(object.state_score >= 0 && object.state_score <= 1 &&
              (object.state == "unknown" || object.state == "red" || object.state == "green" || object.state == "yellow"));
    } else {
      Require(raw.at("kind") == "sign");
      if (raw.contains("paired_text")) {
        const auto other = raw.at("paired_camera").get<std::string>();
        Require(frame.dataset == "k-radar-frame" && !other.empty() && other != channel &&
                std::any_of(frame.cameras.begin(), frame.cameras.end(),
                            [&](const auto& view) { return view.channel == other; }) &&
                raw.at("paired_text").is_array() && raw.at("paired_text").size() <= 8);
        for (const auto& word : raw.at("paired_text")) {
          const auto text = word.get<std::string>();
          Require(HangulSign(text));
          object.paired_text.push_back(text);
        }
      }
    }
    if (raw.contains("range_m")) {
      object.range = raw.at("range_m").get<double>();
      object.cluster = raw.at("cluster").get<std::size_t>();
      object.position = raw.at("ego_xyz").get<std::array<double, 3>>();
      const auto& [forward, left, height] = object.position;
      Require(object.range > 0 && object.range < 85 && object.cluster >= 3 && object.cluster <= object.returns &&
              height >= .45 && height <= 10. && std::abs(std::hypot(forward, left)-object.range) < .001);
    }
    if (raw.contains("link")) {
      const auto& link = raw.at("link");
      auto& track = object.track;
      track.id = link.at("id").get<std::size_t>();
      track.count = link.at("count").get<std::size_t>();
      track.position = link.at("position").get<std::size_t>();
      track.measured = link.at("measured").get<std::size_t>();
      track.source = link.at("source").get<std::string>();
      if (link.contains("previous")) track.previous = link.at("previous").get<std::size_t>();
      if (link.contains("next")) track.next = link.at("next").get<std::size_t>();
      Require(track.id && track.count >= 3 && track.position && track.position <= track.count &&
              track.measured <= track.count && bool(track.previous) == (track.position > 1) &&
              bool(track.next) == (track.position < track.count) && (!track.previous || *track.previous < index) &&
              (!track.next || *track.next > index) && std::none_of(layer.objects.begin(), layer.objects.end(),
                [&](const RoadObject& other) { return other.track.id == track.id; }));
      if (link.contains("label")) {
        const auto& label = link.at("label");
        track.text = label.at("text").get<std::string>();
        track.readings = label.at("read").get<std::size_t>();
        track.agreed = label.at("agreed").get<std::size_t>();
        track.text_here = raw.value("reading", "") == track.text;
        Require(!object.Signal() && ValidRoadText(track.text) &&
                track.agreed >= 3 && track.agreed <= track.readings && track.readings <= track.count &&
                track.agreed >= .70*track.readings);
      }
      if (track.source != "bearing") {
        Require((track.source == "lidar" && track.measured >= 2) || track.source == "triangulated");
        track.point = link.at("ego_xyz").get<std::array<double, 3>>();
        track.range = link.at("range_m").get<double>();
        Require(track.range > 0. && track.range <= 160. && track.point[2] >= .25 && track.point[2] <= 12. &&
                std::abs(std::hypot(track.point[0], track.point[1])-track.range) < .001);
      }
    }
    layer.objects.push_back(std::move(object));
  }
  std::size_t marked = 0;
  for (const auto& raw : data.at("markings")) {
    RoadPaint paint;
    paint.returns = raw.at("returns").get<std::size_t>();
    paint.outline = raw.at("outline").get<decltype(paint.outline)>();
    paint.matches = raw.at("matches").get<decltype(paint.matches)>();
    Require(paint.returns <= points - marked && paint.matches.size() <= std::min<std::size_t>(256, paint.returns) &&
            paint.outline.size() >= 3 && paint.outline.size() <= 512);
    marked += paint.returns;
    for (const auto& p : paint.outline) Require(inside(p[0], p[1]));
    for (const auto& p : paint.matches)
      Require(inside(p[0], p[1]) && p[2] >= 2 && p[2] <= 44 && std::abs(p[3]) <= 9);
    layer.paint.push_back(std::move(paint));
  }
  Require(data.at("traces").is_array() && data.at("traces").size() <= (layer.forward ? 2u : 0u));
  const auto append_trace = [&](const Json& raw, bool combined) {
    RoadTrace trace;
    trace.offset = raw.at("offset_m").get<double>();
    trace.combined = combined;
    trace.max_error = raw.at("max_error_m").get<double>();
    trace.returns = raw.at("returns").get<std::size_t>();
    trace.samples = raw.at("samples").get<decltype(trace.samples)>();
    const double slope = raw.at("slope").get<double>();
    trace.slope = slope;
    Require(std::abs(trace.offset) >= .5 && std::abs(trace.offset) <= 3.5 &&
            raw.at("side") == (trace.offset > 0 ? "left" : "right") && std::abs(slope) <= .30 &&
            (layer.traces.empty() || layer.traces.front().offset * trace.offset < 0) &&
            trace.max_error >= 0. && trace.max_error <= .25 && trace.returns >= 7 &&
            trace.returns <= (combined ? 5u * 32 * 256 : marked) &&
            trace.samples.size() >= 4 && trace.samples.size() <= 13 &&
            trace.samples.front()[0] <= 10. && trace.samples.back()[0] >= 10.);
    double previous = 0.;
    for (const auto& [x, y] : trace.samples) {
      Require(x >= 2. && x <= 26. && x > previous && (!previous || x - previous <= 7.001) &&
              std::abs(y) <= 6. && y * trace.offset >= 0. &&
              std::abs(y - trace.offset - slope * (x - 10.)) <= trace.max_error + .002);
      previous = x;
    }
    layer.traces.push_back(std::move(trace));
  };
  for (const auto& raw : data.at("traces")) append_trace(raw, false);
  if (data.contains("marking_pair")) {
    const auto& pair = data.at("marking_pair");
    Require(layer.forward && layer.traces.size() == (pair.contains("extra") ? 1u : 2u) &&
            pair.at("earlier").is_number_unsigned() && pair.at("later").is_number_unsigned() &&
            pair.at("earlier").get<std::size_t>() < index && pair.at("later").get<std::size_t>() > index &&
            pair.at("left_hits").is_number_unsigned() && pair.at("right_hits").is_number_unsigned());
    if (pair.contains("extra")) append_trace(pair.at("extra"), true);
    const auto& a = layer.traces[0];
    const auto& b = layer.traces[1];
    const auto width = std::abs(a.offset - b.offset);
    const auto left = pair.at("left_hits").get<std::size_t>();
    const auto right = pair.at("right_hits").get<std::size_t>();
    Require(left >= 3 && right >= 3 && left <= marked && right <= marked &&
            width >= 2.599 && width <= 4.601 && std::abs(a.slope - b.slope) <= .101 &&
            std::abs(a.slope + b.slope) <= .341);
    layer.pair = RoadPair{left, right, std::max(a.offset, b.offset), std::min(a.offset, b.offset)};
  }
  return layer;
}

std::vector<RoadHistory> DecodeHistories(const Json& report)
{
  std::vector<RoadHistory> result;
  const auto& tracks = report.at("tracks");
  Require(tracks.is_array() && tracks.size() == report.at("counts").at("road_tracks"));
  for (const auto& row : tracks) {
    RoadHistory history;
    history.id = row.at("id").get<std::size_t>();
    history.signal = row.at("kind") == "signal";
    history.text = row.at("text").get<std::string>();
    const auto& views = row.at("views");
    Require(history.id == result.size() + 1 && (history.signal || row.at("kind") == "sign") &&
            views.is_array() && views.size() >= 3 && views.size() <= report.at("frames").get<std::size_t>() &&
            (history.text.empty() || (!history.signal && ValidRoadText(history.text))));
    for (const auto& view : views) {
      const auto index = view.at("index").get<std::size_t>();
      const auto state = view.at("state").get<std::string>();
      Require(view.at("index").is_number_unsigned() && (history.views.empty() || index > history.views.back().index));
      Require(state == "unknown" || (history.signal && (state == "red" || state == "yellow" || state == "green")) ||
              (!history.text.empty() && (state == "matched" || state == "conflict")));
      if (history.views.empty()) history.first = index;
      if (state != "unknown" && state != "conflict") {
        if (history.confirmed == 0) history.first = index;
        ++history.confirmed;
      }
      history.views.push_back({index, state});
    }
    Require(history.text.empty() || history.confirmed >= 3);
    result.push_back(std::move(history));
  }
  return result;
}

ImU32 SightingColor(const std::string& state)
{
  if (state == "red") return IM_COL32(233, 96, 88, 255);
  if (state == "yellow") return IM_COL32(244, 198, 70, 255);
  if (state == "green") return IM_COL32(78, 201, 140, 255);
  if (state == "matched") return IM_COL32(161, 140, 222, 255);
  if (state == "conflict") return IM_COL32(239, 156, 71, 255);
  return IM_COL32(107, 124, 140, 255);
}

std::optional<std::size_t> RoadTimeline(const RoadHistory& history, const DrivingSceneData& scene, std::size_t cursor)
{
  // Use scene positions, not the recording's absolute indices. A hole stays empty.
  const auto& frames = scene.frames;
  const auto position = [&](std::size_t index) {
    return std::size_t(std::lower_bound(frames.begin(), frames.end(), index) - frames.begin());
  };
  const auto first = position(history.views.front().index), last = position(history.views.back().index);
  if (last >= frames.size() || first > cursor || last < cursor || last <= first) return {};
  // Pin the strip to the right. The frame number and measured range change width
  // while scrubbing, so following the previous label moves the segment under the mouse.
  const auto spacing = ImGui::GetStyle().ItemSpacing.x;
  const auto right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
  const auto left = right - 440.f - ImGui::CalcTextSize("Color  999 / 999").x - spacing;
  const bool inline_strip = ImGui::GetItemRectMax().x + spacing + 24.f < left;
  if (inline_strip) {
    ImGui::SameLine();
    ImGui::SetCursorScreenPos({left, ImGui::GetCursorScreenPos().y});
  }
  ImGui::TextDisabled("%s  %zu / %zu", history.signal ? "Color" : "Text", history.confirmed, history.views.size());
  ImGui::SetItemTooltip("Confirmed in this many sightings. Gray means unknown, gaps mean no observation.\n"
                        "Amber marks conflicting sign text. Click a segment to open that frame.");
  ImGui::SameLine();
  if (inline_strip) ImGui::SetCursorScreenPos({right - 440.f, ImGui::GetCursorScreenPos().y});
  const float width = std::min(ImGui::GetContentRegionAvail().x, 440.f);
  if (width < 30.f) return {};
  const float height = ImGui::GetTextLineHeight();
  const float step = width / float(last - first + 1);
  const float gap = std::min(2.f, step * .14f);
  const bool clicked = ImGui::InvisibleButton("##RoadSightingTimeline", {width, height});
  const auto lo = ImGui::GetItemRectMin();
  auto& draw = *ImGui::GetWindowDrawList();
  draw.AddRectFilled(lo, ImGui::GetItemRectMax(), IM_COL32(12, 19, 27, 255), 2.f);
  for (const auto& view : history.views) {
    const auto pos = position(view.index);
    if (pos > last || frames[pos] != view.index) continue;
    const float x = lo.x + step * float(pos - first);
    draw.AddRectFilled({x + gap * .5f, lo.y + 2.f}, {x + step - gap * .5f, lo.y + height - 2.f},
                       SightingColor(view.state), 1.f);
  }
  const float x = lo.x + step * float(cursor - first);
  draw.AddRect({x, lo.y}, {x + step, lo.y + height}, IM_COL32(255, 255, 255, 255), 1.f);
  if (!ImGui::IsItemHovered()) return {};
  const auto pos = first + std::min(last - first, std::size_t(std::max(0.f, ImGui::GetMousePos().x - lo.x) / step));
  const auto it = std::lower_bound(history.views.begin(), history.views.end(), frames[pos],
                                   [](const RoadSighting& view, auto index) { return view.index < index; });
  if (it == history.views.end() || it->index != frames[pos]) {
    ImGui::SetTooltip("Frame %zu · No observation", pos + 1);
    return {};
  }
  const char* label = it->state == "matched" ? history.text.c_str() :
                      it->state == "conflict" ? "Conflicting text" :
                      it->state == "unknown" ? "Unknown" : it->state.c_str();
  ImGui::SetTooltip("Frame %zu · %s\nClick to open this sighting.", pos + 1, label);
  ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  if (clicked) return pos;
  return {};
}

std::string LastMessage(std::string text)
{
  const auto end = text.find_last_not_of("\r\n");
  if (end == std::string::npos) return {};
  const auto first = text.find_last_of("\r\n", end) + 1;
  return text.substr(first, end - first + 1);
}
}

RoadObservation DecodeLiveRoad(const Json& data, const SessionFrame& frame, std::size_t index)
{
  // Offline links and lane pairs may incorporate later observations.
  Require(data.at("cached") == false && !data.contains("marking_pair"));
  auto layer = Decode(data, frame, index, data.at("camera").get<std::string>());
  Require(layer.available && layer.forward);
  const auto camera = std::find_if(frame.cameras.begin(), frame.cameras.end(),
      [&](const SessionCamera& item) { return item.channel == layer.channel; });
  Require(camera != frame.cameras.end() && camera->timestamp_domain == frame.timestamp_domain &&
          *camera->timestamp_ns <= *frame.timestamp_ns &&
          camera->source_timestamp_ns.value_or(*camera->timestamp_ns) <= *frame.timestamp_ns);
  for (std::size_t i = 0; i < layer.objects.size(); ++i) {
    const auto& hit = data.at("objects").at(i);
    Require(!hit.contains("link") && !hit.contains("paired_text"));
    if (hit.contains("live_reading")) {
      const auto text = hit.at("live_reading").get<std::string>();
      Require(!layer.objects[i].Signal() && ValidRoadText(text));
      layer.objects[i].live_reading = text;
    }
  }
  const auto strips = [&](const char* key, auto& out) {
    const auto& rows = data.at(key);
    Require(rows.is_array() && rows.size() <= 168 * 90);
    for (const auto& row : rows) {
      const auto strip = row.get<std::array<double, 3>>();
      const auto [x, right, left] = strip;
      Require(x >= 2. && x < 44. && right >= -9. && left <= 9. && left > right);
      out.push_back(strip);
    }
  };
  strips("surface", layer.surface);
  strips("paint_strips", layer.paint_strips);
  const auto point = [](const Json& row) {
    Require(row.is_array() && row.size() == 2);
    const auto xy = row.get<std::array<double, 2>>();
    Require(xy[0] >= 2. && xy[0] < 44. && std::abs(xy[1]) <= 9.);
    return xy;
  };
  const auto& curves = data.at("lane_curves");
  Require(curves.is_array() && curves.size() <= 64);
  for (const auto& curve : curves) {
    Require(curve.is_array() && curve.size() >= 3 && curve.size() <= 168);
    auto& samples = layer.lane_curves.emplace_back();
    for (const auto& row : curve) {
      const auto xy = point(row);
      if (!samples.empty()) {
        const double dx = xy[0] - samples.back()[0];
        Require(dx > 0. && dx <= .5 && std::abs(xy[1] - samples.back()[1]) <= dx);
      }
      samples.push_back(xy);
    }
    // One supported lane fit can contain several short painted dashes.
    Require(samples.back()[0] - samples.front()[0] >= .5);
  }
  const auto& bars = data.at("crossing_bars");
  Require(bars.is_array() && (bars.empty() || (bars.size() >= 3 && bars.size() <= 64)));
  for (const auto& bar : bars) {
    Require(bar.is_array() && bar.size() == 4);
    auto& corners = layer.crossing_bars.emplace_back();
    std::transform(bar.begin(), bar.end(), corners.begin(), point);
  }
  layer.live = true;
  layer.show_signals = layer.show_signs = layer.show_cones = layer.show_paint = true;
  return layer;
}

void DrivingRoadReview::Reset()
{
  worker_.Cancel();
  loaded_.reset();
  layer_ = {};
  folder_.clear();
  channel_.clear();
  histories_.clear();
  signal_frames_.clear();
  sign_frames_.clear();
  trace_frames_.clear();
  pair_frames_.clear();
  text_frames_.clear();
  ground_frames_.clear();
  cone_frames_.clear();
  selected_ = 0;
  status_.clear();
  enabled_ = false;
}

void DrivingRoadReview::Start(const DrivingSceneData& scene, const fs::path& root, std::size_t index, std::string_view channel)
{
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto folder = root / "road-review" / (std::to_string(stamp) + "-" + std::to_string(lidar_viewer::ProcessId()));
  if (!fs::create_directories(folder)) throw std::runtime_error("Could not create the road review folder.");
  const auto models = root / "road-models";
  std::vector<std::string> args{PythonExecutable().u8string(), "-u", (ToolsDirectory() / "driving_road.py").u8string(),
      scene.recording->manifest.u8string(), "--scene", scene.scene, "--camera", std::string(channel),
      "--first", std::to_string(index), "--output", folder.u8string(), "--models", models.u8string(),
      "--read-text", "--cache", (root / "driving-inference").u8string(), "--download-models"};
  if (korean_) args.emplace_back("--korean");
  worker_.StartCommand(args, folder / "run.log");
  enabled_ = true;
  analyzed_korean_ = korean_;
  folder_ = folder;
  channel_ = channel;
  status_ = "Starting road review…";
  loaded_.reset();
  layer_ = {};
  histories_.clear();
  signal_frames_.clear();
  sign_frames_.clear();
  trace_frames_.clear();
  pair_frames_.clear();
  text_frames_.clear();
  ground_frames_.clear();
  cone_frames_.clear();
  selected_ = 0;
}

void DrivingRoadReview::Poll()
{
  if (!worker_.Running()) return;
  const bool stopped = worker_.Stopping();
  worker_.Poll();
  if (folder_.empty()) return;
  const auto message = LastMessage(worker_.LogTail(500));
  if (worker_.Running()) {
    if (message.rfind("Road review ", 0) == 0 || message.rfind("Preparing ", 0) == 0) status_ = message;
  } else if (stopped) status_ = "Road review stopped";
  else if (worker_.ExitCode() != 0) status_ = message.empty() ? "Road review failed" : message;
  else {
    const auto report = Read(folder_ / "report.json");
    Require(report.at("type") == "RoadReview" && report.at("schema_version") == 1 && report.at("camera") == channel_);
    histories_ = DecodeHistories(report);
    for (const auto& row : report.at("events")) {
      for (const auto& kind : row.at("kinds")) {
        if (kind == "signal") signal_frames_.push_back(row.at("index").get<std::size_t>());
        if (kind == "ground_sign") ground_frames_.push_back(row.at("index").get<std::size_t>());
        if (kind == "text") text_frames_.push_back(row.at("index").get<std::size_t>());
        if (kind == "pair") pair_frames_.push_back(row.at("index").get<std::size_t>());
        if (kind == "trace") trace_frames_.push_back(row.at("index").get<std::size_t>());
        if (kind == "sign") sign_frames_.push_back(row.at("index").get<std::size_t>());
        if (kind == "cone") cone_frames_.push_back(row.at("index").get<std::size_t>());
      }
    }
    loaded_.reset(); // Previously opened frames now have their across-frame links.
    status_ = "Road review complete";
  }
}

void DrivingRoadReview::Load(const SessionFrame& frame, std::size_t index)
{
  if (loaded_ == index) return;
  loaded_.reset();
  layer_ = {};
  const auto path = folder_ / "frames" / (std::to_string(index) + ".json");
  if (!fs::is_regular_file(path)) return;
  layer_ = Decode(Read(path), frame, index, channel_);
  loaded_ = index;
}

const RoadObservation* DrivingRoadReview::Layer() const
{
  return enabled_ && loaded_ && layer_.available ? &layer_ : nullptr;
}

bool DrivingRoadReview::MatchesCamera(std::string_view channel) const
{
  return !folder_.empty() && channel_ == channel && korean_ == analyzed_korean_;
}

void DrivingRoadReview::UpdateFrame(const DrivingSceneData& scene, std::size_t cursor, std::string_view channel)
{
  if (!enabled_ || !MatchesCamera(channel)) {
    selected_ = 0;
    loaded_.reset();
    layer_ = {};
    return;
  }
  const auto index = scene.frames.at(cursor);
  Load(scene.recording->frames.at(index), index);
  if (selected_ && std::none_of(layer_.objects.begin(), layer_.objects.end(), [&](const RoadObject& object) {
        return object.track.id == selected_ && (object.Signal() ? signals_ : signs_);
      })) selected_ = 0;
  layer_.selected = selected_;
  layer_.show_paint = paint_;
  layer_.show_signals = signals_;
  layer_.show_signs = signs_;
  layer_.show_cones = cones_;
}

void DrivingRoadReview::DrawAnalysis(const DrivingSceneData& scene, const fs::path& root, std::size_t cursor,
                                     std::string_view channel)
{
  ImGui::BeginDisabled(worker_.Running());
  ImGui::Checkbox("한국 도로", &korean_);
  ImGui::SetItemTooltip("가로형 신호등과 한글 표지판을 분석합니다. 변경 후 다시 분석하세요.");
  ImGui::EndDisabled();
  const auto models = root / "road-models";
  const bool setup = !fs::is_regular_file(models / "cone.onnx") ||
                     !fs::is_regular_file(models / "lane.onnx") || !fs::is_regular_file(models / "road.onnx") ||
                     !fs::is_regular_file(models / "lamp.onnx") || !fs::is_regular_file(models / "text.onnx") ||
                     !fs::is_regular_file(models / (korean_ ? "ko.onnx" : "ocr.onnx")) ||
                     !fs::is_regular_file(models / (korean_ ? "ko_alphabet.yml" : "alphabet.yml"));
  if (worker_.Running()) {
    if (ImGui::Button("Stop road review")) worker_.Cancel();
  } else {
    ImGui::BeginDisabled(channel.empty() || !scene.synchronized_frames);
    const char* action = setup ? (korean_ ? "모델 설치 및 분석" : "Get models & analyze") :
                         MatchesCamera(channel) ? "Rerun road analysis" : "Analyze road";
    if (ImGui::Button(action)) Start(scene, root, scene.frames.at(cursor), channel);
    ImGui::SetItemTooltip("Analyze this camera across the recording, starting here. Paint is available on forward views.\n"
                          "Missing model weights are downloaded on first use (up to %d MB). No sensor files leave this computer.",
                          korean_ ? 106 : 100);
    ImGui::EndDisabled();
    if (channel.empty()) {
      SameLineIfFits("Choose a calibrated camera");
      ImGui::TextDisabled("Choose a calibrated camera");
    }
  }
  if ((worker_.Running() || MatchesCamera(channel)) && !status_.empty())
    ImGui::TextWrapped("%s", status_.c_str());
}

void DrivingRoadReview::DrawOverlays(std::string_view channel)
{
  if (!MatchesCamera(channel)) return;
  if (ImGui::Checkbox("Road layers", &enabled_) && !enabled_) selected_ = 0;
  ImGui::SetItemTooltip("Show lane markings, signals, signs and cones from road analysis for this camera.");
  if (!enabled_) return;
  ImGui::Checkbox("Lane paint", &paint_);
  ImGui::SetItemTooltip("Camera markings and the LiDAR returns near road height.");
  SameLineIfFits("Signals");
  ImGui::Checkbox("Signals", &signals_);
  ImGui::SetItemTooltip(korean_ ? "가로형은 빛의 위치와 색만 표시합니다. 화살표 방향은 판정하지 않습니다." :
                        "Vertical signals only. Hover a box to inspect the lamp evidence or the reason for an unknown color.");
  SameLineIfFits("Signs");
  ImGui::Checkbox("Signs", &signs_);
  ImGui::SetItemTooltip(korean_ ? "같은 표지판에서 한글 문구가 3회 이상 일치할 때 표시합니다." :
                        "English text appears after the full reading agrees in at least three views.\n"
                        "Turn on Sensor details in View to inspect excluded candidates.");
  SameLineIfFits("Cones");
  ImGui::Checkbox("Cones", &cones_);
  ImGui::SetItemTooltip("Orange cone detections. The top and 3D views use LiDAR-supported positions.");
}

std::optional<std::size_t> DrivingRoadReview::DrawReview(const DrivingSceneData& scene, std::size_t cursor,
                                                         std::string_view channel, bool details)
{
  if (!MatchesCamera(channel)) {
    ImGui::TextDisabled("Analyze this camera to find road observations.");
    return {};
  }
  const auto index = scene.frames.at(cursor);
  if (loaded_ && !layer_.available)
    ImGui::TextDisabled("No synchronized camera for this LiDAR scan.");
  if (signs_) for (const auto& item : layer_.objects) {
    if (item.paired_text.empty()) continue;
    std::string label = "좌우 일치";
    for (const auto& text : item.paired_text) label += "   " + text;
    SameLineIfFits(label.c_str());
    ImGui::TextUnformatted(label.c_str());
    ImGui::SetItemTooltip("같은 장면을 두 카메라에서 판독한 결과입니다. 시간에 따른 추적과 구분됩니다.");
  }
  std::optional<std::size_t> jump;
  const auto next = [&](const char* label, const std::vector<std::size_t>& rows, bool& show) {
    if (rows.empty()) return;
    SameLineIfFits(label);
    if (ImGui::Button(label)) {
      const auto it = std::upper_bound(rows.begin(), rows.end(), index);
      const auto target = it == rows.end() ? rows.front() : *it;
      const auto pos = std::lower_bound(scene.frames.begin(), scene.frames.end(), target);
      if (pos != scene.frames.end() && *pos == target) {
        jump = static_cast<std::size_t>(pos - scene.frames.begin());
        show = true;
      }
    }
    ImGui::SetItemTooltip("%zu frames with detections. Wraps to the first match.", rows.size());
  };
  next("Next line", trace_frames_, paint_);
  next("Next pair", pair_frames_, paint_);
  next("Next signal", signal_frames_, signals_);
  next("Next sign", sign_frames_, signs_);
  next("Next cone", cone_frames_, cones_);
  next("Next text", text_frames_, signs_);
  if (details) next("Excluded signs", ground_frames_, signs_);
  if (jump) selected_ = 0;
  if (!histories_.empty()) {
    SameLineIfFits("Tracks (999)      ");
    ImGui::SetNextItemWidth(ImGui::CalcTextSize("Tracks (999)     ").x + ImGui::GetFrameHeight());
    const auto label = "Tracks (" + std::to_string(histories_.size()) + ")";
    if (ImGui::BeginCombo("##RoadTracks", label.c_str(), ImGuiComboFlags_HeightLarge)) {
      for (const auto& history : histories_) {
        const auto name = (history.signal ? "Signal #" : "Sign #") + std::to_string(history.id);
        const auto description = history.signal ? " color readings" : history.text.empty() ? " text readings" : " matches";
        const auto row = name + (history.text.empty() ? "" : "   " + history.text) + "   ·   " +
                         std::to_string(history.confirmed) + "/" + std::to_string(history.views.size()) + description;
        if (ImGui::Selectable(row.c_str(), history.id == selected_)) {
          const auto it = std::lower_bound(scene.frames.begin(), scene.frames.end(), history.first);
          if (it != scene.frames.end() && *it == history.first) {
            jump = std::size_t(it - scene.frames.begin());
            selected_ = history.id;
            (history.signal ? signals_ : signs_) = true;
          }
        }
        ImGui::SetItemTooltip("Opens the first confirmed reading, or the first sighting if none is confirmed.");
      }
      ImGui::EndCombo();
    }
  }
  if (selected_ && !jump) {
    const auto current = std::find_if(layer_.objects.begin(), layer_.objects.end(), [&](const RoadObject& item) {
      return item.track.id == selected_ && (item.Signal() ? signals_ : signs_);
    });
    if (current == layer_.objects.end()) selected_ = 0;
    else {
      const auto& link = current->track;
      ImGui::Text("%s #%zu · %zu / %zu", current->Signal() ? "Signal" : "Sign", link.id, link.position, link.count);
      if (!link.text.empty()) {
        SameLineIfFits(link.text.c_str());
        ImGui::TextUnformatted(link.text.c_str());
        ImGui::SetItemTooltip("Track reading in %zu of %zu usable views. %s", link.agreed, link.readings,
                              link.text_here ? "Matches this image." : "Not confirmed in this image.");
      }
      const auto step = [&](const char* label, std::optional<std::size_t> target) {
        SameLineIfFits(label);
        ImGui::BeginDisabled(!target);
        if (ImGui::Button(label) && target) {
          const auto it = std::lower_bound(scene.frames.begin(), scene.frames.end(), *target);
          if (it != scene.frames.end() && *it == *target) jump = std::size_t(it - scene.frames.begin());
        }
        ImGui::EndDisabled();
      };
      step("Previous sighting", link.previous);
      step("Next sighting", link.next);
      SameLineIfFits("Clear selection");
      if (ImGui::Button("Clear selection##Road")) selected_ = 0;
      SameLineIfFits("Estimated from 100 views");
      if (link.source == "triangulated") ImGui::TextDisabled("Triangulated · %.1f m", link.range);
      else if (link.source == "lidar") ImGui::TextDisabled("LiDAR across %zu scans · %.1f m", link.measured, link.range);
      else ImGui::TextDisabled("No stable 3D position");
      ImGui::SetItemTooltip("Same stationary target across camera views. Range is relative to this frame.\n"
                            "Colors are read separately in each frame. Missing frames are skipped.");
      if (selected_ && selected_ <= histories_.size() && !jump) {
        const auto& history = histories_[selected_ - 1];
        if (history.views.size() == link.count && history.views[link.position - 1].index == index)
          jump = RoadTimeline(history, scene, cursor);
      }
    }
  }
  if (jump) enabled_ = true;
  if (loaded_ && layer_.available && !selected_) {
    std::size_t returns = 0, lights = 0, ranged = 0;
    for (const auto& marking : layer_.paint) returns += marking.returns;
    for (const auto& object : layer_.objects) {
      lights += object.Signal();
      ranged += object.cluster > 0;
    }
    SameLineIfFits("12 signals · 8 signs · 121 paint hits");
    const auto sign_count = layer_.objects.size() - lights;
    ImGui::TextDisabled("%zu signal%s · %zu sign%s", lights, lights == 1 ? "" : "s",
                        sign_count, sign_count == 1 ? "" : "s");
    if (layer_.forward) {
      ImGui::SameLine();
      ImGui::TextDisabled("· %zu paint hit%s", returns, returns == 1 ? "" : "s");
    }
    ImGui::SetItemTooltip("This frame has %zu boxes with a compact LiDAR cluster. Click a linked box to step through its observations.\n"
                          "Hover an image box for its evidence. Counts are observations in this frame.", ranged);
  }
  return jump;
}
}

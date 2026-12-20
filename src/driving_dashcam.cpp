#include "driving_dashcam.hpp"
#include "driving_sign_text.hpp"
#include "image_viewport.hpp"
#include "industrial_image.hpp"
#include "perception/runtime_paths.hpp"
#include "perception/workspace.hpp"

#include <lidar_viewer/file_dialog.hpp>
#include <lidar_viewer/platform.hpp>
#include <lidar_viewer/training_job.hpp>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace perception {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Box = std::array<float, 4>;
using Point = std::array<float, 2>;

struct Finding {
  int id{}, views{};
  Box bounds{};
  float score{};
  std::string color, evidence;
  std::vector<std::pair<std::string, int>> text;
  bool Signal() const { return !color.empty(); }
  bool Lit() const { return Signal() && color != "unknown"; }
  bool Ambiguous() const { return evidence == "third_green" || evidence == "compound"; }
  const char* Label() const
  {
    if (!Signal()) return text.empty() ? "표지판 후보" : text.front().first.c_str();
    if (color == "green") return "녹색";
    if (color == "red") return "적색";
    if (color == "yellow") return "황색";
    if (evidence == "compound") return "동시 점등";
    if (evidence == "third_green") return "세 번째 등";
    return "색상 미확인";
  }
  ImU32 Tint() const
  {
    if (color == "green") return IM_COL32(74, 222, 161, 255);
    if (color == "red") return IM_COL32(255, 110, 100, 255);
    if (color == "yellow") return IM_COL32(255, 211, 85, 255);
    if (!text.empty()) return IM_COL32(148, 197, 255, 255);
    if (Ambiguous()) return IM_COL32(229, 186, 131, 255);
    return IM_COL32(188, 197, 207, 220);
  }
};

struct Sample {
  int index{};
  double time{};
  std::vector<Finding> items;
  std::vector<std::vector<Point>> paint;
};

struct Clip {
  fs::path folder;
  std::string name;
  int width{}, height{}, hz{};
  std::vector<Sample> frames;
};

void Require(bool condition)
{
  if (!condition) throw std::runtime_error("분석 파일을 읽을 수 없습니다. 원본 영상을 다시 분석하세요.");
}

bool Key(const std::string& id)
{
  return id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string::npos;
}

Clip ReadClip(const fs::path& folder)
{
  const auto path = folder / "report.json";
  Require(Key(folder.filename().u8string()) && fs::file_size(path) <= 24*1024*1024);
  std::ifstream input(path, std::ios::binary);
  const auto doc = Json::parse(input);
  Require(doc.at("type") == "KoreanDashcamReview" && doc.at("schema_version") == 1 &&
          doc.at("key") == folder.filename().u8string());
  Clip clip;
  clip.folder = folder;
  clip.name = doc.at("file").get<std::string>();
  clip.hz = doc.at("hz").get<int>();
  const auto preview = doc.at("preview").get<std::array<int, 2>>();
  clip.width = preview[0];
  clip.height = preview[1];
  const auto& frames = doc.at("frames");
  Require(!clip.name.empty() && clip.name.size() <= 1024 && clip.hz >= 1 && clip.hz <= 5 &&
          std::min(clip.width, clip.height) > 0 && std::max(clip.width, clip.height) <= 1600 &&
          frames.is_array() && !frames.empty() && frames.size() <= 300);
  const auto unit = [](float n) { return n >= 0 && n <= 1; };
  for (const auto& row : frames) {
    Sample sample;
    sample.index = row.at("index").get<int>();
    sample.time = row.at("time").get<double>();
    Require(sample.index >= 0 && sample.time >= 0 && sample.time <= 86460 &&
            (clip.frames.empty() || (sample.index > clip.frames.back().index && sample.time > clip.frames.back().time)));
    const auto& objects = row.at("objects");
    Require(objects.is_array() && objects.size() <= 48 && row.at("paint").is_array() && row.at("paint").size() <= 32);
    std::set<int> ids;
    for (const auto& raw : objects) {
      Finding hit;
      hit.id = raw.at("id").get<int>();
      hit.views = raw.at("views").get<int>();
      hit.score = raw.at("score").get<float>();
      hit.bounds = raw.at("bounds").get<Box>();
      const auto& [x, y, a, b] = hit.bounds;
      Require(hit.id > 0 && ids.insert(hit.id).second && hit.views > 0 && std::size_t(hit.views) <= frames.size() &&
              unit(hit.score) && x >= 0 && a <= 1 && y >= 0 && b <= 1 && a > x && b > y);
      if (raw.at("kind") == "signal") {
        hit.color = raw.at("state").get<std::string>();
        hit.evidence = raw.at("state_evidence").get<std::string>();
        Require(hit.color == "red" || hit.color == "yellow" || hit.color == "green" || hit.color == "unknown");
      } else {
        Require(raw.at("kind") == "sign" && raw.at("text").is_array() && raw.at("text").size() <= 8);
        for (const auto& word : raw.at("text")) {
          const auto name = word.at("word").get<std::string>();
          const auto votes = word.at("views").get<int>();
          Require(HangulSign(name) && votes >= 2 && votes <= hit.views);
          hit.text.emplace_back(name, votes);
        }
      }
      sample.items.push_back(std::move(hit));
    }
    for (const auto& shape : row.at("paint")) {
      Require(shape.is_array() && shape.size() >= 3 && shape.size() <= 256);
      auto& polygon = sample.paint.emplace_back();
      for (const auto& xy : shape) {
        auto point = xy.get<Point>();
        Require(unit(point[0]) && unit(point[1]));
        polygon.push_back(point);
      }
    }
    clip.frames.push_back(std::move(sample));
  }
  return clip;
}

struct Recent {
  fs::path folder;
  std::string label;
};

struct Review {
  lidar_viewer::TrainingJob worker;
  lidar_viewer::FileDialog picker;
  std::array<char, 4096> path{};
  std::string status;
  Clip clip;
  std::vector<Recent> recent;
  int start{}, seconds{30}, cursor{}, loaded{-1}, selected{};
  bool catalog{}, playing{}, paint{true}, signs{true}, lights{true}, uncertain{}, focus{};
  double next{};
  ImageViewport viewport;
  std::unique_ptr<studio::render::Renderer> renderer;
  studio::render::Texture texture{};
};

std::unique_ptr<Review> review;

void Select(Review& view, Clip clip)
{
  view.clip = std::move(clip);
  view.loaded = -1;
  view.cursor = view.selected = 0;
  view.focus = view.playing = false;
  view.viewport.Reset();
  view.status.clear();
}

void Rescan(Review& view, const fs::path& library)
{
  view.catalog = true;
  view.recent.clear();
  if (!fs::is_directory(library)) return;
  std::vector<std::pair<fs::file_time_type, fs::path>> files;
  for (const auto& item : fs::directory_iterator(library)) {
    const auto report = item.path() / "report.json";
    if (!item.is_symlink() && Key(item.path().filename().u8string()) && fs::is_regular_file(report))
      files.emplace_back(fs::last_write_time(report), item.path());
  }
  std::sort(files.rbegin(), files.rend());
  for (const auto& item : files) {
    if (view.recent.size() == 12) break;
    try {
      auto clip = ReadClip(item.second);
      const auto label = clip.name + "   " + std::to_string(int(clip.frames.front().time)) + "–" +
                         std::to_string(int(std::ceil(clip.frames.back().time))) + "초";
      view.recent.push_back({item.second, label});
      if (view.clip.frames.empty()) Select(view, std::move(clip));
    } catch (const std::exception&) { continue; }
  }
}

void Poll(Review& view, const fs::path& library)
{
  if (auto result = view.picker.Poll()) {
    if (!result->error.empty()) view.status = result->error;
    else if (!result->path.empty()) {
      const auto input = result->path.u8string();
      if (input.size() < view.path.size()) std::snprintf(view.path.data(), view.path.size(), "%s", input.c_str());
      else view.status = "파일 경로가 너무 깁니다.";
    }
  }
  if (!view.worker.Running()) return;
  const bool stopping = view.worker.Stopping();
  view.worker.Poll();
  auto line = view.worker.LogTail(1024);
  if (const auto last = line.find_last_not_of("\r\n"); last != std::string::npos) {
    line.resize(last+1);
    line.erase(0, line.find_last_of("\r\n")+1);
  }
  if (view.worker.Running()) view.status = line.empty() ? "모델 준비 중" : line;
  else if (stopping) view.status = "분석을 중단했습니다.";
  else if (view.worker.ExitCode() != 0 || line.rfind("review ", 0) != 0 || !Key(line.substr(7)))
    view.status = line.empty() ? "분석 실패 · 도로 인식 모델과 영상 형식을 확인하세요." : line;
  else {
    Select(view, ReadClip(library / line.substr(7)));
    view.catalog = false;
  }
}

void LoadFrame(Review& view)
{
  if (view.cursor == view.loaded) return;
  view.loaded = view.cursor;
  view.texture = {};
  const auto& frame = view.clip.frames.at(view.cursor);
  const auto path = view.clip.folder / (std::to_string(frame.index) + ".jpg");
  Require(fs::file_size(path) < 8*1024*1024);
  const auto image = industrial::ReadImage(path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
  Require(!image.empty() && image.cols == view.clip.width && image.rows == view.clip.height);
  cv::Mat rgba;
  cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
  if (!view.renderer) view.renderer = studio::render::CreateOpenGLRenderer();
  view.texture = view.renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void Controls(Review& view, const fs::path& root)
{
  const bool busy = view.worker.Running() || view.picker.Active();
  const auto library = root / "dashcam";
  if (!view.catalog) Rescan(view, library);
  ImGui::BeginDisabled(busy);
  if (ImGui::Button("영상 선택")) {
    view.status.clear();
    view.picker.OpenFile(fs::u8path(view.path.data()).parent_path());
  }
  ImGui::SameLine();
  ImGui::SetNextItemWidth(std::clamp(ImGui::GetContentRegionAvail().x - 580.f, 190.f, 540.f));
  ImGui::InputTextWithHint("##Video", "MP4, MOV, MKV, AVI 파일 경로", view.path.data(), view.path.size());
  SameLineIfFits("시작  0000초     길이  00초      분석");
  ImGui::SetNextItemWidth(88.f);
  ImGui::DragInt("시작", &view.start, .5f, 0, 86400, "%d초", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SameLine();
  ImGui::SetNextItemWidth(76.f);
  ImGui::DragInt("길이", &view.seconds, .3f, 1, 60, "%d초", ImGuiSliderFlags_AlwaysClamp);
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (view.worker.Running()) {
    if (ImGui::Button("중단")) view.worker.Cancel();
  } else {
    ImGui::BeginDisabled(!view.path[0] || busy);
    if (PrimaryAction("분석")) {
      view.playing = false;
      fs::create_directories(library);
      const auto log = library / ("run-" + std::to_string(lidar_viewer::ProcessId()) + ".log");
      view.worker.StartCommand({PythonExecutable().u8string(), "-u", (ToolsDirectory() / "driving_dashcam.py").u8string(),
          fs::absolute(fs::u8path(view.path.data())).u8string(), "--library", library.u8string(),
          "--models", (root / "road-models").u8string(), "--download-models", "--start", std::to_string(view.start),
          "--seconds", std::to_string(view.seconds)}, log);
      view.status = "모델 준비 중";
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("초당 3장을 분석합니다. 누락된 모델은 최초 실행 시 내려받습니다 (최대 82 MB).\n"
                          "분석한 장면과 결과는 이 컴퓨터에만 저장됩니다.");
  }
  if (!view.status.empty()) {
    SameLineIfFits(view.status.c_str());
    ImGui::TextWrapped("%s", view.status.c_str());
  }
  if (view.clip.frames.empty()) return;
  ImGui::SetNextItemWidth(265.f);
  if (ImGui::BeginCombo("##RecentVideos", view.clip.name.c_str())) {
    for (const auto& item : view.recent) {
      const bool selected = view.clip.folder == item.folder;
      ImGui::PushID(item.folder.filename().u8string().c_str());
      if (ImGui::Selectable(item.label.c_str(), selected)) {
        try { Select(view, ReadClip(item.folder)); }
        catch (const std::exception&) { view.status = "저장한 분석 결과를 열 수 없습니다."; }
      }
      ImGui::PopID();
    }
    ImGui::EndCombo();
  }
  SameLineIfFits("차선    신호등    표지판    미확인 포함");
  ImGui::Checkbox("차선", &view.paint);
  ImGui::SameLine();
  ImGui::Checkbox("신호등", &view.lights);
  ImGui::SameLine();
  ImGui::Checkbox("표지판", &view.signs);
  ImGui::SameLine();
  ImGui::Checkbox("미확인 포함", &view.uncertain);
  ImGui::SetItemTooltip("색을 읽지 못한 신호등과 반복 판독되지 않은 표지판도 표시합니다.");
  SameLineIfFits("전체 보기");
  if (ImGui::Button("전체 보기")) {
    view.viewport.Reset();
    view.selected = 0;
    view.focus = false;
  }
}

bool Visible(const Review& view, const Finding& hit)
{
  if (hit.Signal()) return view.lights && (hit.Lit() || hit.Ambiguous() || view.uncertain);
  return view.signs && (!hit.text.empty() || view.uncertain);
}

void Jump(Review& view, int cursor, int id = 0, bool zoom = false)
{
  view.cursor = cursor;
  view.focus = zoom;
  view.selected = id;
  view.playing = false;
  if (!zoom) view.viewport.Reset();
}

void InspectImage(Review& view, const Sample& frame)
{
  const auto area = ImGui::GetContentRegionAvail();
  if (!view.texture.handle) {
    ImGui::TextDisabled("이 장면의 미리보기가 없습니다.");
    return;
  }
  if (view.focus) {
    for (const auto& item : frame.items)
      if (item.id == view.selected) view.viewport.Focus(view.texture, area, item.bounds);
    view.focus = false;
  }
  const auto placement = view.viewport.Draw(view.texture, area);
  if (!placement) return;
  auto* draw = ImGui::GetWindowDrawList();
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  const auto screen = [&](float u, float v) {
    return ImVec2(placement->origin.x + u*view.texture.width*placement->scale,
                  placement->origin.y + v*view.texture.height*placement->scale);
  };
  const bool hover = ImGui::IsItemHovered();
  if (hover && ImGui::IsMouseDoubleClicked(0)) view.selected = 0;
  draw->PushClipRect(low, high, true);
  if (view.paint) {
    for (const auto& polygon : frame.paint) {
      std::vector<ImVec2> poly;
      for (const auto& pt : polygon) poly.push_back(screen(pt[0], pt[1]));
      draw->AddPolyline(poly.data(), int(poly.size()), IM_COL32(45, 208, 231, 215), ImDrawFlags_Closed, 1.8f);
    }
  }
  std::vector<ImVec4> occupied;
  for (const auto& hit : frame.items) {
    if (!Visible(view, hit)) continue;
    const auto& [x, y, a, b] = hit.bounds;
    const auto left = screen(x,y), right = screen(a,b);
    if (left.x > high.x || left.y > high.y || right.x < low.x || right.y < low.y) continue;
    const bool hovered = hover && ImGui::IsMouseHoveringRect(left, right);
    if (hovered && ImGui::IsMouseClicked(0)) {
      view.selected = hit.id;
      view.playing = false;
    }
    const bool selected = view.selected == hit.id;
    draw->AddRect(left, right, hit.Tint(), 2.f, 0, selected || hovered ? 3.f : 1.7f);
    if (!selected && !hovered && !hit.Lit() && !hit.Ambiguous() && hit.text.empty()) continue;
    const auto size = ImGui::CalcTextSize(hit.Label());
    const float u = std::clamp(left.x, low.x, std::max(low.x, high.x-size.x-9.f));
    const float v = std::max(low.y, left.y-size.y-6.f);
    const ImVec4 area{u,v,u+size.x+9.f,v+size.y+5.f};
    if (!selected && !hovered && std::any_of(occupied.begin(), occupied.end(), [&](ImVec4 o) {
      return area.x < o.z && area.z > o.x && area.y < o.w && area.w > o.y;
    })) continue;
    occupied.push_back(area);
    draw->AddRectFilled({area.x,area.y}, {area.z,area.w}, IM_COL32(10, 20, 32, 235), 3.f);
    draw->AddText({u+4.f, v+2.f}, hit.Tint(), hit.Label());
  }
  draw->PopClipRect();
}

void Sidebar(Review& view, const Sample& frame)
{
  ImGui::TextUnformatted("현재 장면");
  ImGui::SameLine();
  ImGui::TextDisabled("  %.2f초   ·   #%d", frame.time, frame.index);
  ImGui::Separator();
  int shown = 0;
  for (const auto& hit : frame.items) {
    if (!Visible(view, hit)) continue;
    ImGui::PushID(hit.id);
    ++shown;
    char row[160];
    std::snprintf(row, sizeof(row), "%s   %s      #%d", hit.Signal() ? "신호등" : "표지판", hit.Label(), hit.id);
    ImGui::PushStyleColor(ImGuiCol_Text, hit.Tint());
    if (ImGui::Selectable(row, hit.id == view.selected)) Jump(view, view.cursor, hit.id, true);
    ImGui::PopStyleColor();
    ImGui::SetItemTooltip("검출 점수 %.0f%% · %d장 연결\n클릭하면 해당 위치를 확대합니다.", hit.score*100., hit.views);
    if (hit.id == view.selected) {
      if (hit.Signal()) {
        if (hit.Ambiguous()) ImGui::TextWrapped("화살표 방향이나 진행 가능 여부는 판정하지 않습니다.");
        else if (hit.evidence == "horizontal") ImGui::TextDisabled("가로형  ·  점등 위치와 색상");
        else if (hit.Lit()) ImGui::TextDisabled("세로형  ·  모델과 색상 일치");
        else ImGui::TextDisabled("크기, 형태 또는 색상 불확실");
      } else {
        for (const auto& word : hit.text) ImGui::TextDisabled("%s   ·   %d장 일치", word.first.c_str(), word.second);
      }
    }
    ImGui::PopID();
  }
  if (!shown) ImGui::TextDisabled("표시할 신호나 문구가 없습니다.");
  ImGui::Spacing();
  ImGui::SeparatorText("구간 내 한글 표지판");
  struct Event { int cursor, id; float area; };
  std::map<std::string, Event> signs;
  for (int k = 0; k < int(view.clip.frames.size()); ++k) {
    for (const auto& hit : view.clip.frames[k].items) {
      const auto& [x,y,a,b] = hit.bounds;
      for (const auto& word : hit.text) {
        auto& entry = signs[word.first];
        if ((a-x)*(b-y) > entry.area) entry = {k, hit.id, (a-x)*(b-y)};
      }
    }
  }
  for (const auto& [name, entry] : signs) {
    char row[128];
    std::snprintf(row, sizeof(row), "%5.1f초     %s", view.clip.frames[entry.cursor].time, name.c_str());
    if (ImGui::Selectable(row, view.selected == entry.id && view.cursor == entry.cursor)) {
      view.signs = true;
      Jump(view, entry.cursor, entry.id, true);
    }
    ImGui::SetItemTooltip("같은 표지판에서 두 번 이상 읽은 문구입니다. 클릭하면 크게 보이는 장면으로 이동합니다.");
  }
  if (signs.empty()) ImGui::TextDisabled("반복해서 읽힌 문구가 없습니다.");
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::TextDisabled("카메라 영상  ·  초당 %d장", view.clip.hz);
  ImGui::TextDisabled("휠로 확대  ·  두 번 눌러 복원");
}

void Transport(Review& view)
{
  const auto& frames = view.clip.frames;
  const int end = int(frames.size())-1;
  ImGui::BeginDisabled(!end);
  if (ImGui::Button(view.playing ? "정지" : "재생")) {
    view.playing = !view.playing;
    if (view.playing && view.cursor == end) view.cursor = 0;
    view.next = ImGui::GetTime() + 1./view.clip.hz;
  }
  ImGui::SameLine();
  if (ImGui::Button("이전")) Jump(view, std::max(0, view.cursor-1));
  ImGui::SameLine();
  if (ImGui::Button("다음")) Jump(view, std::min(end, view.cursor+1));
  const auto next = [&](const char* name, bool lights) {
    int target = -1;
    for (int k = 1; k <= end; ++k) {
      const int index = (view.cursor+k)%(end+1);
      const auto& items = frames[index].items;
      if (std::any_of(items.begin(), items.end(), [&](const auto& hit) {
        return lights ? hit.Lit() || hit.Ambiguous() : !hit.text.empty();
      })) {
        target = index;
        break;
      }
    }
    SameLineIfFits(name);
    ImGui::BeginDisabled(target < 0);
    if (ImGui::Button(name)) {
      (lights ? view.lights : view.signs) = true;
      Jump(view, target);
    }
    ImGui::EndDisabled();
  };
  next("다음 신호등", true);
  next("다음 한글", false);
  SameLineIfFits("구간   00.0초   /   00.0초");
  ImGui::TextDisabled("%.2f초   /   %.2f초", frames[view.cursor].time, frames.back().time);
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::SliderInt("##DashcamCursor", &view.cursor, 0, end, "", ImGuiSliderFlags_AlwaysClamp))
    Jump(view, view.cursor);
  const auto low = ImGui::GetItemRectMin(), high = ImGui::GetItemRectMax();
  auto* draw = ImGui::GetWindowDrawList();
  const float step = (high.x - low.x - 12.f)/std::max(1,end);
  for (int j = 0; j <= end; ++j) {
    const float x = low.x+6.f + step*j;
    const float half = std::max(1.f, .42f*step);
    for (const auto& hit : frames[j].items) {
      if (!hit.Lit() && hit.text.empty() && !hit.Ambiguous()) continue;
      const float y = high.y + (hit.Signal() ? 1.f : 6.f);
      draw->AddRectFilled({std::max(low.x,x-half),y}, {std::min(high.x,x+half),y+3.f}, hit.Tint());
    }
  }
  ImGui::SetItemTooltip("윗줄은 신호등 색상, 아랫줄은 반복 판독된 한글 문구입니다.");
  ImGui::EndDisabled();
  ImGui::Dummy({0.f, 9.f});
}

void Body(Review& view, const fs::path& root)
{
  Poll(view, root / "dashcam");
  Controls(view, root);
  if (view.clip.frames.empty()) {
    ImGui::Spacing();
    ImGui::SeparatorText("국내 주행 영상");
    ImGui::TextWrapped("영상을 선택한 뒤 분석을 누르세요. 차선, 신호등, 한글 표지판을 한 화면에서 검토할 수 있습니다.");
    ImGui::TextDisabled("한 번에 최대 60초  ·  카메라 영상만 사용  ·  거리 추정 없음");
    return;
  }
  if (view.playing && ImGui::GetTime() >= view.next) {
    if (view.cursor + 1 < int(view.clip.frames.size())) ++view.cursor;
    else view.playing = false;
    view.next = ImGui::GetTime() + 1./view.clip.hz;
  }
  Transport(view);
  LoadFrame(view);
  const auto& frame = view.clip.frames.at(view.cursor);
  const auto size = ImGui::GetContentRegionAvail();
  const bool wide = size.x >= 780.f;
  const float side = std::clamp(size.x*.245f, 278.f, 370.f);
  const float gap = ImGui::GetStyle().ItemSpacing.x;
  if (ImGui::BeginChild("##DomesticCamera", wide ? ImVec2(size.x-side-gap,0.f) : ImVec2(0.f,size.y*.56f)))
    InspectImage(view, frame);
  ImGui::EndChild();
  if (wide) ImGui::SameLine();
  if (ImGui::BeginChild("##SignReview", {0.f,0.f}, ImGuiChildFlags_Borders)) Sidebar(view, frame);
  ImGui::EndChild();
}
}

void DrawDashcam(const fs::path& root)
{
  if (!review) review = std::make_unique<Review>();
  try { Body(*review, root); }
  catch (const std::exception& err) { review->status = err.what(); review->playing = false; }
}

void ReleaseDashcam() { review.reset(); }
}

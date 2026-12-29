#include "perception/workspace.hpp"

#include "session_labels.hpp"
#include "scene.hpp"

#include <imgui.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <utility>

namespace perception {
namespace {
std::optional<LabelReview> review;
std::shared_ptr<const PreparedSession> session;
std::filesystem::path label_root;
std::filesystem::path comparison_root;
std::size_t frame_index{};
std::size_t box_index{};
std::size_t camera_index{};
std::unique_ptr<studio::render::Renderer> renderer;
studio::render::Texture texture;
std::vector<std::optional<BoxProjection>> camera_projections;
std::string error;
std::string saved_path;
std::string frame_note;
std::function<void(std::size_t,std::string_view)> resume_camera;
struct CaseEditor {
  std::string id;
  std::vector<ReviewBox> references;
  std::function<void()> resume;
};
std::optional<CaseEditor> case_editor;
bool draft{};
bool show_review{};
bool inline_review{};
bool camera_load_failed{};
bool reveal_selected_box{};

void ApplyFrame(LabelReview next, std::size_t index)
{
  review = std::move(next);
  frame_index = index;
  box_index = camera_index = 0;
  texture = {};
  camera_projections.clear();
  camera_load_failed = false;
  reveal_selected_box = false;
  saved_path.clear();
  frame_note.clear();
  error.clear();
  draft = false;
}

void SelectFrame(std::size_t index)
{
  ApplyFrame(LoadLabelReview(session->frames.at(index), label_root), index);
}

bool IsGroundTruth(const LabelReview& value)
{
  return value.original.value("source", "") == "ground_truth";
}

void SwitchLabelSource()
{
  auto next = LoadLabelReview(session->frames.at(frame_index), comparison_root);
  if (IsGroundTruth(next) == IsGroundTruth(*review)) {
    throw std::runtime_error("The two label folders have the same source type.");
  }
  const auto camera = review->cameras.empty() ? std::string{} : review->cameras[camera_index].stream.channel;
  const auto match = std::find_if(next.cameras.begin(), next.cameras.end(), [&](const auto& candidate) {
    return candidate.stream.channel == camera;
  });
  const auto same_image = !review->cameras.empty() && match != next.cameras.end() &&
    match->stream.image == review->cameras[camera_index].stream.image &&
    match->geometry.image_size == review->cameras[camera_index].geometry.image_size;
  const auto target = match == next.cameras.end() ? 0 : static_cast<std::size_t>(match - next.cameras.begin());
  auto previous_texture = same_image ? std::move(texture) : studio::render::Texture{};
  std::swap(label_root, comparison_root);
  ApplyFrame(std::move(next), frame_index);
  camera_index = target;
  if (same_image) texture = std::move(previous_texture);
}

bool HasLabels(const SessionFrame& frame)
{
  std::error_code status;
  return std::filesystem::is_regular_file(SessionLabelDirectory(frame, label_root) / "scene.json", status);
}

std::optional<std::size_t> FindLabeledFrame(std::size_t from, int step)
{
  const auto& scene = session->frames.at(from).scene;
  auto index = static_cast<std::ptrdiff_t>(from) + step;
  for (; index >= 0 && index < static_cast<std::ptrdiff_t>(session->frames.size()); index += step) {
    const auto& frame = session->frames[static_cast<std::size_t>(index)];
    if (frame.scene == scene && HasLabels(frame)) return static_cast<std::size_t>(index);
  }
  return std::nullopt;
}

void MoveFrame(int step)
{
  if (const auto found = FindLabeledFrame(frame_index, step)) SelectFrame(*found);
  else error = "No more labeled frames in this scene.";
}

void UploadCamera(const ReviewCamera& camera)
{
  std::ifstream source(camera.stream.image, std::ios::binary);
  if (!source) throw std::runtime_error("Camera image could not be opened");
  const std::vector<std::uint8_t> data{std::istreambuf_iterator<char>(source), std::istreambuf_iterator<char>()};
  const auto image = cv::imdecode(data, cv::IMREAD_COLOR);
  if (image.empty() || image.cols != camera.geometry.image_size[0] || image.rows != camera.geometry.image_size[1]) {
    throw std::runtime_error("Camera image does not match its calibrated dimensions");
  }
  cv::Mat resized;
  if (image.cols > 1200) {
    const auto scale = 1200. / image.cols;
    cv::resize(image, resized, {}, scale, scale, cv::INTER_AREA);
  } else {
    resized = image;
  }
  cv::Mat rgba;
  cv::cvtColor(resized, rgba, cv::COLOR_BGR2RGBA);
  if (!renderer) renderer = studio::render::CreateOpenGLRenderer();
  texture = renderer->UploadImage({rgba.datastart, rgba.dataend}, rgba.cols, rgba.rows);
}

void DrawCamera()
{
  if (review->cameras.empty()) {
    ImGui::TextWrapped("No matching calibrated camera exposure for this frame.");
    return;
  }
  ImGui::SetNextItemWidth(-1.f);
  if (ImGui::BeginCombo("##camera", review->cameras[camera_index].stream.channel.c_str())) {
    for (std::size_t i = 0; i < review->cameras.size(); ++i) {
      if (!ImGui::Selectable(review->cameras[i].stream.channel.c_str(), i == camera_index)) continue;
      camera_index = i;
      texture = {};
      camera_projections.clear();
      camera_load_failed = false;
      error.clear();
    }
    ImGui::EndCombo();
  }

  const auto& camera = review->cameras[camera_index];
  if (camera_load_failed) {
    if (ImGui::SmallButton("Retry camera")) camera_load_failed = false;
    return;
  }
  if (!texture.handle) {
    try {
      UploadCamera(camera);
    } catch (const std::exception& problem) {
      camera_load_failed = true;
      error = problem.what();
      return;
    }
  }
  const auto scale = std::min(ImGui::GetContentRegionAvail().x / texture.width,
                              415.f / texture.height);
  if (scale <= 0.f) return;
  if (camera_projections.size() != review->boxes.size()) {
    camera_projections.clear();
    camera_projections.reserve(review->boxes.size());
    for (const auto& box : review->boxes) camera_projections.push_back(ProjectReviewBox(box, camera));
    if (!draft && !reveal_selected_box && !camera_projections.empty() && !camera_projections[box_index]) {
      const auto visible = std::find_if(camera_projections.begin(), camera_projections.end(),
                                        [](const auto& box) {return box && !box->edges.empty();});
      if (visible != camera_projections.end()) box_index = static_cast<std::size_t>(visible - camera_projections.begin());
    }
  }
  const ImVec2 size{texture.width * scale, texture.height * scale};
  ImGui::Image(ImTextureID(texture.handle), size);
  const auto origin = ImGui::GetItemRectMin();
  const auto sx = size.x / camera.geometry.image_size[0], sy = size.y / camera.geometry.image_size[1];
  auto* draw = ImGui::GetWindowDrawList();
  const bool clicked = ImGui::IsItemHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
  const ImVec2 mouse = ImGui::GetMousePos();
  const double x = (mouse.x - origin.x) / sx, y = (mouse.y - origin.y) / sy;
  double smallest_hit = std::numeric_limits<double>::infinity();
  auto selected = box_index;
  std::size_t visible_boxes = 0;
  for (std::size_t i = 0; i < review->boxes.size(); ++i) {
    const auto& box = review->boxes[i];
    if (i != box_index && box.state == ReviewBox::State::Rejected) continue;
    const auto& projected = camera_projections[i];
    if (!projected) continue;
    ++visible_boxes;
    const auto& area = projected->bounds;
    if (clicked && x >= area[0] && x < area[2] && y >= area[1] && y < area[3]) {
      const double size = (area[2] - area[0]) * (area[3] - area[1]);
      if (size < smallest_hit) {
        smallest_hit = size;
        selected = i;
      }
    }
    const auto color = i == box_index ? IM_COL32(250, 209, 71, 255) :
        box.state == ReviewBox::State::Accepted ? IM_COL32(90, 220, 155, 245) : IM_COL32(100, 200, 242, 150);
    for (const auto& edge : projected->edges) {
      draw->AddLine({origin.x + float(edge[0])*sx, origin.y + float(edge[1])*sy},
                    {origin.x + float(edge[2])*sx, origin.y + float(edge[3])*sy}, color, i == box_index ? 2.f : 1.f);
    }
  }
  box_index = selected;
  if (box_index < camera_projections.size() && camera_projections[box_index]) {
    const auto& box = review->boxes[box_index];
    const auto& bounds = camera_projections[box_index]->bounds;
    const auto text = ImGui::CalcTextSize(box.label.c_str());
    const ImVec2 end{origin.x + size.x, origin.y + size.y};
    const float left = std::clamp(origin.x + float(bounds[0]) * sx, origin.x,
                                  std::max(origin.x, end.x - text.x - 12.f));
    const float top = std::max(origin.y, origin.y + float(bounds[1]) * sy - text.y - 8.f);
    draw->PushClipRect(origin, end, true);
    draw->AddRectFilled({left, top}, {left + text.x + 12.f, top + text.y + 6.f}, IM_COL32(12, 19, 27, 235), 3.f);
    draw->AddText({left + 6.f, top + 3.f}, IM_COL32(255, 226, 135, 255), box.label.c_str());
    draw->PopClipRect();
  }
  if (visible_boxes == 0 && !review->boxes.empty()) ImGui::TextDisabled("No boxes project into this camera.");
}

void DrawBoxEditor()
{
  auto& boxes = review->boxes;
  if (case_editor) {
    const auto add = [&](ReviewBox box, std::string reference = {}) {
      box_index = AddLabelReviewBox(*review, std::move(box), std::move(reference));
      reveal_selected_box = draft = true;
      camera_projections.clear();
    };
    if (ImGui::Button("Add box")) {
      ReviewBox box{"", "car", {10., 0., 0.}, {4., 1.8, 1.6}, {0., 0., 0., 1.}};
      add(std::move(box));
    }
    if (!case_editor->references.empty()) {
      SameLineIfFits("Add from dataset…");
      if (ImGui::Button("Add from dataset…")) ImGui::OpenPopup("Dataset boxes");
      if (ImGui::BeginPopup("Dataset boxes")) {
        for (const auto& reference : case_editor->references) {
          const auto used = std::any_of(boxes.begin(), boxes.end(), [&](const auto& box) {
            return box.reference_id == reference.id && box.state != ReviewBox::State::Rejected;
          });
          char position[80];
          std::snprintf(position, sizeof(position), " · %.1f, %.1f, %.1f m",
                        reference.center[0], reference.center[1], reference.center[2]);
          ImGui::PushID(reference.id.c_str());
          ImGui::BeginDisabled(used);
          if (ImGui::Selectable((reference.label + position).c_str())) add(reference, reference.id);
          ImGui::EndDisabled();
          ImGui::SetItemTooltip("Dataset ID %s", reference.id.c_str());
          ImGui::PopID();
        }
        ImGui::EndPopup();
      }
    }
  }
  if (boxes.empty()) {
    ImGui::TextDisabled("No 3D boxes in this frame.");
    return;
  }
  if (ImGui::BeginChild("Box list", {0, 150}, ImGuiChildFlags_Borders)) {
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      const auto& box = boxes[i];
      const char* mark = box.state == ReviewBox::State::Accepted ? "Accepted" :
                         box.state == ReviewBox::State::Rejected ? "Rejected" : "Unreviewed";
      const auto label = std::to_string(i + 1) + "   " + box.label + "   " + mark;
      ImGui::PushID(static_cast<int>(i));
      if (ImGui::Selectable(label.c_str(), i == box_index)) box_index = i;
      ImGui::SetItemTooltip("Object ID %s",box.id.c_str());
      if (i == box_index && std::exchange(reveal_selected_box,false)) ImGui::SetScrollHereY(.5f);
      ImGui::PopID();
    }
  }
  ImGui::EndChild();
  if (review->archived) return;
  auto& box = boxes[box_index];
  std::array<char, 128> label{};
  std::snprintf(label.data(), label.size(), "%s", box.label.c_str());
  ImGui::PushID(static_cast<int>(box_index));
  ImGui::SetNextItemWidth(-72.f);
  bool changed = ImGui::InputText("Class", label.data(), label.size());
  if (changed) box.label = label.data();
  const double minimum = .01;
  const double maximum = 1e6;
  ImGui::TextDisabled("LiDAR coordinates (m)");
  ImGui::SetNextItemWidth(-72.f);
  changed |= ImGui::DragScalarN("Center", ImGuiDataType_Double, box.center.data(), 3, .025f, nullptr, nullptr,
                                "%.3f");
  ImGui::SetNextItemWidth(-72.f);
  changed |= ImGui::DragScalarN("Size", ImGuiDataType_Double, box.size.data(), 3, .02f, &minimum, &maximum,
                                "%.3f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::SetNextItemWidth(-72.f);
  changed |= ImGui::DragScalar("Yaw °", ImGuiDataType_Double, &box.yaw_deg, .3f, nullptr, nullptr, "%.2f");
  if (changed) {
    if (camera_projections.size() == boxes.size()) {
      camera_projections[box_index] = ProjectReviewBox(box, review->cameras[camera_index]);
    }
    box.state = ReviewBox::State::Pending;
    draft = true;
  }
  if (ImGui::Button("Accept box")) {
    box.state = ReviewBox::State::Accepted;
    draft = true;
  }
  ImGui::SameLine();
  if (ImGui::Button("Reject box")) {
    box.state = ReviewBox::State::Rejected;
    draft = true;
  }
  ImGui::PopID();
}
}

void OpenLabelReview(std::shared_ptr<const PreparedSession> source, std::size_t frame,
                     const std::filesystem::path& root, const std::filesystem::path& comparison)
{
  if (inline_review && draft) throw std::runtime_error("Finish the open Scene label draft first.");
  inline_review = false;
  session = std::move(source);
  label_root = root;
  comparison_root = comparison;
  resume_camera = {};
  case_editor.reset();
  review.reset();
  saved_path.clear();
  frame_note.clear();
  draft = false;
  error.clear();
  try {
    if (HasLabels(session->frames.at(frame))) {
      SelectFrame(frame);
    } else {
      const auto previous = FindLabeledFrame(frame, -1);
      const auto next = FindLabeledFrame(frame, 1);
      if (!previous && !next) throw std::runtime_error("No labels are available in the selected scene");
      const auto nearest = next && (!previous || *next - frame < frame - *previous) ? *next : *previous;
      SelectFrame(nearest);
      frame_note = "Frame " + std::to_string(frame + 1) + " is unlabeled. Showing the nearest labeled frame.";
    }
    if (!comparison_root.empty() && IsGroundTruth(*review)) comparison_root.clear();
  } catch (const std::exception& problem) {
    error = problem.what();
  }
  show_review = true;
}

void OpenProjectedLabelReview(std::shared_ptr<const PreparedSession> source, std::size_t frame,
                              const std::filesystem::path& root, std::string_view camera, std::string_view object,
                              std::function<void(std::size_t,std::string_view)> resume)
{
  if (draft) throw std::runtime_error("Finish the open 3D label draft before reviewing another object.");
  inline_review = false;
  auto next = LoadLabelReview(source->frames.at(frame),root);
  const auto view = std::find_if(next.cameras.begin(),next.cameras.end(),[&](const auto& entry) {
    return entry.stream.channel == camera;
  });
  const auto box = std::find_if(next.boxes.begin(),next.boxes.end(),[&](const auto& entry) { return entry.id == object; });
  if (view == next.cameras.end() || box == next.boxes.end()) {
    throw std::runtime_error("The selected projection has no matching camera and 3D box in this capture.");
  }
  const auto selected_camera = static_cast<std::size_t>(view - next.cameras.begin());
  const auto selected_box = static_cast<std::size_t>(box - next.boxes.begin());
  session = std::move(source);
  label_root = root;
  comparison_root.clear();
  ApplyFrame(std::move(next),frame);
  camera_index = selected_camera;
  box_index = selected_box;
  reveal_selected_box = true;
  resume_camera = std::move(resume);
  case_editor.reset();
  show_review = true;
}

void OpenCaseLabelReview(std::shared_ptr<const PreparedSession> source, std::size_t frame,
                         const std::filesystem::path& root, std::string case_id, std::function<void()> resume)
{
  if (draft) throw std::runtime_error("Finish the open 3D label draft first.");
  inline_review = false;
  const auto& capture = source->frames.at(frame);
  auto next = LoadLabelReview(capture, root);
  if (next.archived || IsGroundTruth(next)) throw std::runtime_error("The case needs the detector's editable labels.");
  std::vector<ReviewBox> references;
  std::string reference_error;
  const auto reference_root = LocalSessionLabels(*source);
  if (!reference_root.empty() &&
      std::filesystem::is_regular_file(SessionLabelDirectory(capture, reference_root) / "scene.json")) {
    try {
      auto reference = LoadLabelReview(capture, reference_root, false);
      if (IsGroundTruth(reference)) references = std::move(reference.boxes);
    } catch (const std::exception& problem) {
      reference_error = std::string("Dataset boxes: ") + problem.what();
    }
  }
  session = std::move(source);
  label_root = root;
  comparison_root.clear();
  resume_camera = {};
  ApplyFrame(std::move(next), frame);
  case_editor = CaseEditor{std::move(case_id), std::move(references), std::move(resume)};
  error = std::move(reference_error);
  show_review = true;
}

void DrawLabelReview()
{
  if (std::exchange(show_review, false)) OpenWorkspacePage("Review 3D labels");
  if (!BeginWorkspacePage("Review 3D labels")) return;

  bool close_after_save{};
  if (review) {
    ImGui::Text("%s  |  Frame %zu / %zu", review->frame.scene.c_str(), frame_index + 1, session->frames.size());
    ImGui::SameLine();
    ImGui::TextDisabled("%s", review->archived ? "Reviewed export" :
                        IsGroundTruth(*review) ? "Dataset annotations" : "Detector predictions");
    if (!frame_note.empty()) ImGui::TextDisabled("%s", frame_note.c_str());
    bool previous{}, next{};
    if (!case_editor) {
      ImGui::BeginDisabled(draft);
      previous = ImGui::SmallButton("Previous labeled");
      ImGui::SameLine();
      next = ImGui::SmallButton("Next labeled");
      ImGui::EndDisabled();
    }
    try {
      if (previous || next) MoveFrame(previous ? -1 : 1);
      if (!comparison_root.empty()) {
        std::error_code status;
        const auto other = SessionLabelDirectory(review->frame, comparison_root) / "scene.json";
        ImGui::SameLine(0.f, 16.f);
        ImGui::BeginDisabled(draft || !std::filesystem::is_regular_file(other, status));
        const bool compare = ImGui::SmallButton(IsGroundTruth(*review) ? "Show detector predictions" : "Show dataset annotations");
        ImGui::EndDisabled();
        if (compare) SwitchLabelSource();
      }
    } catch (const std::exception& problem) {
      error = problem.what();
    }
    if (ImGui::BeginTable("Label review panels", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_BordersInnerV)) {
      ImGui::TableSetupColumn("Camera", ImGuiTableColumnFlags_WidthStretch, 2.f);
      ImGui::TableSetupColumn("3D boxes", ImGuiTableColumnFlags_WidthStretch, 1.f);
      ImGui::TableNextColumn();
      DrawCamera();
      ImGui::TableNextColumn();
      DrawBoxEditor();
      ImGui::EndTable();
    }
    if (!review->archived) {
      ImGui::BeginDisabled(!draft);
      if (ImGui::Button(case_editor ? "Save revision and return" : "Export revision")) {
        try {
          saved_path = ExportLabelReview(*review, case_editor ? std::string_view(case_editor->id) : std::string_view{}).u8string();
          draft = false;
          close_after_save = case_editor.has_value();
          error.clear();
        } catch (const std::exception& problem) {
          error = problem.what();
        }
      }
      ImGui::EndDisabled();
      ImGui::SameLine();
    }
  }

  const auto* close_label = case_editor ? (draft ? "Discard draft and return" : "Back to failure review") :
    (draft ? "Discard draft" : resume_camera ? "Back to camera" : "Close");
  if (ImGui::Button(close_label) || close_after_save) {
    try {
      if (case_editor) case_editor->resume();
      if (resume_camera && review) {
        const std::string_view channel = review->cameras.empty() ? std::string_view{} : review->cameras[camera_index].stream.channel;
        resume_camera(frame_index,channel);
      }
      resume_camera = {};
      case_editor.reset();
      draft = false;
      review.reset();
      session.reset();
      ReleaseLabelReviewImages();
      CloseWorkspacePage();
      if (close_after_save) saved_path.clear();
    } catch (const std::exception& problem) {
      error = problem.what();
    }
  }
  if (!saved_path.empty()) {
    ImGui::TextWrapped("%s", saved_path.c_str());
    if (ImGui::SmallButton("Copy export path")) ImGui::SetClipboardText(saved_path.c_str());
  }
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
  EndWorkspacePage();
}

void OpenSceneLabelEditor(std::shared_ptr<const PreparedSession> source, std::size_t frame,
                          const std::filesystem::path& root)
{
  if (draft) throw std::runtime_error("Finish the open 3D label draft first.");
  auto next = LoadLabelReview(source->frames.at(frame), root);
  session = std::move(source);
  resume_camera = {};
  case_editor.reset();
  ApplyFrame(std::move(next), frame);
  inline_review = true;
  show_review = false;
}

bool SceneLabelEditorOpen()
{
  return inline_review;
}

const std::vector<ReviewBox>* SceneLabelBoxes(const PreparedSession& source, std::size_t frame)
{
  if (!inline_review || !review || source.manifest != session->manifest || frame != frame_index) return nullptr;
  return &review->boxes;
}

void DrawSceneLabelEditor(const PreparedSession& source, std::size_t frame)
{
  if (!inline_review) return;
  ImGui::SeparatorText("3D box editor");
  if (SceneLabelBoxes(source, frame)) {
    ImGui::TextDisabled("%s", IsGroundTruth(*review) ? "Dataset annotations" : "Detector predictions");
    DrawBoxEditor();
    if (!review->archived) {
      ImGui::BeginDisabled(!draft);
      if (ImGui::SmallButton("Save label revision")) {
        try {
          saved_path = ExportLabelReview(*review).u8string();
          draft = false;
          error.clear();
        } catch (const std::exception& problem) { error = problem.what(); }
      }
      ImGui::EndDisabled();
      SameLineIfFits(draft ? "Discard draft" : "Close editor");
    }
  } else {
    ImGui::TextWrapped("Editor paused on frame %zu of %s.", frame_index + 1,
                       review->frame.scene.c_str());
  }
  if (ImGui::SmallButton(draft ? "Discard draft" : "Close editor")) {
    inline_review = draft = false;
    saved_path.clear();
    error.clear();
    review.reset();
    session.reset();
    ReleaseLabelReviewImages();
  }
  if (!saved_path.empty()) ImGui::TextWrapped("%s", saved_path.c_str());
  if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
}

void ReleaseLabelReviewImages()
{
  texture = {};
  camera_projections.clear();
  renderer.reset();
}
}

#pragma once

#include <imgui.h>
#include <cstdlib>
#include <filesystem>

namespace perception {
// Either backend can create the shared ImGui context first.
inline void MergeHangulFont(float pixels)
{
  auto* atlas = ImGui::GetIO().Fonts;
  if (atlas->Fonts.empty()) atlas->AddFontDefault();
  const auto merge = [atlas, pixels](const std::filesystem::path& file, int face = 0) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(file, error)) return false;
    ImFontConfig config;
    config.MergeMode = true;
    config.FontNo = face;
    return atlas->AddFontFromFileTTF(file.u8string().c_str(), pixels, &config, atlas->GetGlyphRangesKorean()) != nullptr;
  };
#ifdef _WIN32
  const auto windows = _wgetenv(L"WINDIR");
  merge(std::filesystem::path(windows ? windows : L"C:/Windows") / "Fonts" / "malgun.ttf");
#elif defined(__APPLE__)
  if (!merge("/System/Library/Fonts/AppleSDGothicNeo.ttc"))
    merge("/System/Library/Fonts/Supplemental/AppleGothic.ttf");
#else
  if (!merge("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 1) &&
      !merge("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"))
    merge("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 1);
#endif
}
}

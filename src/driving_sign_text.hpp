#pragma once

#include <string_view>

namespace perception {
// Accept complete UTF-8 Hangul syllables only. Keep controls and ImGui label markers out of OCR text.
inline bool HangulSign(std::string_view text)
{
  if (text.size() < 6 || text.size() > 48 || text.size() % 3) return false;
  for (std::size_t i = 0; i < text.size(); i += 3) {
    const unsigned char a = text[i], b = text[i+1], c = text[i+2];
    if (a < 0xea || a > 0xed || (b & 0xc0) != 0x80 || (c & 0xc0) != 0x80) return false;
    const int code = ((a & 15) << 12) | ((b & 63) << 6) | (c & 63);
    if (code < 0xac00 || code > 0xd7a3) return false;
  }
  return true;
}

inline bool RoadNumber(std::string_view text)
{
  return text.size() >= 2 && text.size() <= 3 && text[0] != '0' &&
         text.find_first_not_of("0123456789") == std::string_view::npos;
}

inline bool ValidRoadText(std::string_view text)
{
  if (text.size() > 5 && text.substr(text.size()-5) == " KM/H") return RoadNumber(text.substr(0, text.size()-5));
  return RoadNumber(text) || HangulSign(text) || (text.size() >= 3 && text.size() <= 48 &&
         text.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .'-") == std::string_view::npos);
}
}

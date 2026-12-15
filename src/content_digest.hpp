#pragma once

#include <openssl/evp.h>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace perception {
inline std::string ContentSha256(std::string_view contents)
{
  std::array<unsigned char, EVP_MAX_MD_SIZE> bytes{};
  unsigned count{};
  if (EVP_Digest(contents.data(), contents.size(), bytes.data(), &count, EVP_sha256(), nullptr) != 1 || count != 32)
    throw std::runtime_error("SHA-256 unavailable");
  constexpr std::string_view digits = "0123456789abcdef";
  std::string hex(count * 2, '0');
  for (unsigned i = 0; i < count; ++i) {
    hex[2 * i] = digits[bytes[i] >> 4];
    hex[2 * i + 1] = digits[bytes[i] & 15];
  }
  return hex;
}
}

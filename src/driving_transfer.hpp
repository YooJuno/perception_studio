#pragma once

#include <cmath>
#include <cstdint>
#include <optional>

namespace perception {

// Use deltas so cached bytes and the first snapshot of a resumed file
// never count towards the network rate.
class DownloadRate {
public:
  void Observe(double now, std::uintmax_t bytes)
  {
    if (!started_ || bytes < last_bytes_ || now - last_change_ > 4.) {
      started_ = true;
      start_ = last_change_ = now;
      base_ = last_bytes_ = bytes;
      rate_ = 0.;
      return;
    }
    if (bytes == last_bytes_) return;
    last_change_ = now;
    last_bytes_ = bytes;
    const double elapsed = now - start_;
    // Initial metadata requests can be just a few bytes.
    if (elapsed < 1. || (!rate_ && bytes - base_ < 16384)) return;
    const double sample = static_cast<double>(bytes - base_) / elapsed;
    rate_ = rate_ ? .6 * rate_ + .4 * sample : sample;
    start_ = now;
    base_ = bytes;
  }

  double BytesPerSecond() const { return rate_; }

  std::optional<double> SecondsLeft(std::uintmax_t total_bytes) const
  {
    if (rate_ < 1. || total_bytes <= last_bytes_) return {};
    return std::ceil(static_cast<double>(total_bytes - last_bytes_) / rate_);
  }

private:
  bool started_{};
  double start_{}, last_change_{}, rate_{};
  std::uintmax_t base_{}, last_bytes_{};
};

}  // namespace perception

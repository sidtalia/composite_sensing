#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace composite_sensing {

/** One rectified stereo pair. Pixel pointers must stay valid for the infer() call. */
struct StereoDepthPair {
  std::string camera_id;
  int64_t timestamp_ns{0};
  int64_t ros_stamp_ns{0};
  uint64_t frame_id{0};
  const uint8_t * left{nullptr};
  const uint8_t * right{nullptr};
  int width{0};
  int height{0};
  int stride{0};
  float fx{0.f};
  float fy{0.f};
  float cx{0.f};
  float cy{0.f};
  float baseline_m{0.f};
};

struct StereoDepthResult {
  std::string camera_id;
  int64_t timestamp_ns{0};
  int64_t ros_stamp_ns{0};
  uint64_t frame_id{0};
  int width{0};
  int height{0};
  float fx{0.f};
  float fy{0.f};
  float cx{0.f};
  float cy{0.f};
  /** Meters, row-major, NaN where disparity is invalid. */
  std::vector<float> depth_m;
  double infer_ms{0.0};
};

/**
 * Swappable stereo depth. infer() may be given several cameras at once.
 * max_batch() is the largest set the backend can run in one model enqueue.
 */
class StereoDepthBackend
{
public:
  virtual ~StereoDepthBackend() = default;
  virtual int max_batch() const = 0;
  virtual void infer(
    const std::vector<StereoDepthPair> & pairs,
    std::vector<StereoDepthResult> & out) = 0;
};

/** Thins a camera's frames to a rate, by their stamps. A quarter period of slack: a frame that comes a
 *  little early is taken, and the due times stay on their grid, so jitter does not cost whole frames. */
class RateGate
{
public:
  bool due(int64_t stamp_ns, int64_t period_ns)
  {
    if (next_ns_ != 0 && stamp_ns + period_ns / 4 < next_ns_ && next_ns_ - stamp_ns <= 2 * period_ns) {
      return false;
    }
    const bool on_grid = next_ns_ != 0 && std::abs(stamp_ns - next_ns_) <= period_ns;
    next_ns_ = (on_grid ? next_ns_ : stamp_ns) + period_ns;
    return true;
  }

private:
  int64_t next_ns_{0};
};

}  // namespace composite_sensing

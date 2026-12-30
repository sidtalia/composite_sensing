#pragma once

#include <cmath>
#include <limits>

namespace composite_sensing {

/**
 * Metric depth for rectified stereo. disparity_px is in the same x-axis as fx_px.
 * Non-finite, non-positive, or above max_disparity_px becomes NaN (not a fake range).
 */
inline float disparity_to_depth_m(
  float disparity_px, float fx_px, float baseline_m, float max_disparity_px)
{
  if (!(fx_px > 0.f) || !(baseline_m > 0.f) || !(max_disparity_px > 0.f)) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  if (!std::isfinite(disparity_px) || !(disparity_px > 0.f) ||
    disparity_px > max_disparity_px)
  {
    return std::numeric_limits<float>::quiet_NaN();
  }
  return fx_px * baseline_m / disparity_px;
}

}  // namespace composite_sensing

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <tf2/LinearMath/Transform.h>

namespace composite_sensing
{

/**
 * First-order low-pass on the published map<-odom (prior<-odom) transform. The localizer does not see it: it only
 * smooths what the node publishes, because map<-odom (the odom drift) can only change slowly.
 * Per output: D = F^-1 * raw, expressed at the robot (Db = B^-1 * D * B, B = odom<-base), scaled by
 * a = 1 - exp(-dt / tau) (rotation slerp, translation * a): F <- F * B * Db^a * B^-1. (Scaling in SE(3) commutes
 * with the change of frame, so this equals filtering about the odom origin to first order; checked on bag 0830.)
 * a = 1 gives raw. tau <= 0: off (pass-through). reset(): the next value is taken as is (seed, relocalisation).
 */
class MapOdomLowpass
{
public:
  void set_tau(double tau_s) {tau_s_ = tau_s;}
  double tau() const {return tau_s_;}
  void reset() {have_ = false;}

  tf2::Transform update(const tf2::Transform & raw, const tf2::Transform & odom_base, int64_t stamp_ns)
  {
    if (tau_s_ <= 0.0 || !have_ || stamp_ns <= last_ns_) {
      if (!have_ || tau_s_ <= 0.0) {
        f_ = raw;
        have_ = true;
      }
      last_ns_ = std::max(last_ns_, stamp_ns);
      return f_;
    }
    const double dt = static_cast<double>(stamp_ns - last_ns_) * 1e-9;
    last_ns_ = stamp_ns;
    const double a = 1.0 - std::exp(-dt / tau_s_);
    const tf2::Transform Db = odom_base.inverse() * (f_.inverse() * raw) * odom_base;
    const tf2::Quaternion I(0, 0, 0, 1);
    tf2::Quaternion q = Db.getRotation();
    if (q.w() < 0.0) {
      q = tf2::Quaternion(-q.x(), -q.y(), -q.z(), -q.w());
    }
    const tf2::Transform Dba(I.slerp(q, a).normalized(), Db.getOrigin() * a);
    f_ = f_ * odom_base * Dba * odom_base.inverse();
    f_.setRotation(f_.getRotation().normalized());
    return f_;
  }

private:
  double tau_s_{0.0};
  bool have_{false};
  int64_t last_ns_{0};
  tf2::Transform f_{};
};

}  // namespace composite_sensing

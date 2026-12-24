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
 * Per output: a = 1 - exp(-dt / tau); translation moves a of the way to the new value, rotation slerps by a.
 * tau <= 0: off (pass-through). reset(): the next value is taken as is (after a seed or a relocalisation).
 */
class MapOdomLowpass
{
public:
  void set_tau(double tau_s) {tau_s_ = tau_s;}
  double tau() const {return tau_s_;}
  void reset() {have_ = false;}

  tf2::Transform update(const tf2::Transform & raw, int64_t stamp_ns)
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
    const tf2::Vector3 p = f_.getOrigin() + (raw.getOrigin() - f_.getOrigin()) * a;
    tf2::Quaternion qr = raw.getRotation();
    const tf2::Quaternion qf = f_.getRotation();
    if (qf.dot(qr) < 0.0) {
      qr = tf2::Quaternion(-qr.x(), -qr.y(), -qr.z(), -qr.w());
    }
    f_ = tf2::Transform(qf.slerp(qr, a).normalized(), p);
    return f_;
  }

private:
  double tau_s_{0.0};
  bool have_{false};
  int64_t last_ns_{0};
  tf2::Transform f_{};
};

}  // namespace composite_sensing

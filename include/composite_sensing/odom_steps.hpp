#pragma once

#include <cstdint>
#include <deque>
#include <vector>

#include <tf2/LinearMath/Transform.h>

#include "composite_sensing/mesh_localizer_backend.hpp"

namespace composite_sensing
{

/**
 * Stamps of the odom<-base messages, so the motion between two scans can be replayed one odom message at a time.
 * push() keeps them sorted (drops duplicates and anything older than the newest); prune() forgets what a scan used.
 */
class OdomStampQueue
{
public:
  void push(int64_t ns)
  {
    if (q_.empty() || ns > q_.back()) {
      q_.push_back(ns);
    }
    while (q_.size() > kMax) {
      q_.pop_front();
    }
  }
  void prune(int64_t upto_ns)
  {
    while (!q_.empty() && q_.front() <= upto_ns) {
      q_.pop_front();
    }
  }
  const std::deque<int64_t> & stamps() const {return q_;}

private:
  static constexpr size_t kMax = 4096;  // ~20 s at 200 Hz
  std::deque<int64_t> q_;
};

/**
 * The odom steps from T0 (at t0) to T1 (at t1) through every queued odom stamp strictly between them. lookup(ns, T)
 * returns the odom<-base pose at an odom stamp (false: that sample is skipped). The steps compose to T0^-1 * T1.
 */
template<class Lookup>
std::vector<OdomStep> odom_steps(
  const OdomStampQueue & q, int64_t t0, const tf2::Transform & T0, int64_t t1, const tf2::Transform & T1,
  Lookup && lookup)
{
  std::vector<OdomStep> out;
  auto add = [&out](const tf2::Transform & A, const tf2::Transform & B, int64_t dt_ns) {
      const tf2::Transform D = A.inverse() * B;
      OdomStep s;
      s.dt = static_cast<double>(dt_ns) * 1e-9;
      s.translation = {D.getOrigin().x(), D.getOrigin().y(), D.getOrigin().z()};
      const tf2::Quaternion r = D.getRotation();
      s.rotation_xyzw = {r.x(), r.y(), r.z(), r.w()};
      out.push_back(s);
    };
  if (t1 <= t0) {
    return out;
  }
  tf2::Transform prev = T0;
  int64_t prev_ns = t0;
  for (const int64_t ns : q.stamps()) {
    if (ns <= t0) {
      continue;
    }
    if (ns >= t1) {
      break;
    }
    tf2::Transform T;
    if (!lookup(ns, T)) {
      continue;
    }
    add(prev, T, ns - prev_ns);
    prev = T;
    prev_ns = ns;
  }
  add(prev, T1, t1 - prev_ns);
  return out;
}

}  // namespace composite_sensing

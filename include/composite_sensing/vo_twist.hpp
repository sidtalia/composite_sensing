#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include <Eigen/Dense>
#include <geometry_msgs/msg/twist_with_covariance.hpp>

#include "composite_sensing/frame_conventions.hpp"

namespace composite_sensing
{

/**
 * Covariance (m²) of the world position (FLU) of a point fixed to the camera, at t_world, from the cuVSLAM VO covariance.
 * cuVSLAM perturbs the pose about the world origin (x right, y up, z back), then converts that to roll/pitch/yaw + V(w)
 * (PoseCovToRollPitchYawCov). Undo the conversion, then move the result from the origin to the point.
 */
inline Eigen::Matrix3d vo_position_cov(
  const cuvslam::Pose & vo, const float * cov_cuv, const std::array<double, 3> & t_world)
{
  using M3 = Eigen::Matrix3d;
  using V3 = Eigen::Vector3d;
  const auto skew = [](const V3 & v) {
      M3 m;
      m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
      return m;
    };
  const M3 S = V3(1, -1, -1).asDiagonal();  // OpenCV axes ↔ cuVSLAM internal axes
  const M3 R = S * Eigen::Quaterniond(vo.rotation[3], vo.rotation[0], vo.rotation[1], vo.rotation[2])
    .normalized().toRotationMatrix() * S;
  const Eigen::AngleAxisd aa(R);
  const double f = aa.angle();
  const double s = f > 1e-6 ? std::sin(f) / f : 1.0, c = f > 1e-6 ? (1.0 - std::cos(f)) / f : 0.0;
  const M3 V = s * M3::Identity() + (1.0 - s) * aa.axis() * aa.axis().transpose() + c * skew(aa.axis());
  // World rotation per unit roll, pitch, yaw (R = Rz Ry Rx).
  const double pitch = std::asin(std::clamp(-R(2, 0), -1.0, 1.0)), yaw = std::atan2(R(1, 0), R(0, 0));
  M3 E;
  E.col(0) = V3(std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch), -std::sin(pitch));
  E.col(1) = V3(-std::sin(yaw), std::cos(yaw), 0);
  E.col(2) = V3::UnitZ();
  const M3 Vi = V.inverse();
  const M3 world_from_flu = S * Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(kROpticalFromFlu.data());
  Eigen::Matrix<double, 3, 6> J;
  J.leftCols<3>() = skew(world_from_flu * Eigen::Map<const V3>(t_world.data())) * Vi * E;
  J.rightCols<3>() = -Vi;
  const Eigen::Matrix<double, 6, 6> C =
    Eigen::Map<const Eigen::Matrix<float, 6, 6, Eigen::RowMajor>>(cov_cuv).cast<double>();
  return world_from_flu.transpose() * (J * C * J.transpose()) * world_from_flu;
}

/** Body-frame linear velocity from consecutive poses. Feed every tracked frame; reset() when tracking is lost. */
class PoseTwist
{
public:
  void reset() {prev_ns_ = 0;}

  /** pos_cov: world position covariance of one frame, or nullptr when unknown. */
  geometry_msgs::msg::TwistWithCovariance update(
    const std::array<double, 3> & t, const std::array<double, 4> & q, int64_t stamp_ns, const Eigen::Matrix3d * pos_cov)
  {
    geometry_msgs::msg::TwistWithCovariance out;
    out.covariance[0] = -1.0;  // unknown
    const double dt = static_cast<double>(stamp_ns - prev_ns_) * 1e-9;
    if (prev_ns_ > 0 && dt > 1e-6) {
      const auto v = world_to_body(q, {(t[0] - prev_t_[0]) / dt, (t[1] - prev_t_[1]) / dt, (t[2] - prev_t_[2]) / dt});
      out.twist.linear.x = v[0];
      out.twist.linear.y = v[1];
      out.twist.linear.z = v[2];
      if (pos_cov) {
        const Eigen::Matrix3d R = Eigen::Quaterniond(q[3], q[0], q[1], q[2]).toRotationMatrix();
        // Both frames carry the one-frame error, hence 2. This is what cuVSLAM claims, not the calibrated error.
        const Eigen::Matrix3d C = R.transpose() * *pos_cov * R * (2.0 / (dt * dt));
        if (C.allFinite() && C.diagonal().minCoeff() > 0.0) {
          for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
              out.covariance[i * 6 + j] = C(i, j);
            }
            out.covariance[(i + 3) * 7] = 1e6;  // angular velocity is not filled
          }
        }
      }
    }
    prev_t_ = t;
    prev_ns_ = stamp_ns;
    return out;
  }

private:
  std::array<double, 3> prev_t_{};
  int64_t prev_ns_{0};
};

}  // namespace composite_sensing

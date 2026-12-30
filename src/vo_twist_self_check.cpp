// Self-check of vo_twist.hpp. Exit 0 = pass.
#include <cstdio>
#include "composite_sensing/vo_twist.hpp"

using namespace composite_sensing;
using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;
using M6 = Eigen::Matrix<double, 6, 6>;

static M3 skew(const V3 & v) {M3 m; m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0; return m;}
static V3 rpy(const V3 & w)
{
  const M3 R = Eigen::AngleAxisd(w.norm(), w.normalized()).toRotationMatrix();
  return {std::atan2(R(2, 1), R(2, 2)), std::asin(-R(2, 0)), std::atan2(R(1, 0), R(0, 0))};
}

int main()
{
  const M3 S = V3(1, -1, -1).asDiagonal();
  double worst = 0.0;
  for (double heading : {5., 60., 85., 95., 130., 170.}) {
    for (double dist : {1., 30.}) {
      // Pose in cuVSLAM internal axes (y up), with some roll and pitch, dist metres from the start.
      const M3 Ri = (Eigen::AngleAxisd(heading * M_PI / 180, V3::UnitY()) * Eigen::AngleAxisd(.1, V3::UnitX()) *
        Eigen::AngleAxisd(-.05, V3::UnitZ())).toRotationMatrix();
      const V3 pi(dist, .3, -dist);
      // Truth: 3, 2, 5 mm along the internal world axes at the camera, and 0.5 mrad of rotation about the camera.
      M6 C = M6::Zero();
      C.topLeftCorner<3, 3>() = M3::Identity() * 2.5e-7;
      C.bottomRightCorner<3, 3>() = V3(9e-6, 4e-6, 25e-6).asDiagonal();
      M6 A = M6::Identity();  // move it to the world origin: v_origin = v_camera - w x p
      A.bottomLeftCorner<3, 3>() = skew(pi);
      const M6 C0 = A * C * A.transpose();
      // cuVSLAM's conversion to roll/pitch/yaw, by finite differences.
      const Eigen::AngleAxisd aa(Ri);
      const V3 w = aa.angle() * aa.axis();
      const double f = aa.angle(), s = std::sin(f) / f, c = (1 - std::cos(f)) / f;
      M6 J = M6::Zero();
      for (int k = 0; k < 3; ++k) {
        const V3 e = V3::Unit(k) * 1e-6;
        V3 d = rpy(w + e) - rpy(w - e);
        for (int i = 0; i < 3; ++i) {d[i] = std::remainder(d[i], 2 * M_PI);}
        J.block<3, 1>(0, k) = d / 2e-6;
      }
      J.bottomRightCorner<3, 3>() = s * M3::Identity() + (1 - s) * aa.axis() * aa.axis().transpose() + c * skew(aa.axis());
      const Eigen::Matrix<float, 6, 6, Eigen::RowMajor> pub = (J * C0 * J.transpose()).cast<float>();

      const Eigen::Quaternionf q(Eigen::Matrix3d(S * Ri * S).cast<float>());
      const V3 p = S * pi;
      cuvslam::Pose pose;
      pose.rotation = {q.x(), q.y(), q.z(), q.w()};
      pose.translation = {float(p.x()), float(p.y()), float(p.z())};
      std::array<double, 3> t{};
      std::array<double, 4> qf{};
      optical_pose_to_ros_flu(pose, t, qf);
      const M3 got = vo_position_cov(pose, pub.data(), t);
      // FLU: x = -internal z, y = -internal x, z = internal y.
      const V3 err = (got.diagonal().cwiseSqrt() - V3(5e-3, 3e-3, 2e-3)).cwiseAbs();
      worst = std::max(worst, err.maxCoeff());
      std::printf("heading %4.0f distance %3.0f m: sigma mm %.2f %.2f %.2f (want 5 3 2)\n", heading, dist,
        1e3 * std::sqrt(got(0, 0)), 1e3 * std::sqrt(got(1, 1)), 1e3 * std::sqrt(got(2, 2)));
    }
  }
  bool ok = worst < 2e-4;

  // 2 m/s forward at yaw 90 deg: world +y, body +x. 10 mm forward and 1 mm sideways sigma, 60 Hz.
  PoseTwist tw;
  const std::array<double, 4> q{0, 0, std::sqrt(.5), std::sqrt(.5)};
  M3 cov = V3(1e-6, 1e-4, 1e-6).asDiagonal();
  ok &= tw.update({0, 0, 0}, q, 1000000000, &cov).covariance[0] == -1.0;
  auto m = tw.update({0, 2. / 60, 0}, q, 1016666667, &cov);
  ok &= std::abs(m.twist.linear.x - 2) < 1e-4 && std::abs(m.twist.linear.y) < 1e-6;
  ok &= std::abs(std::sqrt(m.covariance[0]) - .01 * 60 * std::sqrt(2.)) < 1e-3;
  ok &= std::abs(std::sqrt(m.covariance[7]) - .001 * 60 * std::sqrt(2.)) < 1e-3;
  tw.reset();
  ok &= tw.update({9, 9, 9}, q, 1033333333, &cov).twist.linear.x == 0.0;  // no velocity across a tracking loss
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

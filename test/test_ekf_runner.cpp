// The real EkfRunner on a made-up drive: the car stands, then drives north-west at 3 m/s. FAST-LIO at 10 Hz and 100 ms
// late, cuVSLAM with a right velocity and a pose that runs away. The EKF must follow FAST-LIO, use the velocity in the body
// frame, ignore the cuVSLAM pose, start only with a pose, and ask for a reset once pose and velocity are both gone.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <mutex>

#include "composite_sensing/fcu/ekf_runner.hpp"

using namespace composite_sensing::fcu;

namespace
{
constexpr double kSpeed = 3.0, kAccel = 1.5, kStand = 1.0, kYaw = 2.356194;  // ENU
int failures = 0;

void check(bool ok, const char * what, double value)
{
  std::printf("%s %s (%.3f)\n", ok ? "ok  " : "FAIL", what, value);
  failures += !ok;
}

struct Run
{
  bool fuse_lio{true};
  double seconds{20.0};
  double lio_until{1e9};  // FAST-LIO goes silent
  double pose_from{0.0};  // the first pose comes this late; the car drives off kStand later
  bool moving{false};     // already at full speed at time 0
  double gap_from{1e9}, gap_to{1e9};  // neither pose nor velocity
  double reset_at{1e9};
};

struct Result
{
  nav_msgs::msg::Odometry last;
  uint64_t n{0};
  double first{0.0};  // time of the first odometry
  double err{0.0};    // last position minus the true one
  double lost_at{0.0};  // 0: never after the start
  bool lost{false};   // at the end
  bool lost_before_start{true};  // on every IMU sample before the first pose
};

Result drive(const Run & run)
{
  FcuBus bus;
  EkfRunner::Config c;
  c.fuse_lio = run.fuse_lio;
  c.enable_baro = c.enable_gps = c.fuse_mag = false;
  c.ekf_odom_hz = 200;
  c.vslam_pos_delay_ms = c.vslam_vel_delay_ms = c.vslam_yaw_delay_ms = 20;
  c.ekf_cpu = -1;
  std::mutex mu;
  std::condition_variable cv;
  Result r;
  const auto stamp = [](double t) {return rclcpp::Time(static_cast<int64_t>((1000.0 + t) * 1e9), RCL_ROS_TIME);};
  EkfRunner ekf(rclcpp::get_logger("ekf"));
  ekf.start(
    bus, c, [&](const nav_msgs::msg::Odometry & m) {
      std::lock_guard<std::mutex> l(mu);
      r.last = m;
      if (++r.n == 1) {
        r.first = rclcpp::Time(m.header.stamp).seconds() - 1000.0;
      }
      cv.notify_all();
    });
  const double t_go = run.moving ? -100.0 : run.pose_from + kStand, ramp = kSpeed / kAccel;
  const auto speed = [&](double t) {return kAccel * std::clamp(t - t_go, 0.0, ramp);};
  const auto dist = [&](double t) {
      const double a = std::clamp(t - t_go, 0.0, ramp);
      return 0.5 * kAccel * a * a + kSpeed * std::max(0.0, t - t_go - ramp);
    };
  const auto sample = [&](double t, double t_pose) {
      ExtNavSample s;
      s.stamp = stamp(t);
      s.pos_enu[0] = static_cast<float>(dist(t_pose) * std::cos(kYaw));
      s.pos_enu[1] = static_cast<float>(dist(t_pose) * std::sin(kYaw));
      s.vel_body[0] = static_cast<float>(speed(t_pose));
      s.quat_wxyz[0] = static_cast<float>(std::cos(kYaw / 2));
      s.quat_wxyz[3] = static_cast<float>(std::sin(kYaw / 2));
      s.has_vel = true;
      return s;
    };
  const int steps = static_cast<int>(run.seconds * 200);
  for (int i = 0; i < steps; ++i) {
    const double t = i * 0.005;
    MagSample mag;  // field north and down, seen by a car that looks north-west
    mag.stamp = stamp(t);
    mag.mx = static_cast<float>(20e-6 * std::sin(kYaw));
    mag.my = static_cast<float>(20e-6 * std::cos(kYaw));
    mag.mz = -45e-6f;
    bus.mag.write(mag);
    const bool gap = t >= run.gap_from && t < run.gap_to;
    if (!gap && i % 12 == 0 && t > 0.02 && (run.fuse_lio || t >= run.pose_from)) {
      ExtNavSample s = sample(t, t - 0.02);
      s.pos_enu[0] += static_cast<float>(run.fuse_lio ? 1.0 * t : 0.0);  // runs away at 1 m/s
      s.vel_sigma_mps = 0.16f;
      bus.ext_nav.write(s);
    }
    if (!gap && i % 20 == 0 && t > 0.1 && t >= run.pose_from && t < run.lio_until) {
      ExtNavSample s = sample(t - 0.1, t - 0.1);
      s.pos_sigma_m = s.yaw_sigma_rad = 0.05f;
      bus.lio.write(s);
    }
    if (std::abs(t - run.reset_at) < 1e-6) {
      ekf.hard_restart(bus);
    }
    ImuSample imu;
    imu.stamp = mag.stamp;
    imu.time_boot_ms = static_cast<uint32_t>(1000000 + i * 5);
    imu.ax = static_cast<float>((speed(t + 0.005) - speed(t)) / 0.005);
    imu.az = 9.80665f;
    std::unique_lock<std::mutex> l(mu);
    const uint64_t before = r.n;
    l.unlock();
    bus.imu.write(imu);
    l.lock();
    cv.wait_for(l, std::chrono::milliseconds(before ? 200 : 3), [&] {return r.n > before;});
    if (i > 0 && t < run.pose_from) {
      r.lost_before_start &= bus.ekf_lost;
    }
    if (r.n > 0 && r.lost_at == 0.0 && bus.ekf_lost) {
      r.lost_at = t;
    }
  }
  r.lost = bus.ekf_lost;
  ekf.stop();
  const double d = dist((steps - 1) * 0.005);
  r.err = std::hypot(
    r.last.pose.pose.position.x - d * std::cos(kYaw), r.last.pose.pose.position.y - d * std::sin(kYaw));
  return r;
}
}  // namespace

int main()
{
  Result r = drive({});
  check(r.err < 0.15, "FAST-LIO pose, its 100 ms delay taken out: position error m", r.err);
  check(std::abs(r.last.twist.twist.linear.x - kSpeed) < 0.1, "forward speed", r.last.twist.twist.linear.x);
  check(std::abs(r.last.twist.twist.linear.y) < 0.1, "no sideways speed", r.last.twist.twist.linear.y);
  r = drive({true, 20.0, 10.0});
  check(r.err < 1.0, "FAST-LIO lost for 10 s, cuVSLAM velocity carries on: position error m", r.err);
  r = drive({false});
  check(r.err < 0.15, "no lidar, cuVSLAM pose: position error m", r.err);
  check(std::abs(r.last.twist.twist.linear.x - kSpeed) < 0.1, "no lidar: forward speed", r.last.twist.twist.linear.x);
  for (const bool lio : {true, false}) {
    r = drive({lio, 15.0, 1e9, 3.0});
    check(r.first >= 3.0 && r.first < 3.2, "first pose at 3 s: the EKF starts then, not before", r.first);
    check(r.err < 0.15, "and follows it: position error m", r.err);
    check(r.lost_before_start && !r.lost, "lost until the first pose, so no auto; then not", r.lost_before_start);
  }
  for (const bool lio : {true, false}) {
    r = drive({lio, 10.0, 1e9, 0.0, true});
    check(
      std::abs(r.last.twist.twist.linear.x - kSpeed) < 0.1, "start at full speed: forward speed",
      r.last.twist.twist.linear.x);
  }
  check(!r.lost && r.lost_at == 0.0, "never lost with good inputs", r.lost_at);
  Run gap;
  gap.gap_from = 8.0;
  gap.gap_to = 11.0;
  r = drive(gap);
  check(
    r.lost && std::abs(r.lost_at - 9.0) < 0.15, "no pose and no velocity: lost after 1 s, also when they return",
    r.lost_at);
  gap.reset_at = 12.0;
  r = drive(gap);
  check(
    !r.lost && std::abs(r.last.twist.twist.linear.x - kSpeed) < 0.1, "a reset while driving ends it",
    r.last.twist.twist.linear.x);
  const double s = vslam_vel_sigma(0.0), l = vslam_vel_sigma(2.0);
  check(std::abs(s - 0.16) < 1e-9 && std::abs(l - 0.412) < 1e-3, "cuVSLAM velocity sigma map at a claimed 2 m/s", l);
  return failures != 0;
}

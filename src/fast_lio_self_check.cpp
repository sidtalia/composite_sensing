#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include <Eigen/Geometry>

#include "composite_sensing/fast_lio_odometry.hpp"
#include "composite_sensing/lio_slam.hpp"

static int check_align()
{
  Eigen::Isometry3d T_base_imu = Eigen::Isometry3d::Identity();
  T_base_imu.translation() = Eigen::Vector3d(0.1, 0.02, 0.05);
  T_base_imu.linear() =
    Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
  T_odom_base.translation() = Eigen::Vector3d(1.0, 2.0, 0.0);
  T_odom_base.linear() =
    Eigen::AngleAxisd(1.2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  Eigen::Isometry3d T_lio = Eigen::Isometry3d::Identity();
  T_lio.translation() = Eigen::Vector3d(4.0, -1.0, 0.2);
  const Eigen::Isometry3d latch =
    composite_sensing::latch_odom_from_lio(T_odom_base, T_base_imu, T_lio);
  const Eigen::Isometry3d back =
    composite_sensing::lio_base_in_odom(latch, T_lio, T_base_imu);
  if ((back.translation() - T_odom_base.translation()).norm() > 1e-9) {
    std::fprintf(stderr, "fast-lio align: latch does not reproduce ekf pose\n");
    return 1;
  }
  Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
  delta.translation() = Eigen::Vector3d(0.5, 0.0, 0.0);
  const Eigen::Isometry3d T_odom_base2 = T_odom_base * delta;
  const Eigen::Isometry3d T_lio2 = latch.inverse() * T_odom_base2 * T_base_imu;
  const Eigen::Isometry3d got =
    composite_sensing::lio_base_in_odom(latch, T_lio2, T_base_imu);
  if ((got.translation() - T_odom_base2.translation()).norm() > 1e-9 ||
    (got.linear() - T_odom_base2.linear()).norm() > 1e-9)
  {
    std::fprintf(stderr, "fast-lio align: motion is not rigid in odom\n");
    return 1;
  }
  return 0;
}

// Upside-down, pitched IMU on a base with a 5 deg slope: the level frame must see that slope, no yaw, no offset.
static int check_level()
{
  using Eigen::AngleAxisd;
  using Eigen::Vector3d;
  Eigen::Isometry3d T_base_imu = Eigen::Isometry3d::Identity();
  T_base_imu.linear() =
    (AngleAxisd(-0.24, Vector3d::UnitY()) * AngleAxisd(M_PI, Vector3d::UnitX())).toRotationMatrix();
  T_base_imu.translation() = Vector3d(0.11, 0.02, 0.1);
  Eigen::Isometry3d T_world_base = Eigen::Isometry3d::Identity();
  T_world_base.linear() =
    (AngleAxisd(2.0, Vector3d::UnitZ()) * AngleAxisd(0.0873, Vector3d::UnitY())).toRotationMatrix();
  const Eigen::Isometry3d T_world_imu = T_world_base * T_base_imu;  // the LIO world is the first IMU frame
  const Vector3d g = T_world_imu.linear().transpose() * Vector3d(0, 0, -9.81);
  const Eigen::Isometry3d L =
    composite_sensing::level_start(Eigen::Isometry3d::Identity(), g, T_base_imu);
  const Eigen::Isometry3d T =
    composite_sensing::lio_base_in_odom(L, Eigen::Isometry3d::Identity(), T_base_imu);
  const Eigen::Matrix3d want = AngleAxisd(0.0873, Vector3d::UnitY()).toRotationMatrix();
  if ((T.linear() - want).norm() > 1e-6 || T.translation().norm() > 1e-9) {
    std::fprintf(stderr, "fast-lio level frame: wrong start pose\n");
    return 1;
  }
  return 0;
}

static int check_cov()
{
  Eigen::Matrix<double, 23, 23> P = Eigen::Matrix<double, 23, 23>::Zero();
  P.block<3, 3>(12, 12) = Eigen::Vector3d(4.0, 0.0, 0.0).asDiagonal();
  const Eigen::Matrix3d R =
    Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  std::array<double, 36> twist{};
  composite_sensing::lio_twist_cov(P, R, twist);
  const bool ok =
    std::fabs(twist[7] - 4.0) < 1e-9 &&
    std::fabs(twist[0]) < 1e-9 &&
    std::fabs(twist[35] - 1e3) < 1e-9;
  if (!ok) {
    std::fprintf(stderr, "fast-lio cov: twist block is in the wrong frame\n");
    return 1;
  }
  return 0;
}

// A still robot: sigma 0.05 m. One scan with half the IMU samples past 4 g, up and down in turn: the clip term.
static int check_sigma()
{
  composite_sensing::FastLioOdometry lio(composite_sensing::FastLioConfig{});
  double sigma[8] = {};
  for (int s = 0; s < 8; ++s) {
    const int64_t beg = 1000000000LL + s * 100000000LL;
    std::vector<composite_sensing::LidarImuSample> imu(20);
    for (int i = 0; i < 20; ++i) {
      auto & m = imu[static_cast<size_t>(i)];
      m.timestamp_ns = beg + i * 5000000LL;
      m.az = 9.81f;
      m.ax = s == 7 && i % 2 ? (i % 4 == 1 ? 40.f : -40.f) : 0.f;
    }
    composite_sensing::LidarFrame cloud;
    cloud.timestamp_ns = beg;
    for (int k = 0; k < 900; ++k) {
      composite_sensing::LidarPoint q;
      q.x = 5.f;
      q.y = 0.2f * static_cast<float>(k / 30);
      q.z = -3.f + 0.2f * static_cast<float>(k % 30);
      q.time_offset_s = 0.0001f * static_cast<float>(k);
      cloud.points.push_back(q);
    }
    auto out = lio.push_imu(imu);
    for (auto & o : lio.push_cloud(cloud)) {
      out.push_back(std::move(o));
    }
    for (const auto & o : out) {
      sigma[s] = o.odom.valid ? std::sqrt(o.odom.pose_cov[0]) : 0.0;
    }
  }
  if (std::fabs(sigma[6] - 0.05) > 2e-3 || sigma[7] < 0.08 || sigma[7] > 0.1) {
    std::fprintf(stderr, "fast-lio sigma: still %.4f m, clipping %.4f m\n", sigma[6], sigma[7]);
    return 1;
  }
  return 0;
}

static int check_point_noise()
{
  std::mt19937 quiet(1);
  float x = 1.f;
  float y = 2.f;
  float z = 3.f;
  composite_sensing::add_lidar_point_noise(x, y, z, quiet, 0.f);
  if (x != 1.f || y != 2.f || z != 3.f) {
    std::fprintf(stderr, "fast-lio noise: sigma 0 changed a point\n");
    return 1;
  }
  std::mt19937 a(7);
  std::mt19937 b(7);
  float x2 = 1.f;
  float y2 = 2.f;
  float z2 = 3.f;
  composite_sensing::add_lidar_point_noise(x, y, z, a, 0.05f);
  composite_sensing::add_lidar_point_noise(x2, y2, z2, b, 0.05f);
  if (x != x2 || y != y2 || z != z2 || (x == 1.f && y == 2.f && z == 3.f)) {
    std::fprintf(stderr, "fast-lio noise: seed did not repeat, or noise was zero\n");
    return 1;
  }
  return 0;
}

static int check_scan_context()
{
  std::vector<std::array<float, 3>> a;
  a.reserve(120);
  for (int s = 0; s < 60; ++s) {
    const float ang = static_cast<float>(
      -M_PI + (static_cast<double>(s) + 0.5) * (2.0 * M_PI / 60.0));
    const float c = std::cos(ang);
    const float sn = std::sin(ang);
    // Two rings, sector-dependent shape. Cosine of a column ignores a
    // single shared scale, so the ratio across rings has to change.
    a.push_back({10.f * c, 10.f * sn, 0.2f * static_cast<float>(s + 1)});
    a.push_back({30.f * c, 30.f * sn, 0.2f * static_cast<float>(60 - s)});
  }
  const float c30 = std::cos(static_cast<float>(M_PI / 6.0));
  const float s30 = std::sin(static_cast<float>(M_PI / 6.0));
  std::vector<std::array<float, 3>> b;
  b.reserve(a.size());
  for (const auto & p : a) {
    b.push_back({c30 * p[0] - s30 * p[1], s30 * p[0] + c30 * p[1], p[2]});
  }
  const auto ca = composite_sensing::make_scan_context(a);
  const auto cb = composite_sensing::make_scan_context(b);
  int shift = -1;
  const float d = composite_sensing::scan_context_distance(ca, cb, shift);
  int shift0 = -1;
  const float d0 = composite_sensing::scan_context_distance(ca, ca, shift0);
  if (d0 > 0.05f || shift0 != 0 || d > 0.05f || std::abs(shift - 5) > 1) {
    std::fprintf(
      stderr, "fast-lio slam: scan context shift=%d dist=%.3f identical dist=%.3f\n",
      shift, d, d0);
    return 1;
  }
  return 0;
}

// Flat ground with 25 random walls.
static std::vector<Eigen::Vector3f> make_yard(uint32_t seed)
{
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<Eigen::Vector3f> world;
  for (float x = -30.f; x <= 30.f; x += 0.25f) {
    for (float y = -30.f; y <= 30.f; y += 0.25f) {
      world.emplace_back(x, y, -0.5f);
    }
  }
  for (int w = 0; w < 25; ++w) {  // wall segments, random place and heading, 1-6 m long, 3 m tall
    const Eigen::Vector2f c(25.f * u(rng), 25.f * u(rng));
    const float th = 3.2f * u(rng);
    const Eigen::Vector2f dir(std::cos(th), std::sin(th));
    const float len = 3.5f + 2.5f * u(rng);
    for (float s = -len; s <= len; s += 0.1f) {
      for (float z = -0.5f; z <= 2.5f; z += 0.1f) {
        world.emplace_back(c.x() + s * dir.x(), c.y() + s * dir.y(), z);
      }
    }
  }
  return world;
}

// The yard from this lidar pose, one point per 0.5 m cell, as FAST-LIO hands over.
static std::vector<std::array<float, 3>> scan_at(
  const std::vector<Eigen::Vector3f> & world, const Eigen::Isometry3d & T)
{
  std::vector<std::array<float, 3>> out;
  std::set<std::array<int, 3>> cells;
  const Eigen::Isometry3f inv = T.inverse().cast<float>();
  for (const auto & p : world) {
    const Eigen::Vector3f q = inv * p;
    const Eigen::Vector3i c = (q / 0.5f).array().floor().cast<int>();
    if (q.norm() < 30.f && cells.insert({c.x(), c.y(), c.z()}).second) {
      out.push_back({q.x(), q.y(), q.z()});
    }
  }
  return out;
}

// Drive a 7.5 m circle through walls and posts, with odometry drifting 1 cm per metre in x.
// Back at the start, the loop must pull the last keyframe toward the truth.
static int check_loop_closure()
{
  const auto world = make_yard(7);
  std::mutex mu;
  std::vector<composite_sensing::SlamPose> last;
  int n_cb = 0;
  composite_sensing::LioSlam slam(
    Eigen::Isometry3d::Identity(), [&](const std::vector<composite_sensing::SlamPose> & p) {
      std::lock_guard<std::mutex> lk(mu);
      last = p;
      ++n_cb;
    });
  constexpr int kN = 44;  // chord 1.07 m on r = 7.5 m; keyframe kN is back at the start
  Eigen::Isometry3d truth;
  Eigen::Isometry3d odom;
  Eigen::Isometry3d prev = Eigen::Isometry3d::Identity();
  for (int k = 0; k <= kN; ++k) {
    const double a = 2.0 * M_PI * k / kN;
    truth = Eigen::Isometry3d::Identity();
    truth.translation() = Eigen::Vector3d(7.5 * std::sin(a), 7.5 - 7.5 * std::cos(a), 0.0);
    truth.linear() = Eigen::AngleAxisd(a, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    odom = truth;
    odom.translation().x() += 0.01 * k;
    composite_sensing::FastLioScan scan;
    scan.down = scan_at(world, truth);
    scan.keyframe = k;
    // As FAST-LIO does: its map holds the graph's pose of the last keyframe, its own new pose is
    // normalised. Rounding errors must not grow through this loop.
    const Eigen::Isometry3d map_prev = k > 0 ? last.back().T_world_imu : odom;
    const Eigen::Isometry3d now = map_prev * prev.inverse() * odom;
    scan.T_prev_kf = map_prev.inverse() * composite_sensing::iso_pose(
      now.translation(), Eigen::Quaterniond(now.linear()));
    prev = odom;
    scan.odom.valid = true;
    scan.odom.stamp_ns = k;
    scan.odom.T_map_imu = odom;
    scan.odom.position = odom.translation();
    scan.odom.orientation = Eigen::Quaterniond(odom.linear());
    slam.push(scan);
    for (int t = 0; t < 30000; ++t) {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (n_cb > k) {
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  std::lock_guard<std::mutex> lk(mu);
  const Eigen::Matrix3d R_last = last.back().T_world_imu.linear();
  if ((R_last.transpose() * R_last - Eigen::Matrix3d::Identity()).norm() > 1e-9) {
    std::fprintf(stderr, "fast-lio slam: keyframe rotations drift away from orthonormal\n");
    return 1;
  }
  const double e_odom = (odom.translation() - truth.translation()).norm();
  const double e_slam = last.size() == kN + 1 ?
    (last.back().T_world_imu.translation() - truth.translation()).norm() : 1e9;
  if (e_slam > 0.5 * e_odom) {
    std::fprintf(
      stderr, "fast-lio slam: loop not closed, keyframes=%zu odom err=%.3f slam err=%.3f\n",
      last.size(), e_odom, e_slam);
    return 1;
  }
  return 0;
}

// Save a map, reboot elsewhere in it in another world frame, and get located. A frozen GPS must not
// save, another yard must not be located, a broken file must not stop the session.
static int check_reboot()
{
  namespace fs = std::filesystem;
  using composite_sensing::LioSlamStatus;
  const fs::path dir = fs::temp_directory_path() / "fast_lio_self_check_maps";
  fs::remove_all(dir);
  fs::create_directories(dir);
  const auto yard = make_yard(7);
  const auto other = make_yard(8);
  // F: truth -> this session's world, tilted as FAST-LIO's is. Negative radius: backwards, turned by 2 rad.
  enum Gps {kNoGps, kFrozenGps, kGoodGps, kFarGps};
  const auto drive = [&](
    const std::vector<Eigen::Vector3f> & world, const Eigen::Isometry3d & F, double start,
    double radius, int n, Gps gps, const std::string & map_dir, double map_radius)
    {
      std::mt19937 rng(5);
      std::normal_distribution<double> noise(0.0, 0.2);
      std::atomic<int> n_cb{0};
      composite_sensing::LioSlam slam(
        Eigen::Isometry3d::Identity(),
        [&](const std::vector<composite_sensing::SlamPose> &) {++n_cb;}, map_dir, map_radius);
      Eigen::Isometry3d prev = Eigen::Isometry3d::Identity();
      for (int k = 0; k < n; ++k) {
        const double a = start + 1.05 * k / radius;
        Eigen::Isometry3d truth = Eigen::Isometry3d::Identity();
        truth.translation() = Eigen::Vector3d(
          std::abs(radius) * std::sin(a), -std::abs(radius) * std::cos(a), 0.0);
        truth.linear() = Eigen::AngleAxisd(
          radius > 0.0 ? a : a + 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        composite_sensing::FastLioScan scan;
        scan.down = scan_at(world, truth);
        scan.keyframe = k;
        scan.odom.valid = true;
        scan.odom.stamp_ns = 1000000000LL * (k + 1);
        scan.odom.T_map_imu = F * truth;
        scan.odom.orientation = Eigen::Quaterniond(scan.odom.T_map_imu.linear());
        scan.odom.gravity = F.linear() * Eigen::Vector3d(0.0, 0.0, -9.81);
        scan.T_prev_kf = k > 0 ? prev.inverse() * scan.odom.T_map_imu : prev;
        prev = scan.odom.T_map_imu;
        if (gps != kNoGps) {  // east/north = truth turned by 0.7 rad
          const Eigen::Vector3d e = gps == kFrozenGps ? Eigen::Vector3d::Zero() :
            Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ()) * truth.translation();
          slam.push_gps(
            {scan.odom.stamp_ns, (gps == kFarGps ? 47.70 : 47.65) + (e.y() + noise(rng)) / 111180.0,
              -122.3 + (e.x() + noise(rng)) / 75130.0, 40.0, 0.7, true});
        }
        slam.push(scan);
        for (int t = 0; t < 30000 && n_cb <= k; ++t) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));  // the save after the last one
      return slam.status();
    };
  const fs::path index = dir / "map.index";
  const auto index_size = [&] {return fs::exists(index) ? static_cast<long>(fs::file_size(index)) : 0L;};
  Eigen::Isometry3d Fa = Eigen::Isometry3d::Identity();
  Fa.linear() = (Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitX()) *
    Eigen::AngleAxisd(0.5, Eigen::Vector3d::UnitZ())).toRotationMatrix();
  Eigen::Isometry3d Fb = Eigen::Isometry3d::Identity();
  Fb.linear() = (Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitY()) *
    Eigen::AngleAxisd(2.5, Eigen::Vector3d::UnitZ())).toRotationMatrix();
  Fb.translation() = Eigen::Vector3d(40.0, -7.0, 2.0);
  int bad = 0;
  const auto expect = [&bad](bool ok, const char * what, const LioSlamStatus & s, long size) {
      if (!ok) {
        std::fprintf(
          stderr, "fast-lio reboot, %s: locate '%s' save '%s' error '%s' loaded=%d index=%ld B\n", what,
          s.locate.c_str(), s.save.c_str(), s.error.c_str(), s.loaded_keyframes, size);
        ++bad;
      }
    };

  // One lap with an 8 m radius: the keyframes behind leave memory, the first ones come back at the end.
  const LioSlamStatus paged = drive(yard, Fa, 0.0, 12.0, 75, kNoGps, "", 8.0);
  expect(paged.loaded_keyframes > 14 && paged.loaded_keyframes < 30, "paging", paged, 0);
  const LioSlamStatus frozen = drive(yard, Fa, 0.0, 12.0, 25, kFrozenGps, dir.string(), 100.0);
  expect(frozen.locate == "no map" && index_size() == 0, "frozen gps", frozen, index_size());
  const LioSlamStatus saved = drive(yard, Fa, 0.0, 12.0, 75, kGoodGps, dir.string(), 100.0);
  const long one = index_size();
  const double geo_err = Eigen::AngleAxisd(
    saved.geo.T_enu_map.linear() * Fa.linear() *
    Eigen::AngleAxisd(-0.7, Eigen::Vector3d::UnitZ())).angle();
  expect(one > 75 * 232 && geo_err < 0.05, "saving", saved, one);
  const LioSlamStatus no_gps = drive(yard, Fb, 2.0, -11.0, 3, kNoGps, dir.string(), 100.0);
  expect(no_gps.locate == "waiting for GPS" && index_size() == one, "no gps", no_gps, index_size());
  const LioSlamStatus lost = drive(other, Fb, 2.0, -11.0, 25, kGoodGps, dir.string(), 100.0);
  expect(lost.locate == "searching" && index_size() == one, "wrong yard", lost, index_size());
  // 5 km away: nothing to load, and its own map in the same file.
  const LioSlamStatus far = drive(other, Fb, 0.0, 12.0, 75, kFarGps, dir.string(), 100.0);
  const long two = index_size();
  expect(far.locate == "no map here" && two > one + 75 * 232, "far away", far, two);
  const LioSlamStatus found = drive(yard, Fb, 2.0, -11.0, 25, kGoodGps, dir.string(), 100.0);
  // The saved map's frame is east/north/up, so go through the fit that was saved with it.
  const Eigen::Isometry3d want = Fb * Fa.inverse() * saved.geo.T_enu_map.inverse();
  const double e_t = (found.T_map_old.translation() - want.translation()).norm();
  const double e_r = Eigen::AngleAxisd(want.linear().transpose() * found.T_map_old.linear()).angle();
  expect(
    found.locate == "located" && found.map_keyframes == 150 && found.loaded_keyframes <= 100 &&
    e_t < 0.3 && e_r < 0.03, "found", found, index_size());
  fs::resize_file(index, fs::file_size(index) / 2);
  const long half = index_size();
  const LioSlamStatus broken = drive(yard, Fb, 2.0, -11.0, 25, kGoodGps, dir.string(), 100.0);
  expect(
    broken.locate == "no map" && index_size() == half && broken.save.rfind("not saved", 0) == 0,
    "damaged file", broken, index_size());
  fs::remove_all(dir);
  if (bad > 0) {
    std::fprintf(
      stderr, "fast-lio reboot: heading err=%.3f, position in the old map off by %.3f m %.3f rad\n",
      geo_err, e_t, e_r);
  }
  return bad > 0;
}

// Drive 1 m/s down a room. Halfway, move the whole map: the smooth pose must carry on along the
// truth, and the map pose must be the moved one. Fails if map and filter state move differently.
static int check_correct()
{
  std::vector<Eigen::Vector3f> room;
  for (float a = -6.f; a <= 12.f; a += 0.3f) {
    for (float b = -4.f; b <= 4.f; b += 0.3f) {
      room.emplace_back(a, b, -1.f);
      room.emplace_back(a, -4.f, 0.4f * (b + 4.f) - 1.f);
      room.emplace_back(a, 4.f, 0.4f * (b + 4.f) - 1.f);
      room.emplace_back(-6.f, b, 0.12f * (a + 6.f) - 1.f);
      room.emplace_back(12.f, b, 0.12f * (a + 6.f) - 1.f);
    }
  }
  composite_sensing::FastLioOdometry lio{composite_sensing::FastLioConfig{}};
  Eigen::Isometry3d C = Eigen::Isometry3d::Identity();
  std::vector<Eigen::Isometry3d> kf;  // map pose of each keyframe
  double err = 0.0;
  double err_map = 0.0;
  int n_after = 0;
  for (int s = 0; s < 60; ++s) {
    const int64_t beg = 1000000000LL + s * 100000000LL;
    std::vector<composite_sensing::LidarImuSample> imu(20);
    for (int i = 0; i < 20; ++i) {
      imu[static_cast<size_t>(i)].timestamp_ns = beg + i * 5000000LL;
      imu[static_cast<size_t>(i)].az = 9.81f;
    }
    composite_sensing::LidarFrame cloud;
    cloud.timestamp_ns = beg;
    const float x = 0.1f * static_cast<float>(std::max(0, s - 5));
    for (const auto & p : room) {
      composite_sensing::LidarPoint q;
      q.x = p.x() - x;
      q.y = p.y();
      q.z = p.z();
      q.time_offset_s = 0.09f;  // the whole scan at its end: no motion inside it
      cloud.points.push_back(q);
    }
    auto out = lio.push_imu(imu);
    for (auto & o : lio.push_cloud(cloud)) {
      out.push_back(std::move(o));
    }
    for (const auto & o : out) {
      if (o.keyframe >= 0) {
        kf.push_back(o.odom.T_map_imu);
      }
      if (n_after > 0 || s == 59) {
        err = std::max(err, (o.odom.position - Eigen::Vector3d(
          std::round((static_cast<double>(o.odom.stamp_ns) * 1e-9 - 1.09) * 10.0 - 5.0) * 0.1,
          0.0, 0.0)).norm());
        const Eigen::Isometry3d want = C * composite_sensing::iso_pose(
          o.odom.position, o.odom.orientation);
        err_map = std::max(err_map, (want.translation() - o.odom.T_map_imu.translation()).norm());
        ++n_after;
      }
    }
    if (s == 35) {
      C.linear() = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      C.translation() = Eigen::Vector3d(1.0, 2.0, 0.1);
      std::vector<Eigen::Isometry3d> moved;
      for (const auto & T : kf) {
        moved.push_back(C * T);
      }
      lio.correct(moved);
      n_after = 1;
    }
  }
  if (kf.size() < 4 || n_after < 20 || err > 0.1 || err_map > 1e-3) {
    std::fprintf(
      stderr, "fast-lio correct: keyframes=%zu scans=%d smooth err=%.3f map err=%.4f\n",
      kf.size(), n_after, err, err_map);
    return 1;
  }
  return 0;
}

// A parked robot in a room loses the lidar cable for a while. Short: carries on. Long: every pose after it is
// marked invalid, because nothing measured the motion in between. And no queue grows while one input is missing.
static int check_dropout()
{
  const auto lidar_scan = [](int64_t beg) {
      composite_sensing::LidarFrame cloud;
      cloud.timestamp_ns = beg;
      for (float a = -6.f; a <= 6.f; a += 0.3f) {
        for (float b = -4.f; b <= 4.f; b += 0.3f) {
          for (const auto & p : {Eigen::Vector3f(a, b, -1.f), Eigen::Vector3f(a, -4.f, 0.4f * b),
              Eigen::Vector3f(-6.f, b, 0.2f * a)})
          {
            composite_sensing::LidarPoint q;
            q.x = p.x();
            q.y = p.y();
            q.z = p.z();
            q.time_offset_s = 0.09f;
            cloud.points.push_back(q);
          }
        }
      }
      return cloud;
    };
  int valid[2] = {0, 0};
  int invalid[2] = {0, 0};
  for (int long_gap = 0; long_gap < 2; ++long_gap) {
    composite_sensing::FastLioOdometry lio{composite_sensing::FastLioConfig{}};
    for (int s = 0; s < 50; ++s) {
      if (s >= 20 && s < (long_gap ? 35 : 25)) {
        continue;
      }
      const int64_t beg = 1000000000LL + s * 100000000LL;
      std::vector<composite_sensing::LidarImuSample> imu(20);
      for (int i = 0; i < 20; ++i) {
        imu[static_cast<size_t>(i)].timestamp_ns = beg + i * 5000000LL;
        imu[static_cast<size_t>(i)].az = 9.81f;
      }
      auto out = lio.push_imu(imu);
      for (auto & o : lio.push_cloud(lidar_scan(beg))) {
        out.push_back(std::move(o));
      }
      for (const auto & o : out) {
        if (s > 36) {
          ++(o.odom.valid ? valid : invalid)[long_gap];
        }
      }
    }
  }
  composite_sensing::FastLioOdometry lio{composite_sensing::FastLioConfig{}};
  for (int s = 0; s < 60; ++s) {
    lio.push_cloud(lidar_scan(1000000000LL + s * 100000000LL));
  }
  if (valid[0] < 10 || invalid[0] > 0 || valid[1] > 0 || invalid[1] < 10 || lio.pending_scans() != 20) {
    std::fprintf(
      stderr, "fast-lio dropout: after 0.5 s valid %d invalid %d, after 1.5 s valid %d invalid %d, queue %zu\n",
      valid[0], invalid[0], valid[1], invalid[1], lio.pending_scans());
    return 1;
  }
  return 0;
}

// Turn at 1 rad/s. deskew=false must return the points as they came in, deskew=true must move them.
static int check_deskew_flag()
{
  double moved[2] = {0.0, 0.0};
  for (int on = 0; on < 2; ++on) {
    composite_sensing::FastLioConfig cfg;
    cfg.deskew = on == 1;
    composite_sensing::FastLioOdometry lio(cfg);
    for (int s = 0; s < 12; ++s) {
      const int64_t beg = 1000000000LL + s * 100000000LL;
      std::vector<composite_sensing::LidarImuSample> imu(20);
      for (int i = 0; i < 20; ++i) {
        imu[static_cast<size_t>(i)].timestamp_ns = beg + i * 5000000LL;
        imu[static_cast<size_t>(i)].az = 9.81f;
        imu[static_cast<size_t>(i)].gz = s < 4 ? 0.f : 1.f;
      }
      composite_sensing::LidarFrame cloud;
      cloud.timestamp_ns = beg;
      double sum_in = 0.0;
      for (int k = 0; k < 900; ++k) {
        composite_sensing::LidarPoint q;
        q.x = 5.f + 0.01f * static_cast<float>(k % 30);
        q.y = 0.2f * static_cast<float>(k / 30);
        q.z = -1.f;
        q.time_offset_s = 0.0001f * static_cast<float>(k);
        cloud.points.push_back(q);
        sum_in += q.y;
      }
      auto out = lio.push_imu(imu);
      for (auto & o : lio.push_cloud(cloud)) {
        out.push_back(std::move(o));
      }
      for (const auto & o : out) {
        double sum = 0.0;
        for (const auto & p : o.cloud.points) {
          sum += p.y;
        }
        // Scan 4 holds the instant 0 -> 1 rad/s step, which FAST-LIO averages over one IMU gap.
        if (s > 4 && o.cloud.points.size() == cloud.points.size()) {
          moved[on] = std::max(moved[on], std::fabs(sum - sum_in) / 900.0);
        }
      }
    }
  }
  if (moved[0] > 1e-3 || moved[1] < 0.05) {
    std::fprintf(
      stderr, "fast-lio deskew flag: mean shift off=%.4f m, on=%.4f m\n", moved[0], moved[1]);
    return 1;
  }
  return 0;
}

// Drive 30 m down a corridor and back with a 14 m map window. At the far end, with the start parked,
// move the whole map. Parked points that come back in the wrong place, or not at all, make the return
// trip map the corridor a second time.
static int check_window()
{
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(0.f, 1.f);
  std::vector<Eigen::Vector3f> world;
  for (float x = -12.f; x <= 42.f; x += 0.25f) {
    for (float s = 0.f; s <= 6.f; s += 0.25f) {
      world.emplace_back(x, s - 3.f, -1.f);
      world.emplace_back(x, -3.f, 0.5f * s - 1.f);
      world.emplace_back(x, 3.f, 0.5f * s - 1.f);
    }
  }
  for (float x = -11.f; x <= 42.f; x += 2.f + u(rng)) {  // buttresses, so that x is observable
    const float side = u(rng) < 0.5f ? -1.f : 1.f;
    for (float s = 0.f; s <= 1.5f; s += 0.2f) {
      for (float z = -1.f; z <= 2.f; z += 0.2f) {
        world.emplace_back(x, side * (3.f - s), z);
      }
    }
  }
  const char * log = "/tmp/fast_lio_self_check_window.csv";
  std::remove(log);
  setenv("LIO_MAP_LOG", log, 1);
  composite_sensing::FastLioConfig cfg;
  cfg.det_range = 10.f;
  cfg.map_radius = 14.0;
  composite_sensing::FastLioOdometry lio{cfg};
  std::vector<Eigen::Isometry3d> kf;
  double err = 0.0;
  constexpr int kTurn = 155;
  for (int s = 0; s < 2 * kTurn; ++s) {
    const int64_t beg = 1000000000LL + s * 100000000LL;
    // x = 15 m * (1 - cos), out and back once, after 1 s at rest.
    const double w = M_PI / (0.1 * (kTurn - 10));
    const auto phase = [&](int64_t t) {
        return w * std::max(0.0, static_cast<double>(t - 1000000000LL) * 1e-9 - 1.0);
      };
    const double x = 15.0 * (1.0 - std::cos(phase(beg + 90000000LL)));
    std::vector<composite_sensing::LidarImuSample> imu(20);
    for (int i = 0; i < 20; ++i) {
      auto & m = imu[static_cast<size_t>(i)];
      m.timestamp_ns = beg + i * 5000000LL;
      const double ph = phase(m.timestamp_ns);
      m.ax = ph > 0.0 ? static_cast<float>(15.0 * w * w * std::cos(ph)) : 0.f;
      m.az = 9.81f;
    }
    composite_sensing::LidarFrame cloud;
    cloud.timestamp_ns = beg;
    for (const auto & p : world) {
      composite_sensing::LidarPoint q;
      q.x = p.x() - static_cast<float>(x);
      q.y = p.y();
      q.z = p.z();
      q.time_offset_s = 0.09f;
      if (std::hypot(q.x, q.y, q.z) < 10.f) {
        cloud.points.push_back(q);
      }
    }
    auto out = lio.push_imu(imu);
    for (auto & o : lio.push_cloud(cloud)) {
      out.push_back(std::move(o));
    }
    for (const auto & o : out) {
      err = std::max(err, (o.odom.position - Eigen::Vector3d(x, 0.0, 0.0)).norm());
      if (o.keyframe >= 0) {
        kf.push_back(o.odom.T_map_imu);
        lio.correct(kf);
      }
    }
    if (s == kTurn) {
      Eigen::Isometry3d C = Eigen::Isometry3d::Identity();
      C.linear() = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      C.translation() = Eigen::Vector3d(1.0, 2.0, 0.1);
      for (auto & T : kf) {
        T = C * T;
      }
      lio.correct(kf);
    }
  }
  unsetenv("LIO_MAP_LOG");
  size_t at_turn = 0;
  size_t last = 0;
  size_t max_parked = 0;
  if (std::FILE * f = std::fopen(log, "r")) {
    size_t n, tree, late, parked;
    double shift;
    while (std::fscanf(
        f, "%zu,%zu,%zu,%lf,%*f,%*f,%*f,%*f,%*f,%zu%*[^\n]", &n, &tree, &late, &shift, &parked) == 5)
    {
      last = tree + parked;
      max_parked = std::max(max_parked, parked);
      if (shift > 1.0) {
        at_turn = last;
      }
    }
    std::fclose(f);
  }
  // Working: 1.10x the points. Never brought back: 1.5x. The pose error is 0.245 without a window too.
  if (max_parked < 1000 || at_turn == 0 || last > at_turn * 5 / 4 || err > 0.4) {
    std::fprintf(
      stderr, "fast-lio window: parked=%zu points at the turn=%zu back home=%zu err=%.3f\n",
      max_parked, at_turn, last, err);
    return 1;
  }
  return 0;
}

// Stationary IMU + a floor of points. Fails if the deskew/odom pipe never returns.
int main()
{
  if (const int rc = check_align()) {
    return rc;
  }
  if (const int rc = check_level()) {
    return rc;
  }
  if (const int rc = check_cov()) {
    return rc;
  }
  if (const int rc = check_sigma()) {
    return rc;
  }
  if (const int rc = check_point_noise()) {
    return rc;
  }
  if (const int rc = check_scan_context()) {
    return rc;
  }
  if (const int rc = check_loop_closure()) {
    return rc;
  }
  if (const int rc = check_dropout()) {
    return rc;
  }
  if (const int rc = check_reboot()) {
    return rc;
  }
  if (const int rc = check_correct()) {
    return rc;
  }
  if (const int rc = check_deskew_flag()) {
    return rc;
  }
  if (const int rc = check_window()) {
    return rc;
  }
  composite_sensing::FastLioConfig cfg;
  composite_sensing::FastLioOdometry lio(cfg);
  bool got = false;
  for (int scan = 0; scan < 6; ++scan) {
    const int64_t beg = static_cast<int64_t>(scan) * 100000000LL;
    std::vector<composite_sensing::LidarImuSample> imu;
    imu.reserve(20);
    for (int i = 0; i < 20; ++i) {
      composite_sensing::LidarImuSample s;
      s.timestamp_ns = beg + static_cast<int64_t>(i) * 5000000LL;
      s.az = -9.81f;
      imu.push_back(s);
    }
    lio.push_imu(imu);

    composite_sensing::LidarFrame cloud;
    cloud.timestamp_ns = beg;
    cloud.frame_id = "livox_frame";
    for (int x = 0; x <= 8; ++x) {
      for (int y = 0; y <= 8; ++y) {
        composite_sensing::LidarPoint p;
        p.x = 0.4f * static_cast<float>(x);
        p.y = 0.4f * static_cast<float>(y);
        p.time_offset_s = 0.009f * static_cast<float>((x + y) % 10);
        cloud.points.push_back(p);
      }
    }
    for (const auto & out : lio.push_cloud(cloud)) {
      if (!out.odom.valid || out.cloud.points.empty()) {
        continue;
      }
      if (!std::isfinite(out.odom.position.x()) ||
        !std::isfinite(out.cloud.points.front().x))
      {
        std::fprintf(stderr, "fast-lio self-check: non-finite output\n");
        return 1;
      }
      got = true;
    }
  }
  if (!got) {
    std::fprintf(stderr, "fast-lio self-check: no deskewed scan\n");
    return 1;
  }
  return 0;
}

#include "composite_sensing/lio_slam.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <fast_gicp/gicp/fast_vgicp_cuda.hpp>

namespace composite_sensing
{
namespace
{

constexpr int kRings = ScanContext::kRings;
constexpr int kSectors = ScanContext::kSectors;
constexpr float kMaxRange = 80.f;
constexpr int kExcludeRecent = 30;
constexpr int kSubmapHalf = 5;       // loop target = keyframes i-5..i+5
constexpr size_t kMaxCandidates = 2;  // nearest by position, one per pass
constexpr double kMinRadius = 1.0;   // search radius = kMinRadius + 3 sigma (m)
constexpr float kLoopDist = 0.2f;    // Scan Context fallback
constexpr double kVgicpRes = 1.0;    // m voxels; guess = graph estimate, off by < 0.5 m
constexpr double kScVgicpRes = 2.0;  // guess = Scan Context yaw, zero translation
// Acceptance of the aligned scan against the submap: a point is an inlier when its nearest
// submap point is within kInlierDist. Set for scans thinned to 0.5 m, on bag 0830 only: the point
// spacing alone gives ~0.2 m RMS, so a finer or coarser scan needs new values.
constexpr double kInlierDist = 0.5;
constexpr double kMinInlierRatio = 0.6;
constexpr double kScMinInlierRatio = 0.85;  // no correction gate on the fallback, so stricter
constexpr double kMaxInlierRms = 0.25;
constexpr double kCauchyK = 1.0;
// Finding the start in a saved map: GICP on the best Scan Context matches, whatever their distance.
// On bag 0830 no wrong alignment passed kMaxInlierRms with an inlier ratio above 0.72.
constexpr size_t kLocateTop = 5;
constexpr double kLocateAgreeM = 0.5;
constexpr double kLocateAgreeRad = 0.09;
// A map is saved only with GPS this good. HDOP is no error in metres, so the fit decides.
constexpr double kMaxHdop = 1.0;  // as hal_monitor gps_max_h_acc_mm, which is HDOP * 1000
constexpr int64_t kMaxGpsAgeNs = 300000000;
constexpr int kMinGpsKeyframes = 20;
constexpr double kMaxGpsRms = 1.0;
constexpr double kMaxYawSigmaDeg = 3.0;
constexpr double kGpsBiasM = 0.5;  // slow GPS error that the fit residual cannot show
constexpr int kSaveEvery = 25;     // keyframes
constexpr double kReplaceM = 1.0;  // a new keyframe this close replaces the saved one
constexpr char kMapMagic[8] = {'L', 'I', 'O', 'M', 'A', 'P', '0', '1'};
const gtsam::Key kOldMap = gtsam::Symbol('m', 0);  // pose of the saved map in this session's

using Cloud = pcl::PointCloud<pcl::PointXYZ>;

gtsam::Pose3 to_pose3(const Eigen::Isometry3d & T)
{
  return gtsam::Pose3(
    gtsam::Rot3(T.linear()),
    gtsam::Point3(T.translation()));
}

Eigen::Isometry3d from_pose3(const gtsam::Pose3 & p)
{
  // Normalised: FAST-LIO's map takes these poses and its next keyframe step comes back through
  // their inverse (a transpose), which doubles any rotation rounding error at every correction.
  return iso_pose(p.translation(), p.rotation().toQuaternion());
}

gtsam::noiseModel::Diagonal::shared_ptr sigmas(double rx, double ry, double rz,
  double x, double y, double z)
{
  return gtsam::noiseModel::Diagonal::Sigmas(
    (gtsam::Vector(6) << rx, ry, rz, x, y, z).finished());
}

float column_cosine(const ScanContext & a, const ScanContext & b, int sa, int sb)
{
  // Every ring counts: an empty cell is 0, so structure in one scan and nothing in the other
  // makes the sectors differ. Comparing only rings filled in both made a single shared ring
  // (cosine of two numbers = 1) look identical everywhere.
  double dot = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (int r = 0; r < kRings; ++r) {
    const float va = a.cell[static_cast<size_t>(r * kSectors + sa)];
    const float vb = b.cell[static_cast<size_t>(r * kSectors + sb)];
    const double xa = std::isfinite(va) ? static_cast<double>(va) : 0.0;
    const double xb = std::isfinite(vb) ? static_cast<double>(vb) : 0.0;
    dot += xa * xb;
    na += xa * xa;
    nb += xb * xb;
  }
  if (na < 1e-6 && nb < 1e-6) {
    return -1.f;  // empty in both: skip the sector
  }
  if (na < 1e-6 || nb < 1e-6) {
    return 0.f;
  }
  return static_cast<float>(dot / std::sqrt(na * nb));
}

struct IcpQuality
{
  double inlier_ratio{0.0};
  double inlier_rms{-1.0};
  double ms_align{0.0};
  size_t n_tgt{0};
};

using Vgicp = fast_gicp::FastVGICPCuda<pcl::PointXYZ, pcl::PointXYZ>;
using Poses = std::vector<Eigen::Isometry3f, Eigen::aligned_allocator<Eigen::Isometry3f>>;

// One GPU context per slam thread; building it per call costs more than the alignment.
Vgicp & vgicp()
{
  static thread_local Vgicp icp;
  return icp;
}

// GPU VGICP of keyframe src (n_src points) onto keyframes tgt placed at poses, all already on the
// GPU. out = src pose in the target frame.
bool icp_relative(
  const Vgicp::DeviceCloudPtr & src, size_t n_src, const std::vector<Vgicp::DeviceCloudPtr> & tgt,
  const Poses & poses, const Eigen::Isometry3d & guess, double resolution, double min_ratio,
  Eigen::Isometry3d & out, IcpQuality & q)
{
  out = guess;
  if (tgt.empty()) {
    return false;
  }
  Vgicp & icp = vgicp();
  icp.setResolution(resolution);  // before setTarget: the voxel map is built there
  const auto t0 = std::chrono::steady_clock::now();
  icp.setSource(src);
  icp.setTarget(tgt, poses);
  out = icp.optimize(guess);
  q.ms_align = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t0).count();
  if (!icp.hasConverged()) {
    return false;
  }
  int n_in = 0;
  double sum2 = 0.0;
  icp.nearestInliers(out, kInlierDist, n_in, sum2);
  q.inlier_ratio = static_cast<double>(n_in) / static_cast<double>(n_src);
  q.inlier_rms = n_in > 0 ? std::sqrt(sum2 / static_cast<double>(n_in)) : -1.0;
  return q.inlier_ratio >= min_ratio && n_in > 0 && q.inlier_rms <= kMaxInlierRms;
}

struct Keyframe
{
  int64_t stamp_ns{0};
  size_t n_pts{0};
  // The scan (lidar frame) and its VGICP covariances on the GPU, uploaded when the keyframe is made.
  // shortcut: never freed (~0.2 MB per keyframe on bag 0830); evict old ones past ~10k keyframes.
  Vgicp::DeviceCloudPtr gpu;
  ScanContext sc{};
  bool has_sc{false};
  Eigen::Matrix3d R_level{Eigen::Matrix3d::Identity()};  // lidar frame -> gravity-levelled
  std::vector<std::array<float, 3>> pts;  // host copy, only when maps are saved
  bool has_gps{false};
  GpsFix gps;
};

Eigen::Isometry3d normalized(const Eigen::Isometry3d & T)
{
  return iso_pose(T.translation(), Eigen::Quaterniond(T.linear()));
}

template<typename T>
void put(std::ostream & f, const T * v, size_t n)
{
  f.write(reinterpret_cast<const char *>(v), static_cast<std::streamsize>(n * sizeof(T)));
}

template<typename T>
void get(std::istream & f, T * v, size_t n)
{
  if (!f.read(reinterpret_cast<char *>(v), static_cast<std::streamsize>(n * sizeof(T)))) {
    throw std::runtime_error("truncated");
  }
}

struct Job
{
  std::vector<std::array<float, 3>> pts;  // lidar frame
  FastLioOdom odom;
  Eigen::Isometry3d T_prev_kf;
  bool has_gps{false};
  GpsFix gps;
};

}  // namespace

ScanContext make_scan_context(const std::vector<std::array<float, 3>> & pts)
{
  ScanContext sc;
  sc.cell.fill(std::numeric_limits<float>::quiet_NaN());
  // Ground = 5th percentile height near the sensor; cells store height above it, so ground is ~0.
  std::vector<float> near_z;
  float min_z = std::numeric_limits<float>::infinity();
  for (const auto & p : pts) {
    if (!std::isfinite(p[2])) {
      continue;
    }
    min_z = std::min(min_z, p[2]);
    const float r = std::hypot(p[0], p[1]);
    if (r > 0.5f && r < 15.f) {
      near_z.push_back(p[2]);
    }
  }
  if (near_z.size() >= 20) {
    auto mid = near_z.begin() + static_cast<std::ptrdiff_t>(near_z.size() / 20);
    std::nth_element(near_z.begin(), mid, near_z.end());
    sc.ground_z = *mid;
  } else {
    sc.ground_z = std::isfinite(min_z) ? min_z : 0.f;
  }
  for (const auto & p : pts) {
    const float r = std::hypot(p[0], p[1]);
    if (!(r > 0.5f && r < kMaxRange) || !std::isfinite(p[2])) {
      continue;
    }
    const int ring = std::min(
      kRings - 1, static_cast<int>(r / kMaxRange * static_cast<float>(kRings)));
    const double ang = std::atan2(static_cast<double>(p[1]), static_cast<double>(p[0]));
    int sector = static_cast<int>(
      (ang + M_PI) / (2.0 * M_PI) * static_cast<double>(kSectors));
    if (sector < 0) {
      sector = 0;
    }
    if (sector >= kSectors) {
      sector = kSectors - 1;
    }
    float & cell = sc.cell[static_cast<size_t>(ring * kSectors + sector)];
    const float h = std::max(0.f, p[2] - sc.ground_z);
    if (!std::isfinite(cell) || h > cell) {
      cell = h;
    }
  }
  return sc;
}

float scan_context_distance(const ScanContext & a, const ScanContext & b, int & best_shift)
{
  float best = 2.f;
  best_shift = 0;
  for (int shift = 0; shift < kSectors; ++shift) {
    double sum = 0.0;
    int n = 0;
    for (int s = 0; s < kSectors; ++s) {
      const float c = column_cosine(a, b, s, (s + shift) % kSectors);
      if (c < 0.f) {
        continue;
      }
      sum += 1.0 - static_cast<double>(c);
      ++n;
    }
    if (n < 4) {
      continue;
    }
    const float dist = static_cast<float>(sum / static_cast<double>(n));
    if (dist < best) {
      best = dist;
      best_shift = shift;
    }
  }
  return best;
}

struct LioSlam::Impl
{
  Impl(const Eigen::Isometry3d & T_imu_lidar, Callback cb, const std::string & map_dir)
  : T_imu_lidar(T_imu_lidar), cb(std::move(cb)), map_dir(map_dir)
  {
    gtsam::ISAM2Params params;
    params.relinearizeThreshold = 0.1;
    params.relinearizeSkip = 1;
    isam = gtsam::ISAM2(params);
    // Per 1 m keyframe, random walk: ~1 m drift per 500 m (0.03*sqrt(500) = 0.67 m from
    // translation, 1e-4 rad heading walk adds ~0.65 m by lever arm).
    odom_noise = sigmas(1e-4, 1e-4, 1e-4, 0.03, 0.03, 0.03);
    // Cauchy: a wrong loop that passes the gates is down-weighted instead of bending the map.
    loop_noise = gtsam::noiseModel::Robust::Create(
      gtsam::noiseModel::mEstimator::Cauchy::Create(kCauchyK),
      sigmas(0.02, 0.02, 0.02, 0.05, 0.05, 0.05));  // ~GICP accuracy at 0.2 m voxels
    prior_noise = sigmas(1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3);
    // Debug: LIO_SLAM_LOG=<csv> logs one row per loop verification. src 1 = radius, 2 = Scan Context.
    if (const char * path = std::getenv("LIO_SLAM_LOG")) {
      diag = std::fopen(path, "w");
      if (diag) {
        std::fprintf(diag, "j,stamp_ns,src,i,dist,radius,sigma,sc_d,inlier_ratio,inlier_rms,"
          "corr_t,corr_rot_deg,added,ms,ms_align,n_src,n_tgt\n");
      }
    }
    thread = std::thread([this] { run(); });
  }

  ~Impl()
  {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv.notify_one();
    if (thread.joinable()) {
      thread.join();
    }
    if (diag) {
      std::fclose(diag);
    }
  }

  void push(const FastLioScan & scan)
  {
    if (scan.keyframe < 0) {
      return;
    }
    // No cap: a dropped keyframe would shift the indices FAST-LIO's map uses.
    std::lock_guard<std::mutex> lk(mu);
    Job job{scan.down, scan.odom, scan.T_prev_kf, false, gps};
    job.has_gps = gps.fix_3d && gps.hdop <= kMaxHdop &&
      std::abs(gps.stamp_ns - scan.odom.stamp_ns) <= kMaxGpsAgeNs;
    queue.push_back(std::move(job));
    cv.notify_one();
  }

  void run()
  {
    if (!map_dir.empty()) {
      load();
    }
    while (true) {
      Job job;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [this] { return stop || !queue.empty(); });
        if (stop && queue.empty()) {
          break;
        }
        job = std::move(queue.front());
        queue.pop_front();
      }
      try {
        add_keyframe(std::move(job));
      } catch (const std::exception &) {
      }
      if (!map_dir.empty() && (kfs.size() - n_old) % kSaveEvery == 0) {
        save();
      }
    }
    if (!map_dir.empty()) {
      save();
    }
  }

  Keyframe make_keyframe(
    int64_t stamp_ns, std::vector<std::array<float, 3>> pts, const Eigen::Matrix3d & R_level) const
  {
    Keyframe kf;
    kf.stamp_ns = stamp_ns;
    kf.n_pts = pts.size();
    kf.R_level = R_level;
    if (kf.n_pts >= 50) {
      const Eigen::Matrix3f R = R_level.cast<float>();
      std::vector<std::array<float, 3>> level;
      level.reserve(kf.n_pts);
      Cloud cloud;
      cloud.reserve(kf.n_pts);
      for (const auto & p : pts) {
        const Eigen::Vector3f q = R * Eigen::Vector3f(p[0], p[1], p[2]);
        level.push_back({q.x(), q.y(), q.z()});
        cloud.push_back(pcl::PointXYZ(p[0], p[1], p[2]));
      }
      kf.sc = make_scan_context(level);
      kf.has_sc = true;
      kf.gpu = vgicp().toDevice(cloud);  // points + covariances, once, off the loop-check path
    }
    if (!map_dir.empty()) {
      kf.pts = std::move(pts);
    }
    return kf;
  }

  void add_keyframe(Job job)
  {
    // Level the lidar points about the sensor: the Mid-360 is mounted upside down and pitched, so
    // lidar-frame z is not height. Yaw stays free; the descriptor's shift search handles it.
    const Eigen::Vector3d up_lidar =
      -((job.odom.orientation * T_imu_lidar.linear()).transpose() * job.odom.gravity).normalized();
    Keyframe kf = make_keyframe(
      job.odom.stamp_ns, std::move(job.pts),
      Eigen::Quaterniond::FromTwoVectors(up_lidar, Eigen::Vector3d::UnitZ()).toRotationMatrix());
    kf.has_gps = job.has_gps;
    kf.gps = job.gps;

    const int j = static_cast<int>(kfs.size());
    gtsam::NonlinearFactorGraph graph;
    if (j == n_old) {
      est.push_back(job.odom.T_map_imu);
      graph.addPrior(gtsam::Symbol('x', j), to_pose3(est.back()), prior_noise);
    } else {
      est.push_back(est.back() * job.T_prev_kf);
      graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', j - 1), gtsam::Symbol('x', j), to_pose3(job.T_prev_kf), odom_noise));
    }
    gtsam::Values init;
    init.insert(gtsam::Symbol('x', j), to_pose3(est.back()));
    kfs.push_back(std::move(kf));
    isam.update(graph, init);
    refresh();
    // Position variance of the new keyframe from the graph; shrinks after a loop closes.
    var.push_back(isam.marginalCovariance(gtsam::Symbol('x', j)).block<3, 3>(3, 3).trace());

    if ((searching && locate(j)) || close_loop(j)) {
      isam.update();
      isam.update();
      refresh();
    }

    std::vector<SlamPose> poses;  // this session's: the saved keyframes are not in FAST-LIO's map
    poses.reserve(kfs.size() - static_cast<size_t>(n_old));
    for (size_t i = static_cast<size_t>(n_old); i < kfs.size(); ++i) {
      poses.push_back(SlamPose{kfs[i].stamp_ns, est[i]});
    }
    if (cb) {
      cb(poses);
    }
  }

  void refresh()
  {
    const gtsam::Values v = isam.calculateEstimate();
    for (size_t i = static_cast<size_t>(n_old); i < est.size(); ++i) {
      est[i] = from_pose3(v.at<gtsam::Pose3>(gtsam::Symbol('x', i)));
    }
    if (v.exists(kOldMap)) {
      const Eigen::Isometry3d T = from_pose3(v.at<gtsam::Pose3>(kOldMap));
      for (size_t i = 0; i < old_pose.size(); ++i) {
        est[i] = T * old_pose[i];
      }
      std::lock_guard<std::mutex> lk(mu);
      st.T_map_old = T;
    }
  }

  Eigen::Isometry3d lidar(int i) const {return est[static_cast<size_t>(i)] * T_imu_lidar;}

  double sigma(int i, int j) const
  {
    return std::sqrt(var[static_cast<size_t>(i)] + var[static_cast<size_t>(j)]);
  }

  // Saved keyframes count once the robot is located in them; this session's once they are not recent.
  bool usable(int i, int j) const {return i < n_old ? !searching : i < j - kExcludeRecent;}

  // Candidates by position within kMinRadius + 3 sigma, nearest first, one per pass.
  // Scan Context only when none of them verifies: drift beyond the radius.
  bool close_loop(int j)
  {
    const Eigen::Vector3d pj = est[static_cast<size_t>(j)].translation();
    std::vector<std::pair<double, int>> near;
    for (int i = 0; i < j; ++i) {
      if (!usable(i, j)) {
        continue;
      }
      const double d = (est[static_cast<size_t>(i)].translation() - pj).norm();
      if (d <= kMinRadius + 3.0 * sigma(i, j)) {
        near.emplace_back(d, i);
      }
    }
    std::sort(near.begin(), near.end());
    std::vector<int> tried;
    for (const auto & [d, i] : near) {
      if (tried.size() >= kMaxCandidates) {
        break;
      }
      if (std::any_of(tried.begin(), tried.end(),
        [i = i](int t) {return std::abs(t - i) <= 2 * kSubmapHalf;}))
      {
        continue;
      }
      tried.push_back(i);
      if (try_loop(j, i, lidar(i).inverse() * lidar(j), 1, -1.f)) {
        return true;
      }
    }

    const Keyframe & kj = kfs[static_cast<size_t>(j)];
    if (!kj.has_sc) {
      return false;
    }
    int best_i = -1;
    int best_shift = 0;
    float best_d = kLoopDist;
    for (int i = 0; i < j; ++i) {
      const Keyframe & ki = kfs[static_cast<size_t>(i)];
      if (!usable(i, j) || !ki.has_sc || std::find(tried.begin(), tried.end(), i) != tried.end()) {
        continue;
      }
      int shift = 0;
      const float d = scan_context_distance(ki.sc, kj.sc, shift);
      if (d < best_d) {
        best_d = d;
        best_i = i;
        best_shift = shift;
      }
    }
    if (best_i < 0) {
      return false;
    }
    return try_loop(j, best_i, sc_guess(best_i, j, best_shift), 2, best_d);
  }

  // Scan j sees i's surroundings turned by +shift sectors, so in the levelled frames
  // R_ij = Rz(-shift). Translation unknown: zero, with a wider GICP gate.
  Eigen::Isometry3d sc_guess(int i, int j, int shift) const
  {
    Eigen::Isometry3d guess = Eigen::Isometry3d::Identity();
    guess.linear() = kfs[static_cast<size_t>(i)].R_level.transpose() *
      Eigen::AngleAxisd(-shift * 2.0 * M_PI / kSectors, Eigen::Vector3d::UnitZ()) *
      kfs[static_cast<size_t>(j)].R_level;
    return guess;
  }

  // Search keyframe j in the saved map. True once two matches put the map in the same place.
  // shortcut: compares with every saved keyframe, 0.25 ms each; past ~4000 it needs an index.
  bool locate(int j)
  {
    const Keyframe & kj = kfs[static_cast<size_t>(j)];
    double driven = 0.0;
    for (int k = n_old + 1; k <= j; ++k) {
      driven += (lidar(k).translation() - lidar(k - 1).translation()).norm();
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      st.searched_m = driven;
    }
    if (!kj.has_sc) {
      return false;
    }
    std::vector<std::tuple<float, int, int>> rank;  // distance, keyframe, shift
    for (int i = 0; i < n_old; ++i) {
      if (kfs[static_cast<size_t>(i)].has_sc) {
        int shift = 0;
        const float d = scan_context_distance(kfs[static_cast<size_t>(i)].sc, kj.sc, shift);
        rank.emplace_back(d, i, shift);
      }
    }
    const size_t n = std::min(kLocateTop, rank.size());
    std::partial_sort(rank.begin(), rank.begin() + static_cast<std::ptrdiff_t>(n), rank.end());
    int best = -1;
    Eigen::Isometry3d T_best;
    IcpQuality q_best;
    for (size_t r = 0; r < n; ++r) {
      const auto [d, i, shift] = rank[r];
      Eigen::Isometry3d T;
      IcpQuality q;
      if (align(j, i, sc_guess(i, j, shift), kScVgicpRes, kScMinInlierRatio, T, q) &&
        q.inlier_ratio > q_best.inlier_ratio)
      {
        best = i;
        T_best = T;
        q_best = q;
      }
    }
    if (best < 0) {
      return false;
    }
    // j's IMU pose in the saved map, and so the saved map in this one.
    const Eigen::Isometry3d in_old = old_pose[static_cast<size_t>(best)] *
      T_imu_lidar * T_best * T_imu_lidar.inverse();
    const Eigen::Isometry3d T_map_old = normalized(est[static_cast<size_t>(j)] * in_old.inverse());
    const Eigen::Isometry3d d = (guess_map_old * in_old).inverse() * est[static_cast<size_t>(j)];
    const bool agree = has_guess && d.translation().norm() < kLocateAgreeM &&
      Eigen::AngleAxisd(d.linear()).angle() < kLocateAgreeRad;
    guess_map_old = T_map_old;
    has_guess = true;
    if (!agree) {
      return false;
    }
    gtsam::Values init;
    init.insert(kOldMap, to_pose3(T_map_old));
    gtsam::NonlinearFactorGraph graph;
    graph.add(loop_factor(j, best, T_best));
    isam.update(graph, init);
    searching = false;
    std::fill(var.begin(), var.begin() + n_old, var[static_cast<size_t>(j)]);
    std::lock_guard<std::mutex> lk(mu);
    st.locate = "located";
    st.matched_keyframe = best;
    st.inlier_ratio = q_best.inlier_ratio;
    st.inlier_rms = q_best.inlier_rms;
    return true;
  }

  // The saved map is one rigid body in the graph, so a loop onto it constrains that body's pose.
  gtsam::BetweenFactor<gtsam::Pose3> loop_factor(int j, int i, const Eigen::Isometry3d & T) const
  {
    const Eigen::Isometry3d T_ij = T_imu_lidar * T * T_imu_lidar.inverse();
    return i < n_old ?
      gtsam::BetweenFactor<gtsam::Pose3>(
        kOldMap, gtsam::Symbol('x', j),
        to_pose3(normalized(old_pose[static_cast<size_t>(i)] * T_ij)), loop_noise) :
      gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', i), gtsam::Symbol('x', j), to_pose3(T_ij), loop_noise);
  }

  // GICP of j's scan onto the submap i-5..i+5, in i's lidar frame. The submap keyframes are already on
  // the GPU and are placed in i's frame there; no re-voxel, so covariances are computed once.
  bool align(
    int j, int i, const Eigen::Isometry3d & guess, double resolution, double min_ratio,
    Eigen::Isometry3d & T, IcpQuality & q) const
  {
    const Eigen::Isometry3d inv_i = lidar(i).inverse();
    const int lo = std::max(i < n_old ? 0 : n_old, i - kSubmapHalf);
    const int hi = std::min(i < n_old ? n_old - 1 : j - 1, i + kSubmapHalf);
    std::vector<Vgicp::DeviceCloudPtr> submap;
    Poses poses;
    q.n_tgt = 0;
    for (int k = lo; k <= hi; ++k) {
      if (!kfs[static_cast<size_t>(k)].gpu) {
        continue;
      }
      submap.push_back(kfs[static_cast<size_t>(k)].gpu);
      poses.push_back((inv_i * lidar(k)).cast<float>());
      q.n_tgt += kfs[static_cast<size_t>(k)].n_pts;
    }
    return icp_relative(
      kfs[static_cast<size_t>(j)].gpu, kfs[static_cast<size_t>(j)].n_pts, submap, poses, guess,
      resolution, min_ratio, T, q);
  }

  // j's scan against the submap around i, in i's lidar frame. src 1 = radius, 2 = Scan Context.
  bool try_loop(int j, int i, const Eigen::Isometry3d & guess, int src, float sc_d)
  {
    if (!kfs[static_cast<size_t>(j)].gpu) {
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Eigen::Isometry3d T;
    IcpQuality q;
    const bool radius = src == 1;
    bool ok = align(
      j, i, guess, radius ? kVgicpRes : kScVgicpRes, radius ? kMinInlierRatio : kScMinInlierRatio,
      T, q);
    // Correction = verified pose of j in i's frame vs the graph's current one.
    const Eigen::Isometry3d cur = lidar(i).inverse() * lidar(j);
    const double corr_t = (T.translation() - cur.translation()).norm();
    const double corr_rot = Eigen::AngleAxisd(cur.linear().transpose() * T.linear()).angle();
    const double sig = sigma(i, j);
    const double r = kMinRadius + 3.0 * sig;
    ok = ok && (!radius || corr_t <= r);
    if (ok) {
      gtsam::NonlinearFactorGraph graph;
      graph.add(loop_factor(j, i, T));
      isam.update(graph);
    }
    if (diag) {
      const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      std::fprintf(
        diag, "%d,%lld,%d,%d,%.3f,%.3f,%.4f,%.4f,%.3f,%.4f,%.4f,%.3f,%d,%.1f,%.1f,%zu,%zu\n",
        j, static_cast<long long>(kfs[static_cast<size_t>(j)].stamp_ns), src, i,
        cur.translation().norm(), r, sig, sc_d, q.inlier_ratio, q.inlier_rms, corr_t,
        corr_rot * 180.0 / M_PI, ok ? 1 : 0, ms, q.ms_align,
        kfs[static_cast<size_t>(j)].n_pts, q.n_tgt);
      std::fflush(diag);
    }
    return ok;
  }

  void set_save(const std::string & what, const GeoFit & geo)
  {
    std::lock_guard<std::mutex> lk(mu);
    st.save = what;
    st.geo = geo;
  }

  // Yaw and translation of this session's path on its GPS fixes. False with the reason in why.
  bool fit_gps(GeoFit & g, std::string & why) const
  {
    std::vector<const Keyframe *> k;
    std::vector<Eigen::Vector3d> p;  // lidar position, levelled map
    Eigen::Vector3d up = Eigen::Vector3d::Zero();
    for (size_t i = static_cast<size_t>(n_old); i < kfs.size(); ++i) {
      up += lidar(static_cast<int>(i)).linear() * kfs[i].R_level.transpose() *
        Eigen::Vector3d::UnitZ();
      if (kfs[i].has_gps) {
        k.push_back(&kfs[i]);
        p.push_back(lidar(static_cast<int>(i)).translation());
      }
    }
    g.n = static_cast<int>(k.size());
    if (g.n < kMinGpsKeyframes) {
      why = "good fresh GPS fix at " + std::to_string(g.n) + " keyframes, need " +
        std::to_string(kMinGpsKeyframes);
      return false;
    }
    g.lat_deg = k[0]->gps.lat_deg;
    g.lon_deg = k[0]->gps.lon_deg;
    g.alt_m = k[0]->gps.alt_m;
    // Metres per radian of WGS84 at this latitude; flat within a few km of the tag.
    const double s = std::sin(g.lat_deg * M_PI / 180.0);
    const double w = 1.0 - 6.69437999e-3 * s * s;
    const double north = 6378137.0 * (1.0 - 6.69437999e-3) / std::pow(w, 1.5);
    const double east = 6378137.0 / std::sqrt(w) * std::cos(g.lat_deg * M_PI / 180.0);
    const Eigen::Matrix3d R_level =
      Eigen::Quaterniond::FromTwoVectors(up, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    // shortcut: takes the antenna to be at the lidar; add its offset if maps need better than ~0.3 m.
    std::vector<Eigen::Vector3d> e;
    Eigen::Vector3d cp = Eigen::Vector3d::Zero();
    Eigen::Vector3d ce = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < k.size(); ++i) {
      p[i] = R_level * p[i];
      e.emplace_back(
        (k[i]->gps.lon_deg - g.lon_deg) * M_PI / 180.0 * east,
        (k[i]->gps.lat_deg - g.lat_deg) * M_PI / 180.0 * north, k[i]->gps.alt_m - g.alt_m);
      cp += p[i] / g.n;
      ce += e[i] / g.n;
    }
    double c = 0.0;
    double sn = 0.0;
    double spread2 = 0.0;
    for (size_t i = 0; i < k.size(); ++i) {
      const Eigen::Vector3d a = p[i] - cp;
      const Eigen::Vector3d b = e[i] - ce;
      c += a.x() * b.x() + a.y() * b.y();
      sn += a.x() * b.y() - a.y() * b.x();
      spread2 += a.head<2>().squaredNorm() / g.n;
    }
    const Eigen::Matrix3d Rz =
      Eigen::AngleAxisd(std::atan2(sn, c), Eigen::Vector3d::UnitZ()).toRotationMatrix();
    double r2 = 0.0;
    for (size_t i = 0; i < k.size(); ++i) {
      r2 += (Rz * (p[i] - cp) - (e[i] - ce)).head<2>().squaredNorm() / g.n;
    }
    g.rms_m = std::sqrt(r2);
    g.yaw_sigma_deg =
      std::atan2(std::max(g.rms_m, kGpsBiasM), std::sqrt(spread2)) * 180.0 / M_PI;
    g.T_enu_map.linear() = Rz * R_level;
    g.T_enu_map.translation() = ce - Rz * cp;
    char buf[128];
    if (g.rms_m > kMaxGpsRms) {
      std::snprintf(
        buf, sizeof(buf), "GPS track is %.1f m rms off the path, limit %.1f", g.rms_m, kMaxGpsRms);
      why = buf;
      return false;
    }
    if (g.yaw_sigma_deg > kMaxYawSigmaDeg) {
      std::snprintf(
        buf, sizeof(buf), "heading known to %.1f deg, limit %.1f: drive further",
        g.yaw_sigma_deg, kMaxYawSigmaDeg);
      why = buf;
      return false;
    }
    return true;
  }

  // One file per session, named by its first keyframe's time, so no other session's map is lost.
  // shortcut: rewrites the whole file (~25 kB per keyframe); append the points past ~10k keyframes.
  void save()
  {
    GeoFit g;
    std::string why;
    if (kfs.size() == static_cast<size_t>(n_old) || !fit_gps(g, why)) {
      set_save(
        (n_saved > 0 ? "kept the save of " + std::to_string(n_saved) + " keyframes: " :
        std::string("not saved: ")) + (why.empty() ? "no keyframes" : why), g);
      return;
    }
    // Once located, the saved keyframes go along unless this session has passed the same spot.
    std::vector<size_t> keep;
    for (size_t i = searching ? static_cast<size_t>(n_old) : 0; i < kfs.size(); ++i) {
      if (i >= static_cast<size_t>(n_old) ||
        std::none_of(
          est.begin() + n_old, est.end(), [&](const Eigen::Isometry3d & T) {
            return (T.translation() - est[i].translation()).norm() < kReplaceM;
          }))
      {
        keep.push_back(i);
      }
    }
    namespace fs = std::filesystem;
    const fs::path path =
      fs::path(map_dir) / (std::to_string(kfs[static_cast<size_t>(n_old)].stamp_ns) + ".liomap");
    const fs::path tmp = path.string() + ".tmp";  // renamed when complete: a power cut leaves no half map
    std::error_code ec;
    fs::create_directories(map_dir, ec);
    std::ofstream f(tmp, std::ios::binary);
    put(f, kMapMagic, 8);
    const double tag[3] = {g.lat_deg, g.lon_deg, g.alt_m};
    put(f, tag, 3);
    put(f, g.T_enu_map.matrix().data(), 16);
    const uint64_t n = keep.size();
    put(f, &n, 1);
    for (const size_t i : keep) {
      const Keyframe & kf = kfs[i];
      const uint64_t n_pts = kf.pts.size();
      put(f, &kf.stamp_ns, 1);
      put(f, est[i].matrix().data(), 16);
      put(f, kf.R_level.data(), 9);
      put(f, &n_pts, 1);
      put(f, kf.pts.data(), kf.pts.size());
    }
    f.close();
    if (!f) {
      set_save("not saved: cannot write " + tmp.string(), g);
      return;
    }
    fs::rename(tmp, path, ec);
    n_saved = ec ? n_saved : n;
    set_save(
      ec ? "not saved: " + ec.message() :
      "saved " + std::to_string(n) + " keyframes to " + path.string(), g);
  }

  // The newest saved map becomes keyframes 0..n_old-1. No map, or an unreadable one: run as usual.
  // shortcut: newest only; pick by the maps' GPS tags when they cover several areas.
  void load()
  {
    set_save("not saved: no keyframes", GeoFit{});
    namespace fs = std::filesystem;
    std::string file;
    try {
      if (!fs::exists(map_dir)) {
        return;
      }
      for (const auto & e : fs::directory_iterator(map_dir)) {
        if (e.path().extension() == ".liomap") {
          file = std::max(file, e.path().string());
        }
      }
      if (file.empty()) {
        return;
      }
      std::ifstream f(file, std::ios::binary);
      char magic[8];
      get(f, magic, 8);
      if (!std::equal(magic, magic + 8, kMapMagic)) {
        throw std::runtime_error("not a map");
      }
      double tag[3];
      Eigen::Isometry3d T;
      uint64_t n = 0;
      get(f, tag, 3);
      get(f, T.matrix().data(), 16);
      get(f, &n, 1);
      for (uint64_t i = 0; i < n; ++i) {
        int64_t stamp = 0;
        Eigen::Matrix3d R_level;
        uint64_t n_pts = 0;
        get(f, &stamp, 1);
        get(f, T.matrix().data(), 16);
        get(f, R_level.data(), 9);
        get(f, &n_pts, 1);
        if (n_pts > 1000000) {
          throw std::runtime_error("bad point count");
        }
        std::vector<std::array<float, 3>> pts(n_pts);
        get(f, pts.data(), pts.size());
        kfs.push_back(make_keyframe(stamp, std::move(pts), R_level));
        old_pose.push_back(T);
      }
    } catch (const std::exception & e) {
      kfs.clear();
      old_pose.clear();
      std::lock_guard<std::mutex> lk(mu);
      st.locate = "no map";
      st.map_file = file + ": " + e.what();
      return;
    }
    est = old_pose;
    var.assign(kfs.size(), 0.0);
    n_old = static_cast<int>(kfs.size());
    searching = n_old > 0;
    std::lock_guard<std::mutex> lk(mu);
    st.locate = searching ? "searching" : "no map";
    st.map_file = file;
    st.map_keyframes = n_old;
  }

  std::FILE * diag{nullptr};
  Eigen::Isometry3d T_imu_lidar{Eigen::Isometry3d::Identity()};
  Callback cb;
  std::string map_dir;
  mutable std::mutex mu;  // queue, stop, gps, st
  std::condition_variable cv;
  std::deque<Job> queue;
  bool stop{false};
  GpsFix gps;  // newest
  LioSlamStatus st;
  std::thread thread;
  // Keyframes 0..n_old-1 come from the saved map, this session's follow. Same index in est and var.
  int n_old{0};
  size_t n_saved{0};      // keyframes in this session's file
  bool searching{false};  // a saved map is loaded, but the robot is not located in it yet
  std::vector<Eigen::Isometry3d> old_pose;  // T_old_imu of the saved keyframes, in the saved map
  bool has_guess{false};
  Eigen::Isometry3d guess_map_old{Eigen::Isometry3d::Identity()};  // from the last match
  std::vector<Keyframe> kfs;
  std::vector<Eigen::Isometry3d> est;  // graph estimate, T_world_imu; saved ones T_old_imu until located
  std::vector<double> var;  // position variance (m^2) of each keyframe when it was added
  gtsam::ISAM2 isam;
  gtsam::noiseModel::Diagonal::shared_ptr odom_noise;
  gtsam::SharedNoiseModel loop_noise;
  gtsam::noiseModel::Diagonal::shared_ptr prior_noise;
};

LioSlam::LioSlam(
  const Eigen::Isometry3d & T_imu_lidar, Callback cb, const std::string & map_dir)
: impl_(std::make_unique<Impl>(T_imu_lidar, std::move(cb), map_dir))
{
}

LioSlam::~LioSlam() = default;

void LioSlam::push(const FastLioScan & scan)
{
  impl_->push(scan);
}

void LioSlam::push_gps(const GpsFix & fix)
{
  std::lock_guard<std::mutex> lk(impl_->mu);
  impl_->gps = fix;
}

LioSlamStatus LioSlam::status() const
{
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->st;
}

}  // namespace composite_sensing

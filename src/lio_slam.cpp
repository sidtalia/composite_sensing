#include "composite_sensing/lio_slam.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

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
#include "composite_sensing/timings.hpp"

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
constexpr double kVgicpRes = 1.0;    // m voxels; guess = graph estimate, off by < 0.5 m
constexpr double kScVgicpRes = 2.0;  // guess = Scan Context yaw, zero translation
// Acceptance of the aligned scan against the submap: a point is an inlier when its nearest
// submap point is within kInlierDist. Set for scans thinned to 0.5 m, on bag 0830 only: the point
// spacing alone gives ~0.2 m RMS, so a finer or coarser scan needs new values.
constexpr double kInlierDist = 0.5;
constexpr double kMinInlierRatio = 0.6;
constexpr double kScMinInlierRatio = 0.85;  // no correction gate when locating, so stricter
constexpr double kMaxInlierRms = 0.25;
constexpr double kCauchyK = 1.0;
// Finding the start in a saved map: GICP on the best Scan Context matches, whatever their distance.
// On bag 0830 no wrong alignment passed kMaxInlierRms with an inlier ratio above 0.72.
constexpr size_t kLocateTop = 5;
constexpr double kLocateAgreeM = 0.5;
constexpr double kLocateAgreeRad = 0.09;
// A map is saved only with GPS this good; the fit to the path decides.
constexpr double kMaxGpsAccM = 1.0;
constexpr int64_t kMaxGpsGapNs = 300000000;  // between the two fixes around a keyframe
constexpr int64_t kGpsNearNs = 20000000;     // a single fix this close in time will do
constexpr int kMinGpsKeyframes = 20;
constexpr double kMaxGpsRms = 1.0;
constexpr double kMaxYawSigmaDeg = 3.0;
constexpr double kGpsBiasM = 0.5;  // slow GPS error that the fit residual cannot show
constexpr int kSaveEvery = 25;     // keyframes
constexpr double kReplaceM = 1.0;  // a new keyframe this close replaces the saved one
constexpr double kCoveredM = 20.0;  // a saved map this close covers the place
constexpr double kMaxLoadAccM = 10.0;  // GPS good enough to choose which saved keyframes to load
constexpr double kUnloadRatio = 1.2;   // of the load radius, so that nothing flips at the edge
constexpr char kMapMagic[8] = {'L', 'I', 'O', 'M', 'A', 'P', '0', '2'};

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
  int64_t offset{-1};  // of its points in the points file, -1 = not there
  int body{-1};        // the saved map it belongs to, -1 = this session
  // The scan (lidar frame) and its VGICP covariances on the GPU, only near the robot: page().
  Vgicp::DeviceCloudPtr gpu;
  bool seen{false};    // was near the robot in this session
  std::unique_ptr<ScanContext> sc;  // only while searching a saved map
  Eigen::Matrix3d R_level{Eigen::Matrix3d::Identity()};  // lidar frame -> gravity-levelled
  bool has_gps{false};
  GpsFix gps;
};

using Points = std::vector<std::array<float, 3>>;

/** The points of every keyframe, one after the other: keyframes far from the robot live only here. */
class PointFile
{
public:
  PointFile() = default;
  PointFile(const PointFile &) = delete;
  PointFile & operator=(const PointFile &) = delete;
  ~PointFile() {close();}

  void close()
  {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }
  /// The map's file. Throws if another process has it.
  void open(const std::string & path)
  {
    close();
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd_ < 0 || ::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
      const std::string why = std::strerror(errno);
      close();
      throw std::runtime_error(path + ": " + why);
    }
    struct stat st{};
    end_ = ::fstat(fd_, &st) == 0 ? st.st_size : 0;
  }
  /// A nameless file that goes away with this process.
  void open_scratch()
  {
    close();
    end_ = 0;
    std::string path = (std::filesystem::temp_directory_path() / "lio_points_XXXXXX").string();
    fd_ = ::mkostemp(path.data(), O_CLOEXEC);  // not O_TMPFILE: the container's overlayfs has none
    if (fd_ >= 0) {
      ::unlink(path.c_str());
    }
  }
  int64_t size() const {return end_;}
  void truncate(int64_t n)
  {
    if (::ftruncate(fd_, n) == 0) {
      end_ = n;
    }
  }
  bool sync() const {return ::fdatasync(fd_) == 0;}
  /// Offset, or -1 when it could not be written.
  int64_t append(const Points & pts)
  {
    const auto n = static_cast<ssize_t>(pts.size() * sizeof(pts[0]));
    if (fd_ < 0 || ::pwrite(fd_, pts.data(), static_cast<size_t>(n), end_) != n) {
      return -1;
    }
    end_ += n;
    return end_ - n;
  }
  bool read(int64_t offset, Points & pts) const
  {
    const auto n = static_cast<ssize_t>(pts.size() * sizeof(pts[0]));
    return ::pread(fd_, pts.data(), static_cast<size_t>(n), offset) == n;
  }

private:
  int fd_{-1};
  int64_t end_{0};
};

/** One keyframe in the index file. */
struct IndexEntry
{
  int64_t stamp_ns;
  int64_t offset;
  uint64_t n_pts;
  int64_t body;
  double T[16];        // T_body_imu, column-major
  double R_level[9];
};
static_assert(sizeof(IndexEntry) == 232);

/** Origin of one saved map's east/north/up frame. */
struct Anchor
{
  double lat_deg{0.0};
  double lon_deg{0.0};
  double alt_m{0.0};
};

/** East/north/up of a place, flat within a few km of the anchor. */
Eigen::Vector3d enu(double lat_deg, double lon_deg, double alt_m, const Anchor & a)
{
  const double s = std::sin(a.lat_deg * M_PI / 180.0);
  const double w = 1.0 - 6.69437999e-3 * s * s;
  const double north = 6378137.0 * (1.0 - 6.69437999e-3) / std::pow(w, 1.5);
  const double east = 6378137.0 / std::sqrt(w) * std::cos(a.lat_deg * M_PI / 180.0);
  return {
    (lon_deg - a.lon_deg) * M_PI / 180.0 * east, (lat_deg - a.lat_deg) * M_PI / 180.0 * north,
    alt_m - a.alt_m};
}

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
  Impl(
    const Eigen::Isometry3d & T_imu_lidar, Callback cb, const std::string & map_dir, double radius)
  : T_imu_lidar(T_imu_lidar), cb(std::move(cb)), map_dir(map_dir), radius(radius)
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
    // Debug: LIO_SLAM_LOG=<csv> logs one row per loop verification.
    if (const char * path = std::getenv("LIO_SLAM_LOG")) {
      diag = std::fopen(path, "w");
      if (diag) {
        std::fprintf(diag, "j,stamp_ns,i,dist,radius,sigma,inlier_ratio,inlier_rms,"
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
    queue.push_back({scan.down, scan.odom, scan.T_prev_kf});
    cv.notify_one();
  }

  void run()
  {
    if (map_dir.empty()) {
      points.open_scratch();
    } else {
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
        const hound_mapping::Timed timed("LioSlam keyframe");
        add_keyframe(std::move(job));
      } catch (const std::exception & e) {
        set_error(std::string("pose graph: ") + e.what());
      }
      if (!map_dir.empty() && (kfs.size() - n_old) % kSaveEvery == 0) {
        save();
      }
    }
    if (!map_dir.empty()) {
      save();
    }
  }

  void set_error(const std::string & what)
  {
    std::lock_guard<std::mutex> lk(mu);
    st.error = what;
  }

  // Points and covariances onto the GPU. A full GPU must not cost the keyframe: page() tries again.
  bool upload(Keyframe & kf, const Points & pts)
  {
    if (pts.size() < 50) {
      return true;
    }
    Cloud cloud;
    cloud.reserve(pts.size());
    for (const auto & p : pts) {
      cloud.push_back(pcl::PointXYZ(p[0], p[1], p[2]));
    }
    try {
      kf.gpu = vgicp().toDevice(cloud);
    } catch (const std::exception & e) {
      set_error(std::string("GPU: ") + e.what());
      return false;
    }
    return true;
  }

  static std::unique_ptr<ScanContext> level_context(const Keyframe & kf, const Points & pts)
  {
    const Eigen::Matrix3f R = kf.R_level.cast<float>();
    Points level;
    level.reserve(pts.size());
    for (const auto & p : pts) {
      const Eigen::Vector3f q = R * Eigen::Vector3f(p[0], p[1], p[2]);
      level.push_back({q.x(), q.y(), q.z()});
    }
    return std::make_unique<ScanContext>(make_scan_context(level));
  }

  // Position of old keyframe i relative to the robot: by GPS until located, then in this map.
  bool offset_to(size_t i, int j, const GpsFix & fix, bool have_fix, Eigen::Vector3d & d) const
  {
    if (kfs[i].body < 0 || home >= 0) {
      d = est[i].translation() - est[static_cast<size_t>(j)].translation();
      return true;
    }
    d = old_pose[i].translation() -
      enu(fix.lat_deg, fix.lon_deg, fix.alt_m, anchors[static_cast<size_t>(kfs[i].body)]);
    d.z() = 0.0;  // GPS altitude is too poor to choose by
    return have_fix;
  }

  // Keyframes within the radius of keyframe j go onto the GPU, those well outside leave memory.
  void page(int j)
  {
    GpsFix fix;
    {
      std::lock_guard<std::mutex> lk(mu);
      if (!gps.empty()) {
        fix = gps.back();
      }
    }
    const bool have_fix = fix.fix_3d && fix.acc_m <= kMaxLoadAccM;
    const double slack = home >= 0 || !have_fix ? 0.0 : 3.0 * fix.acc_m;
    int n_loaded = 0;
    int n_near_old = 0;
    bool gpu_ok = true;
    for (size_t i = 0; i < kfs.size(); ++i) {
      Keyframe & kf = kfs[i];
      Eigen::Vector3d d;
      if (!offset_to(i, j, fix, have_fix, d)) {
        continue;
      }
      const double r = d.norm();
      if (kf.gpu && kf.offset >= 0 && r > kUnloadRatio * (radius + slack)) {
        kf.gpu.reset();
        kf.sc.reset();
      } else if (!kf.gpu && gpu_ok && kf.n_pts >= 50 && kf.offset >= 0 && r <= radius + slack) {
        Points pts(kf.n_pts);
        if (!points.read(kf.offset, pts)) {
          set_error("map points file: read failed");
          continue;
        }
        gpu_ok = upload(kf, pts);
        if (kf.body >= 0 && home < 0) {
          kf.sc = level_context(kf, pts);
        }
      }
      if (kf.gpu) {
        ++n_loaded;
        kf.seen = true;
        if (kf.body >= 0) {
          ++n_near_old;
          covered = covered || (home < 0 && r < kCoveredM);
        }
      }
    }
    std::lock_guard<std::mutex> lk(mu);
    st.loaded_keyframes = n_loaded;
    if (gpu_ok && st.error.rfind("GPU: ", 0) == 0) {
      st.error.clear();
    }
    if (n_old > 0 && home < 0) {
      st.locate = !have_fix && n_near_old == 0 ? "waiting for GPS" :
        n_near_old > 0 ? "searching" : "no map here";
    }
  }

  // Position fix at the time of a keyframe, between the two fixes around it. The later one may still
  // be on its way, so the newest keyframes are tried again.
  void tag_gps()
  {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = std::max(static_cast<size_t>(n_old), kfs.size() - std::min<size_t>(kfs.size(), 5));
      i < kfs.size(); ++i)
    {
      Keyframe & kf = kfs[i];
      if (kf.has_gps) {
        continue;
      }
      const auto b = std::lower_bound(
        gps.begin(), gps.end(), kf.stamp_ns, [](const GpsFix & g, int64_t t) {return g.stamp_ns < t;});
      const auto good = [](const GpsFix & g) {return g.fix_3d && g.acc_m <= kMaxGpsAccM;};
      if (b != gps.end() && b != gps.begin() && good(*b) && good(*(b - 1)) &&
        b->stamp_ns - (b - 1)->stamp_ns <= kMaxGpsGapNs)
      {
        const GpsFix & a = *(b - 1);
        const double w = static_cast<double>(kf.stamp_ns - a.stamp_ns) /
          static_cast<double>(b->stamp_ns - a.stamp_ns);
        kf.gps = *b;
        kf.gps.lat_deg = a.lat_deg + w * (b->lat_deg - a.lat_deg);
        kf.gps.lon_deg = a.lon_deg + w * (b->lon_deg - a.lon_deg);
        kf.gps.alt_m = a.alt_m + w * (b->alt_m - a.alt_m);
        kf.has_gps = true;
      } else {
        const GpsFix * near = b != gps.end() ? &*b : nullptr;
        if (b != gps.begin() &&
          (!near || kf.stamp_ns - (b - 1)->stamp_ns < near->stamp_ns - kf.stamp_ns))
        {
          near = &*(b - 1);
        }
        if (near && good(*near) && std::abs(near->stamp_ns - kf.stamp_ns) <= kGpsNearNs) {
          kf.gps = *near;
          kf.has_gps = true;
        }
      }
    }
  }

  void add_keyframe(Job job)
  {
    // Level the lidar points about the sensor: the Mid-360 is mounted upside down and pitched, so
    // lidar-frame z is not height. Yaw stays free; the descriptor's shift search handles it.
    const Eigen::Vector3d up_lidar =
      -((job.odom.orientation * T_imu_lidar.linear()).transpose() * job.odom.gravity).normalized();
    Keyframe kf;
    kf.stamp_ns = job.odom.stamp_ns;
    kf.n_pts = job.pts.size();
    kf.R_level =
      Eigen::Quaterniond::FromTwoVectors(up_lidar, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    kf.offset = points.append(job.pts);
    if (kf.offset < 0) {
      set_error("map points file: write failed, keyframes stay in memory");
    }
    upload(kf, job.pts);
    if (n_old > 0 && home < 0) {
      kf.sc = level_context(kf, job.pts);
    }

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
    // All three together, before anything can throw: FAST-LIO's map uses the same indices.
    kfs.push_back(std::move(kf));
    var.push_back(var.empty() || j == n_old ? 0.0 : var.back());
    tag_gps();
    isam.update(graph, init);
    refresh();
    // Position variance of the new keyframe from the graph; shrinks after a loop closes.
    var.back() = isam.marginalCovariance(gtsam::Symbol('x', j)).block<3, 3>(3, 3).trace();
    page(j);
    join_near();

    if ((n_old > 0 && home < 0 && locate(j)) || close_loop(j)) {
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
    if (home < 0) {
      return;
    }
    const auto T_home = from_pose3(v.at<gtsam::Pose3>(body_key(home)));
    std::vector<Eigen::Isometry3d> T(anchors.size());
    for (size_t b = 0; b < anchors.size(); ++b) {
      T[b] = joined[b] ? from_pose3(v.at<gtsam::Pose3>(body_key(static_cast<int>(b)))) :
        T_home * between(home, static_cast<int>(b));
    }
    for (size_t i = 0; i < old_pose.size(); ++i) {
      est[i] = T[static_cast<size_t>(kfs[i].body)] * old_pose[i];
    }
    std::lock_guard<std::mutex> lk(mu);
    st.T_map_old = T_home;
  }

  // Pose of saved map b in this session's map.
  static gtsam::Key body_key(int b) {return gtsam::Symbol('m', static_cast<uint64_t>(b));}

  // Saved map b in saved map a, by their GPS anchors.
  Eigen::Isometry3d between(int a, int b) const
  {
    const Anchor & B = anchors[static_cast<size_t>(b)];
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = enu(B.lat_deg, B.lon_deg, B.alt_m, anchors[static_cast<size_t>(a)]);
    return T;
  }

  // A second saved map near the robot: its place relative to the first is known only as well as GPS, so
  // it enters the graph as its own rigid body on a loose link, and loops onto it pull it straight.
  void join_near()
  {
    if (home < 0) {
      return;
    }
    for (int i = 0; i < n_old; ++i) {
      const int b = kfs[static_cast<size_t>(i)].body;
      if (!kfs[static_cast<size_t>(i)].gpu || joined[static_cast<size_t>(b)]) {
        continue;
      }
      gtsam::NonlinearFactorGraph graph;
      gtsam::Values init;
      init.insert(
        body_key(b), to_pose3(
          normalized(est[static_cast<size_t>(i)] * old_pose[static_cast<size_t>(i)].inverse())));
      graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
        body_key(home), body_key(b), to_pose3(between(home, b)),
        sigmas(0.02, 0.02, 0.07, 1.5, 1.5, 3.0)));
      isam.update(graph, init);
      joined[static_cast<size_t>(b)] = true;
      for (int k = 0; k < n_old; ++k) {
        if (kfs[static_cast<size_t>(k)].body == b) {
          var[static_cast<size_t>(k)] = 2 * 1.5 * 1.5 + 3.0 * 3.0;
        }
      }
    }
  }

  Eigen::Isometry3d lidar(int i) const {return est[static_cast<size_t>(i)] * T_imu_lidar;}

  double sigma(int i, int j) const
  {
    return std::sqrt(var[static_cast<size_t>(i)] + var[static_cast<size_t>(j)]);
  }

  // Saved keyframes count once their map is in the graph; this session's once they are not recent.
  bool usable(int i, int j) const
  {
    return i < n_old ? static_cast<bool>(joined[static_cast<size_t>(kfs[static_cast<size_t>(i)].body)]) :
           i < j - kExcludeRecent;
  }

  // Candidates by position within kMinRadius + 3 sigma, nearest first, one per pass.
  bool close_loop(int j)
  {
    const Eigen::Vector3d pj = est[static_cast<size_t>(j)].translation();
    std::vector<std::pair<double, int>> near;
    for (int i = 0; i < j; ++i) {
      if (!usable(i, j) || !kfs[static_cast<size_t>(i)].gpu) {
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
      if (try_loop(j, i, lidar(i).inverse() * lidar(j))) {
        return true;
      }
    }
    return false;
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

  // Search keyframe j in the saved keyframes near the GPS position, 0.25 ms each. True once two matches
  // put the same saved map in the same place.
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
    if (!kj.sc || !kj.gpu) {
      return false;
    }
    std::vector<std::tuple<float, int, int>> rank;  // distance, keyframe, shift
    for (int i = 0; i < n_old; ++i) {
      if (kfs[static_cast<size_t>(i)].sc && kfs[static_cast<size_t>(i)].gpu) {
        int shift = 0;
        const float d = scan_context_distance(*kfs[static_cast<size_t>(i)].sc, *kj.sc, shift);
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
    const int body = kfs[static_cast<size_t>(best)].body;
    const bool agree = guess_body == body && d.translation().norm() < kLocateAgreeM &&
      Eigen::AngleAxisd(d.linear()).angle() < kLocateAgreeRad;
    guess_map_old = T_map_old;
    guess_body = body;
    if (!agree) {
      return false;
    }
    gtsam::Values init;
    init.insert(body_key(body), to_pose3(T_map_old));
    gtsam::NonlinearFactorGraph graph;
    graph.add(loop_factor(j, best, T_best));
    isam.update(graph, init);
    home = body;
    joined[static_cast<size_t>(body)] = true;
    std::fill(var.begin(), var.begin() + n_old, var[static_cast<size_t>(j)]);
    for (auto & kf : kfs) {
      kf.sc.reset();
    }
    std::lock_guard<std::mutex> lk(mu);
    st.locate = "located";
    st.matched_keyframe = best;
    st.inlier_ratio = q_best.inlier_ratio;
    st.inlier_rms = q_best.inlier_rms;
    return true;
  }

  // A saved map is one rigid body in the graph, so a loop onto it constrains that body's pose.
  gtsam::BetweenFactor<gtsam::Pose3> loop_factor(int j, int i, const Eigen::Isometry3d & T) const
  {
    const Eigen::Isometry3d T_ij = T_imu_lidar * T * T_imu_lidar.inverse();
    return i < n_old ?
      gtsam::BetweenFactor<gtsam::Pose3>(
        body_key(kfs[static_cast<size_t>(i)].body), gtsam::Symbol('x', j),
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
      const Keyframe & kf = kfs[static_cast<size_t>(k)];
      if (!kf.gpu || kf.body != kfs[static_cast<size_t>(i)].body ||
        (lidar(k).translation() - lidar(i).translation()).norm() > 3.0 * kSubmapHalf)
      {
        continue;  // neighbours in the index can come from different drives
      }
      submap.push_back(kfs[static_cast<size_t>(k)].gpu);
      poses.push_back((inv_i * lidar(k)).cast<float>());
      q.n_tgt += kfs[static_cast<size_t>(k)].n_pts;
    }
    return icp_relative(
      kfs[static_cast<size_t>(j)].gpu, kfs[static_cast<size_t>(j)].n_pts, submap, poses, guess,
      resolution, min_ratio, T, q);
  }

  // j's scan against the submap around i, in i's lidar frame.
  bool try_loop(int j, int i, const Eigen::Isometry3d & guess)
  {
    if (!kfs[static_cast<size_t>(j)].gpu) {
      return false;
    }
    const hound_mapping::Timed timed("LioSlam loop check");
    const auto t0 = std::chrono::steady_clock::now();
    Eigen::Isometry3d T;
    IcpQuality q;
    bool ok = align(j, i, guess, kVgicpRes, kMinInlierRatio, T, q);
    // Correction = verified pose of j in i's frame vs the graph's current one.
    const Eigen::Isometry3d cur = lidar(i).inverse() * lidar(j);
    const double corr_t = (T.translation() - cur.translation()).norm();
    const double corr_rot = Eigen::AngleAxisd(cur.linear().transpose() * T.linear()).angle();
    const double sig = sigma(i, j);
    const double r = kMinRadius + 3.0 * sig;
    ok = ok && corr_t <= r;
    if (ok) {
      gtsam::NonlinearFactorGraph graph;
      graph.add(loop_factor(j, i, T));
      isam.update(graph);
    }
    if (diag) {
      const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      std::fprintf(
        diag, "%d,%lld,%d,%.3f,%.3f,%.4f,%.3f,%.4f,%.4f,%.3f,%d,%.1f,%.1f,%zu,%zu\n",
        j, static_cast<long long>(kfs[static_cast<size_t>(j)].stamp_ns), i,
        cur.translation().norm(), r, sig, q.inlier_ratio, q.inlier_rms, corr_t,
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
    const Anchor anchor{g.lat_deg, g.lon_deg, g.alt_m};
    const Eigen::Matrix3d R_level =
      Eigen::Quaterniond::FromTwoVectors(up, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    // shortcut: takes the antenna to be at the lidar; add its offset if maps need better than ~0.3 m.
    std::vector<Eigen::Vector3d> e;
    Eigen::Vector3d cp = Eigen::Vector3d::Zero();
    Eigen::Vector3d ce = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < k.size(); ++i) {
      p[i] = R_level * p[i];
      e.push_back(enu(k[i]->gps.lat_deg, k[i]->gps.lon_deg, k[i]->gps.alt_m, anchor));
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

  std::string index_path() const {return (std::filesystem::path(map_dir) / "map.index").string();}

  // The index is written new and renamed: a power cut leaves the old one or the new one. The points it
  // names are on disk before that.
  // shortcut: the points of replaced keyframes stay in the file as holes; compact it when they matter.
  void save()
  {
    if (!map_ok) {
      return;  // load() said why
    }
    GeoFit g;
    std::string why;
    const auto refuse = [&] {
        set_save(
          (n_saved > 0 ? "kept the save of " + std::to_string(n_saved) + " keyframes: " :
          std::string("not saved: ")) + why, g);
      };
    if (kfs.size() == static_cast<size_t>(n_old)) {
      why = "no keyframes";
      return refuse();
    }
    if (!fit_gps(g, why)) {
      return refuse();
    }
    if (home < 0 && covered) {
      why = "a saved map covers this place, but the robot was not located in it";
      return refuse();
    }
    // Located: these keyframes extend that map. Otherwise they are a map of their own, placed by GPS.
    std::vector<Anchor> out_anchors = anchors;
    Eigen::Isometry3d T_body_map = g.T_enu_map;
    int body = home;
    if (home >= 0) {
      T_body_map = st.T_map_old.inverse();  // written by this thread only
    } else {
      body = static_cast<int>(anchors.size());
      out_anchors.push_back({g.lat_deg, g.lon_deg, g.alt_m});
    }
    std::vector<IndexEntry> out;
    size_t n_new = 0;
    for (size_t i = 0; i < kfs.size(); ++i) {
      const Keyframe & kf = kfs[i];
      const bool old = i < static_cast<size_t>(n_old);
      if (kf.offset < 0 || (old && kf.seen && kf.body == home && std::any_of(
          est.begin() + n_old, est.end(), [&](const Eigen::Isometry3d & T) {
            return (T.translation() - est[i].translation()).norm() < kReplaceM;
          })))
      {
        continue;
      }
      n_new += !old;
      IndexEntry e{kf.stamp_ns, kf.offset, kf.n_pts, old ? kf.body : body, {}, {}};
      const Eigen::Isometry3d T = old ? old_pose[i] : normalized(T_body_map * est[i]);
      std::copy_n(T.matrix().data(), 16, e.T);
      std::copy_n(kf.R_level.data(), 9, e.R_level);
      out.push_back(e);
    }
    const std::string tmp = index_path() + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    const uint64_t n[2] = {out_anchors.size(), out.size()};
    put(f, kMapMagic, 8);
    put(f, n, 2);
    put(f, out_anchors.data(), out_anchors.size());
    put(f, out.data(), out.size());
    f.close();
    const int fd = ::open(tmp.c_str(), O_RDONLY | O_CLOEXEC);
    const bool ok = f && fd >= 0 && ::fsync(fd) == 0 && points.sync();
    if (fd >= 0) {
      ::close(fd);
    }
    if (!ok || std::rename(tmp.c_str(), index_path().c_str()) != 0) {
      why = "cannot write " + index_path();
      return refuse();
    }
    n_saved = n_new;
    set_save("saved " + std::to_string(n_new) + " keyframes to " + map_dir, g);
  }

  // The saved keyframes become 0..n_old-1, poses only: page() reads the points of those near the robot.
  // Files that cannot be read are left as they are, and this session is not saved.
  void load()
  {
    set_save("not saved: no keyframes", GeoFit{});
    std::string file = index_path();
    try {
      std::filesystem::create_directories(map_dir);
      points.open((std::filesystem::path(map_dir) / "map.points").string());
      int64_t used = 0;
      if (std::filesystem::exists(file)) {
        std::ifstream f(file, std::ios::binary);
        char magic[8];
        uint64_t n[2];
        get(f, magic, 8);
        get(f, n, 2);
        if (!std::equal(magic, magic + 8, kMapMagic) ||
          std::filesystem::file_size(file) !=
          8 + 16 + n[0] * sizeof(Anchor) + n[1] * sizeof(IndexEntry))
        {
          throw std::runtime_error("not a map index");
        }
        anchors.resize(n[0]);
        get(f, anchors.data(), n[0]);
        std::vector<IndexEntry> in(n[1]);
        get(f, in.data(), n[1]);
        for (const auto & e : in) {
          const int64_t end = e.offset + static_cast<int64_t>(e.n_pts * sizeof(Points::value_type));
          if (e.body < 0 || e.body >= static_cast<int64_t>(n[0]) || e.offset < 0 ||
            e.n_pts > 1000000 || end > points.size())
          {
            throw std::runtime_error("bad entry");
          }
          used = std::max(used, end);
          Keyframe kf;
          kf.stamp_ns = e.stamp_ns;
          kf.offset = e.offset;
          kf.n_pts = e.n_pts;
          kf.body = static_cast<int>(e.body);
          std::copy_n(e.R_level, 9, kf.R_level.data());
          kfs.push_back(std::move(kf));
          Eigen::Isometry3d T;
          std::copy_n(e.T, 16, T.matrix().data());
          old_pose.push_back(T);
        }
      }
      points.truncate(used);  // points of a session that did not pass the gate
      map_ok = true;
    } catch (const std::exception & e) {
      kfs.clear();
      old_pose.clear();
      anchors.clear();
      points.open_scratch();
      set_save(std::string("not saved: ") + e.what(), GeoFit{});
      file += std::string(": ") + e.what();
    }
    est = old_pose;
    var.assign(kfs.size(), 0.0);
    joined.assign(anchors.size(), 0);
    n_old = static_cast<int>(kfs.size());
    std::lock_guard<std::mutex> lk(mu);
    st.locate = n_old > 0 ? "waiting for GPS" : "no map";
    st.map_file = file;
    st.map_keyframes = n_old;
  }

  std::FILE * diag{nullptr};
  Eigen::Isometry3d T_imu_lidar{Eigen::Isometry3d::Identity()};
  Callback cb;
  std::string map_dir;
  double radius;  // m
  mutable std::mutex mu;  // queue, stop, gps, st
  std::condition_variable cv;
  std::deque<Job> queue;
  bool stop{false};
  std::deque<GpsFix> gps;  // the last seconds, by stamp
  LioSlamStatus st;
  std::thread thread;
  // Keyframes 0..n_old-1 come from the saved map, this session's follow. Same index in est and var.
  // The saved ones belong to one or more maps ("bodies"), each rigid, each in its own GPS frame.
  int n_old{0};
  size_t n_saved{0};            // keyframes of this session in the index
  bool map_ok{false};           // the map files are ours to write
  PointFile points;
  std::vector<Anchor> anchors;  // per saved map
  std::vector<char> joined;     // per saved map: it is in the graph
  int home{-1};                 // the saved map the robot was located in, -1 = not yet
  bool covered{false};          // drove through a saved map without being located in it
  std::vector<Eigen::Isometry3d> old_pose;  // T_body_imu of the saved keyframes
  int guess_body{-1};           // from the last match
  Eigen::Isometry3d guess_map_old{Eigen::Isometry3d::Identity()};
  std::vector<Keyframe> kfs;
  std::vector<Eigen::Isometry3d> est;  // graph estimate, T_world_imu; saved ones T_body_imu until located
  std::vector<double> var;  // position variance (m^2) of each keyframe when it was added
  gtsam::ISAM2 isam;
  gtsam::noiseModel::Diagonal::shared_ptr odom_noise;
  gtsam::SharedNoiseModel loop_noise;
  gtsam::noiseModel::Diagonal::shared_ptr prior_noise;
};

LioSlam::LioSlam(
  const Eigen::Isometry3d & T_imu_lidar, Callback cb, const std::string & map_dir,
  double map_radius_m)
: impl_(std::make_unique<Impl>(T_imu_lidar, std::move(cb), map_dir, map_radius_m))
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
  auto & q = impl_->gps;
  if (!q.empty() && fix.stamp_ns <= q.back().stamp_ns) {
    if (q.back().stamp_ns - fix.stamp_ns < 1000000000) {
      return;  // a repeat, or late
    }
    q.clear();  // the clock was set back
  }
  q.push_back(fix);
  while (q.back().stamp_ns - q.front().stamp_ns > 10000000000LL) {
    q.pop_front();
  }
}

LioSlamStatus LioSlam::status() const
{
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->st;
}

}  // namespace composite_sensing

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "composite_sensing/fast_lio_odometry.hpp"
#include "composite_sensing/lidar_device.hpp"

namespace composite_sensing
{

/** One optimized IMU pose in the loop-closed FAST-LIO map. */
struct SlamPose
{
  int64_t stamp_ns{0};
  Eigen::Isometry3d T_world_imu{Eigen::Isometry3d::Identity()};
};

struct ScanContext
{
  static constexpr int kRings = 20;
  static constexpr int kSectors = 60;
  /// Highest point above the ground estimate, >= 0. nan = no return in that ring/sector.
  /// Row-major, ring * kSectors + sector.
  std::array<float, kRings * kSectors> cell{};
  /// Ground height in the input frame: 5th percentile z of the points within 15 m.
  float ground_z{0.f};
};

/** pts in a gravity-levelled sensor frame (z up); yaw is free. */
ScanContext make_scan_context(const std::vector<std::array<float, 3>> & pts);

/** Column-shift distance. 0 is identical. best_shift is sectors, 6 deg each.
 *  Empty cells count as 0; a sector is skipped only when it is empty in both. */
float scan_context_distance(const ScanContext & a, const ScanContext & b, int & best_shift);

struct GpsFix
{
  int64_t stamp_ns{0};  // when the receiver made it, on the lidar's clock
  double lat_deg{0.0};
  double lon_deg{0.0};
  double alt_m{0.0};
  double acc_m{99.0};  // horizontal, 1 sigma
  bool fix_3d{false};
};

/** Session map -> east/north/up at lat/lon/alt, fitted to the GPS fixes of its keyframes. */
struct GeoFit
{
  double lat_deg{0.0};
  double lon_deg{0.0};
  double alt_m{0.0};
  Eigen::Isometry3d T_enu_map{Eigen::Isometry3d::Identity()};
  int n{0};                     // keyframes with a good fix
  double rms_m{0.0};            // horizontal GPS - path
  double yaw_sigma_deg{180.0};
};

struct LioSlamStatus
{
  /// "no map": runs as usual. "waiting for GPS", "no map here": none loaded. "searching": saved keyframes
  /// are loaded, position in them unknown. "located".
  std::string locate{"no map"};
  std::string map_file;
  int map_keyframes{0};         // in the file
  int loaded_keyframes{0};      // on the GPU now, this session's included
  int matched_keyframe{-1};     // the match that located it, with its fit
  double inlier_ratio{0.0};
  double inlier_rms{0.0};
  double searched_m{0.0};       // driven until located, or so far
  Eigen::Isometry3d T_map_old{Eigen::Isometry3d::Identity()};  // saved map in this session's map
  /// "off", "saved ...", "not saved: <reason>", or "kept the save of ...: <reason>".
  std::string save{"off"};
  GeoFit geo;
  std::string error;            // GPU, disk or graph trouble, empty = none
};

/**
 * Loop closure and a GTSAM pose graph (iSAM2), on their own thread.
 * The keyframes are FAST-LIO's map keyframes. This rewrites their poses when a
 * revisit verifies; hand them to FastLioOdometry::correct() to move its map.
 *
 * Candidates: old keyframes within 1 m + 3 sigma of the new one by the graph's
 * estimate (sigma from iSAM2's position marginals), nearest first. Verification: GPU VGICP
 * (fast_gicp) of the scan against keyframes i-5..i+5 at 0.5 m, gated on inlier
 * ratio, inlier RMS and correction size. Loop factors carry a Cauchy kernel.
 *
 * Only keyframes within map_radius_m of the robot are in memory. The points of all of them are in one
 * file, map_dir/map.points, written as they are made; far ones are read back when the robot returns.
 *
 * With a map_dir, sessions carry over. map.index lists the saved keyframes with their poses. At start,
 * those near the GPS position are loaded, and each new keyframe is searched in them by Scan Context until
 * two matches agree. That saved map then joins the graph as one rigid body, and its keyframes are ordinary
 * loop candidates. This session enters the index only while its path fits good GPS fixes in position and
 * heading; otherwise its points are cut from the file at the next start.
 *
 * T_imu_lidar is the lidar pose in the IMU frame (FAST-LIO extrinsic).
 * The callback runs on the slam thread.
 */
class LioSlam
{
public:
  using Callback = std::function<void(const std::vector<SlamPose> &)>;

  /// Empty map_dir: neither load nor save maps. Keyframes farther than map_radius_m live on disk.
  LioSlam(
    const Eigen::Isometry3d & T_imu_lidar, Callback cb, const std::string & map_dir = "",
    double map_radius_m = 100.0);
  ~LioSlam();

  LioSlam(const LioSlam &) = delete;
  LioSlam & operator=(const LioSlam &) = delete;

  /// Queues the scan if FAST-LIO made it a keyframe. Pass every scan, in order.
  void push(const FastLioScan & scan);
  /// Any rate, repeats allowed. Push a fix before the scans that follow it.
  void push_gps(const GpsFix & fix);
  LioSlamStatus status() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace composite_sensing
